"""Teste de extrapolação de contexto (treino 4): avalia um modelo com janelas de vários tamanhos.

Para cada tamanho (padrão 256, 512 e 1024), corta a validação em janelas sem sobreposição desse
tamanho e mede loss, BPB e perplexidade. Também separa a loss por faixa de posição dentro da
janela: os tokens nas posições 0–255 só usam distâncias que o modelo viu no treino (contexto 256),
os das posições 256+ dependem de distâncias que ele nunca viu.

O modelo com embedding posicional aprendido não roda com janelas maiores que a do treino (a
tabela só tem 256 posições); isso aparece como "não suporta" na tabela. O RoPE roda com qualquer
tamanho, e o teste mostra quanto a qualidade cai (ou não).

Salva o resultado em `{pasta do treino}/avaliacao_contexto.json`.
"""

import json
import os

import torch

from .. import config
from ..corpus import localizar_corpus
from ..data import criar_dataloader, pre_tokenizar
from ..metrics import calcular_bytes_por_token, perda_por_posicao
from ..models import BasicModel, detectar_atencao, detectar_feed_forward, detectar_posicao
from ..runs import resolver
from ..tokenizer import TokenizadorUFCG
from . import parser_base
from .inferir import carregar_pesos


def faixas_de_posicao(perdas, contexto_treino):
    """Loss média por faixa de `contexto_treino` posições: {"0-255": ..., "256-511": ..., ...}."""
    faixas = {}
    for inicio in range(0, len(perdas), contexto_treino):
        trecho = perdas[inicio:inicio + contexto_treino]
        faixas[f"{inicio}-{inicio + len(trecho) - 1}"] = sum(trecho) / len(trecho)
    return faixas


def avaliar_contextos(model, val_ids, tamanhos, batch_size, bytes_por_token, device,
                      max_lotes=None):
    """Um resultado por tamanho de janela; None quando o modelo não suporta o tamanho."""
    resultados = {}
    for tamanho in tamanhos:
        loader = criar_dataloader(val_ids, batch_size, tamanho, tamanho, shuffle=False,
                                  drop_last=False, num_workers=0)
        try:
            r = perda_por_posicao(model, loader, bytes_por_token, device, max_lotes=max_lotes)
        except ValueError as erro:  # embedding aprendido com janela maior que a tabela
            print(f"  janela {tamanho}: não suporta ({erro})")
            resultados[tamanho] = None
            continue
        r["faixas"] = faixas_de_posicao(r["perda_por_posicao"], model.context_length)
        resultados[tamanho] = r
    return resultados


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--modelo", default=None,
                        help="treino (ex.: rope), pasta ou arquivo .pt; padrão: o mais recente")
    parser.add_argument("--contextos", type=int, nargs="+", default=[256, 512, 1024],
                        help="tamanhos de janela avaliados (padrão: 256 512 1024)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-lotes", type=int, default=None,
                        help="avalia só os N primeiros lotes de cada tamanho (testes rápidos)")
    args = parser.parse_args()

    try:
        pasta, caminho = resolver(args.work_dir, args.modelo, "modelo.pt")
    except FileNotFoundError as erro:
        raise SystemExit(f"Modelo não encontrado: {erro}")

    device = config.escolher_dispositivo(args.device)
    data_dir = localizar_corpus(args.data_dir)
    tokenizer = TokenizadorUFCG.do_corpus(data_dir)
    val_ids = pre_tokenizar("val", tokenizer, data_dir, args.work_dir)
    bytes_por_token = calcular_bytes_por_token(tokenizer)

    cfg = config.GPT_CONFIG
    pesos = carregar_pesos(caminho)
    feed_forward, moe = detectar_feed_forward(pesos, cfg)
    posicao = detectar_posicao(pesos)
    model = BasicModel(cfg, atencao=detectar_atencao(pesos), feed_forward=feed_forward, moe=moe,
                       posicao=posicao)
    model.load_state_dict(pesos)
    model.to(device).eval()
    print(f"Modelo: {caminho} (posição: {posicao}, contexto de treino {cfg['context_length']}) | "
          f"Dispositivo: {config.descrever_dispositivo(device)}")

    with torch.no_grad():
        resultados = avaliar_contextos(model, val_ids, args.contextos, args.batch_size,
                                       bytes_por_token, device, max_lotes=args.max_lotes)

    print(f"\n{'Janela':>6} | {'Tokens':>9} | {'Loss':>6} | {'BPB':>6} | {'Perplex.':>8} | "
          "Loss por faixa de posição")
    for tamanho, r in resultados.items():
        if r is None:
            print(f"{tamanho:>6} | {'-':>9} | {'não suporta (embedding aprendido)':<33}")
            continue
        faixas = "  ".join(f"{k}: {v:.3f}" for k, v in r["faixas"].items())
        print(f"{tamanho:>6} | {r['n_tokens']:>9,} | {r['loss']:6.3f} | {r['bpb']:6.4f} | "
              f"{r['perplexidade']:8.1f} | {faixas}")

    destino = os.path.join(pasta, "avaliacao_contexto.json")
    with open(destino, "w", encoding="utf-8") as f:
        json.dump({"modelo": caminho, "posicao": posicao,
                   "contexto_treino": cfg["context_length"], "max_lotes": args.max_lotes,
                   "resultados": {str(k): v for k, v in resultados.items()}},
                  f, ensure_ascii=False, indent=1)
    print(f"\nResultado salvo em {destino}")


if __name__ == "__main__":
    main()
