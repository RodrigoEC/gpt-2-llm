"""evaluate.py da entrega: recebe um arquivo de texto e devolve o BPB de cada modelo.

O arquivo pode ser um `.txt` no formato do corpus (documentos separados por uma linha com
<|endoftext|>; sem separador, o arquivo inteiro é um documento) ou um `.parquet` com a coluna
`texto`. O texto passa pelo mesmo caminho da validação durante o treino: cada documento é
tokenizado com o <|endoftext|> no fim, os ids são cortados em janelas de 256 tokens sem
sobreposição (os < 256 tokens finais que não completam uma janela ficam de fora) e

    BPB = soma das losses em nats / (ln 2 × bytes UTF-8 dos tokens previstos)

Assim, `evaluate.py corpus/val.txt` reproduz o "BPB na validação inteira" do fim de cada treino.

Também imprime o SHA-256 de cada modelo, para conferir com o registrado no README, e grava o
resultado em `{pasta do treino}/avaliacao_{nome do arquivo}.json`.

Uso: python evaluate.py ARQUIVO --modelo vanilla-opt rope ...
"""

import hashlib
import json
import os

import torch

from .. import config
from ..corpus import localizar_corpus
from ..data import criar_dataloader, ler_documentos, tokenizar_documentos
from ..metrics import calcular_bytes_por_token, perda_por_posicao
from ..runs import resolver
from ..tokenizer import TokenizadorUFCG
from . import parser_base
from .inferir import carregar_modelo


def sha256(caminho, bloco=1 << 20):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        while pedaco := f.read(bloco):
            h.update(pedaco)
    return h.hexdigest()


@torch.no_grad()
def avaliar_ids(model, ids, bytes_por_token, device, batch_size=32):
    """Loss, BPB e perplexidade de um array de ids, em janelas de `model.context_length`."""
    contexto = model.context_length
    if len(ids) <= contexto:
        raise ValueError(f"o texto tem {len(ids)} tokens; são precisos mais de {contexto}")
    loader = criar_dataloader(ids, batch_size, contexto, contexto, shuffle=False,
                              drop_last=False, num_workers=0)
    r = perda_por_posicao(model, loader, bytes_por_token, device)
    return {"loss": r["loss"], "bpb": r["bpb"], "perplexidade": r["perplexidade"],
            "n_tokens": r["n_tokens"]}


def main():
    parser = parser_base(__doc__)
    parser.add_argument("arquivo", help="texto a avaliar (.txt do corpus ou .parquet com `texto`)")
    parser.add_argument("--modelo", nargs="+", required=True,
                        help="um ou mais treinos (ex.: vanilla-opt rope), pastas ou arquivos .pt")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    modelos = []
    for alvo in args.modelo:
        try:
            modelos.append(resolver(args.work_dir, alvo, "modelo.pt"))
        except FileNotFoundError as erro:
            raise SystemExit(f"Modelo não encontrado: {erro}")

    device = config.escolher_dispositivo(args.device)
    tokenizer = TokenizadorUFCG.do_corpus(localizar_corpus(args.data_dir))
    docs = ler_documentos(args.arquivo)
    ids = tokenizar_documentos(docs, tokenizer)
    bytes_por_token = calcular_bytes_por_token(tokenizer)
    print(f"Arquivo: {args.arquivo} ({len(docs):,} documentos, {len(ids):,} tokens) | "
          f"Dispositivo: {config.descrever_dispositivo(device)}\n")

    nome_arquivo = os.path.splitext(os.path.basename(args.arquivo))[0]
    print(f"{'Modelo':<40} | {'BPB':>6} | {'Loss':>6} | {'Perplex.':>8} | SHA-256 do modelo")
    for pasta, caminho in modelos:
        model = carregar_modelo(caminho, device)
        r = avaliar_ids(model, ids, bytes_por_token, device, args.batch_size)
        r.update({"arquivo": args.arquivo, "n_documentos": len(docs), "modelo": caminho,
                  "sha256": sha256(caminho)})
        print(f"{caminho:<40} | {r['bpb']:6.4f} | {r['loss']:6.3f} | {r['perplexidade']:8.1f} | "
              f"{r['sha256']}")
        with open(os.path.join(pasta, f"avaliacao_{nome_arquivo}.json"), "w",
                  encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False, indent=1)
        del model
    print(f"\nResultados salvos em avaliacao_{nome_arquivo}.json na pasta de cada treino")


if __name__ == "__main__":
    main()
