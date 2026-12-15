"""Analisa a utilização dos especialistas de um modelo MoE treinado.

1. Ao longo do treino (do `historico.json`): a carga de cada especialista a cada avaliação.
   Colapso aparece como poucos especialistas ficando com quase todas as escolhas.
2. No fim do treino (rodando o modelo na validação, documento por documento): que tokens cada
   especialista recebe, por categoria (palavras funcionais, números, citações no formato
   (AUTOR, ano), pontuação, demais) e por centro (`sigla_centro` do val.parquet).

As frações contam as `top_k` escolhas de cada token. Com carga uniforme, cada especialista
recebe 1/E das escolhas (12,5% com 8 especialistas).

Gera `analise_moe.json` na pasta do treino e imprime um resumo.
"""

import json
import os
import re
import unicodedata

import numpy as np
import torch

from .. import config
from ..corpus import localizar_corpus
from ..models import BasicModel, detectar_atencao, detectar_feed_forward, detectar_posicao
from ..runs import resolver
from ..tokenizer import TokenizadorUFCG
from . import parser_base
from .inferir import carregar_pesos, config_do_modelo

CATEGORIAS = ["funcional", "número", "citação", "pontuação", "outros"]

# Palavras funcionais do português (artigos, preposições e contrações, conjunções, pronomes
# e verbos de ligação frequentes)
FUNCIONAIS = set("""
a o as os um uma uns umas de do da dos das em no na nos nas por pelo pela pelos pelas para
pra com sem sob sobre entre até ao aos à às num numa dum duma e ou mas porém contudo todavia
que se como quando porque pois porquanto embora caso já também não sim mais menos muito
muitos muita muitas seu sua seus suas este esta estes estas esse essa esses essas isso isto
aquele aquela aquilo ele ela eles elas lhe lhes me te nos vos sendo ser é são foi foram era
está estão estar há ter tem têm onde qual quais cujo cuja assim ainda bem tal tais
""".split())

# (AUTOR, 2020), (SILVA; SOUZA, 2019a), (SILVA et al., 2018, p. 12): parênteses com uma palavra
# em maiúsculas e um ano. É uma heurística: pega a grande maioria das citações ABNT do corpus.
CITACAO = re.compile(r"\([^()]*?[A-ZÀ-Ý]{2,}[^()]*?,\s*(?:1[89]|20)\d{2}[a-z]?[^()]*?\)")


def categoria_do_token(texto, em_citacao):
    if em_citacao:
        return "citação"
    limpo = texto.strip()
    if any(c.isdigit() for c in limpo):
        return "número"
    if limpo and all(unicodedata.category(c).startswith("P") for c in limpo):
        return "pontuação"
    if limpo.lower() in FUNCIONAIS:
        return "funcional"
    return "outros"


def categorias_do_documento(texto, codificado, tokenizer, cache):
    """Categoria de cada token do documento (a citação depende da posição no texto)."""
    trechos = [m.span() for m in CITACAO.finditer(texto)]
    cats = np.empty(len(codificado.ids), dtype=np.int8)
    j = 0
    for i, (tid, (ini, fim)) in enumerate(zip(codificado.ids, codificado.offsets)):
        while j < len(trechos) and trechos[j][1] <= ini:
            j += 1
        em_citacao = j < len(trechos) and trechos[j][0] < fim and ini < trechos[j][1]
        if em_citacao:
            cats[i] = CATEGORIAS.index("citação")
            continue
        if tid not in cache:
            cache[tid] = CATEGORIAS.index(categoria_do_token(tokenizer.decode([tid]), False))
        cats[i] = cache[tid]
    return cats


def janelas(ids, tamanho):
    return [ids[i:i + tamanho] for i in range(0, len(ids), tamanho)]


@torch.no_grad()
def rotear(model, lotes, device):
    """Para cada lote (lista de janelas de mesmo tamanho), as escolhas: (camadas, n_tokens, top_k)."""
    for lote in lotes:
        x = torch.tensor(np.stack(lote), dtype=torch.long, device=device)
        _, info = model(x, com_info=True)
        yield torch.stack([e.reshape(-1, e.shape[-1]) for e in info["escolhas"]]).cpu().numpy()


def trajetoria(historico):
    """Resumo da carga ao longo do treino, a partir do historico.json."""
    linhas = []
    for reg in historico.get("moe", []):
        uso = np.array(reg["uso"])  # (camadas, E)
        e = uso.shape[1]
        entropia = -(uso * np.log(np.clip(uso, 1e-12, None))).sum(axis=1) / np.log(e)
        linhas.append({"passo": reg["passo"], "aux": reg["aux"], "descartados": reg["descartados"],
                       "maior_carga": uso.max(axis=1).tolist(), "menor_carga": uso.min(axis=1).tolist(),
                       "entropia_normalizada": entropia.tolist()})
    return linhas


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--modelo", default=None,
                        help="treino (ex.: model-03), pasta ou arquivo .pt; padrão: o mais recente")
    parser.add_argument("--max-docs", type=int, default=None,
                        help="analisa só os N primeiros documentos da validação (testes rápidos)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--min-ocorrencias", type=int, default=30,
                        help="só ranqueia tokens com pelo menos N ocorrências")
    parser.add_argument("--top-tokens", type=int, default=15)
    args = parser.parse_args()

    try:
        pasta, caminho = resolver(args.work_dir, args.modelo, "modelo.pt")
    except FileNotFoundError as erro:
        raise SystemExit(f"Modelo não encontrado: {erro}")

    pesos = carregar_pesos(caminho)
    cfg = config_do_modelo(caminho, pesos)
    feed_forward, moe = detectar_feed_forward(pesos, cfg)
    if moe is None:
        raise SystemExit(f"{caminho} não é um modelo MoE (FFN denso).")
    device = config.escolher_dispositivo(args.device)
    model = BasicModel(cfg, atencao=detectar_atencao(pesos), feed_forward=feed_forward, moe=moe,
                       posicao=detectar_posicao(pesos))
    model.load_state_dict(pesos)
    model.to(device).eval()
    num_experts, top_k = moe["num_experts"], moe["top_k"]
    n_camadas = cfg["n_layers"]
    print(f"Modelo: {caminho} ({feed_forward}, {num_experts} especialistas, top-{top_k})")

    import pandas as pd  # só esta análise precisa do parquet
    data_dir = localizar_corpus(args.data_dir)
    val = pd.read_parquet(os.path.join(data_dir, "val.parquet"), columns=["texto", "sigla_centro"])
    if args.max_docs:
        val = val.head(args.max_docs)
    centros = sorted(val["sigla_centro"].unique())
    tokenizer = TokenizadorUFCG.do_corpus(data_dir)

    # Tokeniza cada documento e separa em janelas do tamanho do contexto. As janelas cheias vão
    # em lotes; a última de cada documento (mais curta) vai sozinha.
    ctx = cfg["context_length"]
    cheias, sobras = [], []   # (ids, categorias, centro)
    cache = {}
    
    for texto, centro in zip(val["texto"], val["sigla_centro"]):
        
        cod = tokenizer.tok.encode(texto)
        cats = categorias_do_documento(texto, cod, tokenizer, cache)
        c = centros.index(centro)
        
        for ids_j, cats_j in zip(janelas(np.array(cod.ids), ctx), janelas(cats, ctx)):
            (cheias if len(ids_j) == ctx else sobras).append((ids_j, cats_j, c))
            
    grupos = [cheias[i:i + args.batch_size] for i in range(0, len(cheias), args.batch_size)]
    
    grupos += [[s] for s in sobras]
    n_tokens = sum(len(j[0]) for g in grupos for j in g)
    
    print(f"Validação: {len(val):,} documentos, {n_tokens:,} tokens, {len(grupos):,} lotes")

    por_token = np.zeros((n_camadas, tokenizer.n_vocab, num_experts), dtype=np.int64)
    por_categoria = np.zeros((n_camadas, len(CATEGORIAS), num_experts), dtype=np.int64)
    por_centro = np.zeros((n_camadas, len(centros), num_experts), dtype=np.int64)
    ocorrencias = np.zeros(tokenizer.n_vocab, dtype=np.int64)

    for grupo, escolhas in zip(grupos, rotear(model, ([g[0] for g in grupo] for grupo in grupos), device)):
        ids = np.concatenate([g[0] for g in grupo])
        cats = np.concatenate([g[1] for g in grupo])
        cent = np.concatenate([np.full(len(g[0]), g[2]) for g in grupo])
        np.add.at(ocorrencias, ids, 1)
        for camada in range(n_camadas):
            for j in range(top_k):
                esp = escolhas[camada, :, j]
                np.add.at(por_token[camada], (ids, esp), 1)
                np.add.at(por_categoria[camada], (cats, esp), 1)
                np.add.at(por_centro[camada], (cent, esp), 1)

    def frac(m):  # linhas somam 1: distribuição das escolhas de cada categoria/centro
        return (m / np.clip(m.sum(axis=-1, keepdims=True), 1, None))

    resultado = {"modelo": caminho, "feed_forward": feed_forward, "num_experts": num_experts,
                 "top_k": top_k, "documentos": len(val), "tokens": int(n_tokens),
                 "categorias": CATEGORIAS, "centros": centros, "camadas": []}

    historico_path = os.path.join(pasta, "historico.json")
    if os.path.exists(historico_path):
        with open(historico_path) as f:
            resultado["trajetoria"] = trajetoria(json.load(f))

    frequentes = np.where(ocorrencias >= args.min_ocorrencias)[0]
    for camada in range(n_camadas):
        uso = por_token[camada].sum(axis=0)
        # Tokens típicos de cada especialista: os que mais aparecem entre as escolhas dele,
        # dentre os que vão para ele em mais da metade das ocorrências (p > 50%; uniforme seria
        # top_k / E). Ordenar só por p favorece tokens raros que sempre caem no mesmo lugar.
        p_token = por_token[camada][frequentes] / ocorrencias[frequentes, None]
        top = {}
        for e in range(num_experts):
            volume = np.where(p_token[:, e] > 0.5, por_token[camada][frequentes, e], -1)
            ordem = [t for t in frequentes[np.argsort(-volume)[:args.top_tokens]]
                     if por_token[camada][t, e] / ocorrencias[t] > 0.5]
            top[e] = [{"token": tokenizer.decode([int(t)]), "id": int(t),
                       "ocorrencias": int(ocorrencias[t]),
                       "p": float(por_token[camada][t, e] / ocorrencias[t])} for t in ordem]
        resultado["camadas"].append({
            "uso": (uso / uso.sum()).tolist(),
            "por_categoria": frac(por_categoria[camada]).tolist(),
            "tokens_por_categoria": (por_categoria[camada].sum(axis=1) // top_k).tolist(),
            "por_centro": frac(por_centro[camada]).tolist(),
            "tokens_por_centro": (por_centro[camada].sum(axis=1) // top_k).tolist(),
            "top_tokens": top,
        })

    saida = os.path.join(pasta, "analise_moe.json")
    with open(saida, "w") as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)
    imprimir_resumo(resultado)
    print(f"\nAnálise completa em {saida}")


def imprimir_resumo(r):
    e = r["num_experts"]
    cab = " ".join(f"{'E' + str(i):>6}" for i in range(e))
    if r.get("trajetoria"):
        print("\n== Carga ao longo do treino (maior / menor carga por camada; uniforme = "
              f"{1 / e:.1%}) ==")
        for t in r["trajetoria"]:
            cargas = "  ".join(f"{a:.0%}/{b:.0%}" for a, b in zip(t["maior_carga"], t["menor_carga"]))
            print(f"passo {t['passo']:>6}: aux {t['aux']:.3f}  descartados {t['descartados']:.1%}  {cargas}")
    for i, c in enumerate(r["camadas"]):
        print(f"\n== Camada {i} ==")
        print(f"{'':>14} {cab}")
        print(f"{'geral':>14} " + " ".join(f"{u:>6.1%}" for u in c["uso"]))
        for nome, linha, n in zip(r["categorias"], c["por_categoria"], c["tokens_por_categoria"]):
            print(f"{nome[:14]:>14} " + " ".join(f"{u:>6.1%}" for u in linha) + f"  ({n:,} tokens)")
        for nome, linha, n in zip(r["centros"], c["por_centro"], c["tokens_por_centro"]):
            print(f"{nome[:14]:>14} " + " ".join(f"{u:>6.1%}" for u in linha) + f"  ({n:,} tokens)")
        for esp, tokens in c["top_tokens"].items():
            amostra = ", ".join(f"{t['token']!r} {t['p']:.0%}" for t in tokens[:10])
            print(f"  E{esp}: {amostra}")


if __name__ == "__main__":
    main()
