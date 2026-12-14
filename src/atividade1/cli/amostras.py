"""Amostras geradas para os 3 prompts fixos da disciplina, com cada modelo.

Decodificação greedy (sempre o token mais provável), como no cap. 5 do livro: o mesmo modelo e
o mesmo prompt dão sempre o mesmo texto, então as amostras são reprodutíveis. Grava
`{pasta do treino}/amostras.json` e, com `--saida`, um Markdown com todos os modelos lado a lado.
"""

import json
import os

import torch

from .. import config
from ..corpus import localizar_corpus
from ..models import generate_text_simple
from ..runs import resolver
from ..tokenizer import TokenizadorUFCG
from ..training import text_to_token_ids, token_ids_to_text
from . import parser_base
from .inferir import carregar_modelo


@torch.no_grad()
def gerar_amostras(model, tokenizer, prompts, max_new_tokens, device):
    """{prompt: texto gerado (com o prompt)} com decodificação greedy."""
    amostras = {}
    for prompt in prompts:
        entrada = text_to_token_ids(prompt, tokenizer).to(device)
        saida = generate_text_simple(model, entrada, max_new_tokens=max_new_tokens,
                                     context_size=model.context_length)
        amostras[prompt] = token_ids_to_text(saida.cpu(), tokenizer)
    return amostras


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--modelo", nargs="+", required=True,
                        help="um ou mais treinos (ex.: vanilla-opt rope), pastas ou arquivos .pt")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--saida", default=None,
                        help="Markdown com as amostras de todos os modelos (ex.: docs/AMOSTRAS.md)")
    args = parser.parse_args()

    modelos = []
    for alvo in args.modelo:
        try:
            modelos.append(resolver(args.work_dir, alvo, "modelo.pt"))
        except FileNotFoundError as erro:
            raise SystemExit(f"Modelo não encontrado: {erro}")

    device = config.escolher_dispositivo(args.device)
    tokenizer = TokenizadorUFCG.do_corpus(localizar_corpus(args.data_dir))
    todas = {}
    for pasta, caminho in modelos:
        model = carregar_modelo(caminho, device)
        amostras = gerar_amostras(model, tokenizer, config.PROMPTS_FIXOS, args.max_new_tokens,
                                  device)
        nome = os.path.basename(os.path.normpath(pasta))
        todas[nome] = amostras
        with open(os.path.join(pasta, "amostras.json"), "w", encoding="utf-8") as f:
            json.dump({"modelo": caminho, "decodificacao": "greedy",
                       "max_new_tokens": args.max_new_tokens, "amostras": amostras},
                      f, ensure_ascii=False, indent=1)
        print(f"== {nome} ==")
        for prompt, texto in amostras.items():
            print(f"[{prompt}] {texto}\n")
        del model

    if args.saida:
        linhas = ["# Amostras geradas para os 3 prompts fixos", "",
                  f"Decodificação greedy, {args.max_new_tokens} tokens novos "
                  f"(gerado por `atividade1-amostras`; o JSON de cada modelo está em "
                  f"`artifacts/<treino>/amostras.json`).", ""]
        for prompt in config.PROMPTS_FIXOS:
            linhas += [f"## “{prompt}”", "", "| Modelo | Texto gerado |", "|---|---|"]
            for nome, amostras in todas.items():
                texto = amostras[prompt].replace("|", "\\|").replace("\n", " ")
                linhas.append(f"| `{nome}` | {texto} |")
            linhas.append("")
        os.makedirs(os.path.dirname(args.saida) or ".", exist_ok=True)
        with open(args.saida, "w", encoding="utf-8") as f:
            f.write("\n".join(linhas))
        print(f"Markdown salvo em {args.saida}")


if __name__ == "__main__":
    main()
