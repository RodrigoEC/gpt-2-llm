"""Gera texto com um modelo treinado (decodificação greedy, como no cap. 5 do livro)."""

import torch

from .. import config
from ..corpus import localizar_corpus
from ..models import (BasicModel, detectar_atencao, detectar_feed_forward, detectar_posicao,
                      generate_text_simple)
from ..runs import resolver
from ..tokenizer import TokenizadorUFCG
from ..training import text_to_token_ids, token_ids_to_text
from . import parser_base


def carregar_pesos(caminho):
    """Aceita tanto o modelo.pt (só pesos) quanto um checkpoint.pt (pesos + otimizador + ...)."""
    estado = torch.load(caminho, map_location="cpu", weights_only=False)
    if isinstance(estado, dict) and "model" in estado and "optimizer" in estado:
        return estado["model"]
    return estado


def main():
    parser = parser_base(__doc__)
    parser.add_argument("--modelo", default=None,
                        help="treino (ex.: model-01), pasta ou arquivo .pt (modelo.pt ou checkpoint.pt); "
                             "padrão: o treino mais recente que tenha modelo.pt")
    parser.add_argument("--contexto", default="Este trabalho tem como objetivo",
                        help="texto inicial que o modelo vai continuar")
    parser.add_argument("--max-new-tokens", type=int, default=50)
    args = parser.parse_args()

    try:
        _, caminho = resolver(args.work_dir, args.modelo, "modelo.pt")
    except FileNotFoundError as erro:
        raise SystemExit(f"Modelo não encontrado: {erro}")

    device = config.escolher_dispositivo(args.device)
    tokenizer = TokenizadorUFCG.do_corpus(localizar_corpus(args.data_dir))

    cfg = config.GPT_CONFIG
    pesos = carregar_pesos(caminho)
    # Atenção (ingênua ou flash), FFN (denso ou MoE) e posição (aprendida ou RoPE) saem dos pesos
    feed_forward, moe = detectar_feed_forward(pesos, cfg)
    model = BasicModel(cfg, atencao=detectar_atencao(pesos), feed_forward=feed_forward, moe=moe,
                       posicao=detectar_posicao(pesos))
    model.load_state_dict(pesos)
    model.to(device)
    model.eval()

    entrada = text_to_token_ids(args.contexto, tokenizer).to(device)
    with torch.no_grad():
        saida = generate_text_simple(model, entrada, max_new_tokens=args.max_new_tokens,
                                     context_size=cfg["context_length"])

    print(f"Modelo: {caminho} | Dispositivo: {config.descrever_dispositivo(device)}")
    print(token_ids_to_text(saida, tokenizer))


if __name__ == "__main__":
    main()
