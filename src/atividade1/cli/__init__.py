"""Argumentos comuns às linhas de comando."""

import argparse

from .. import config


def parser_base(descricao):
    parser = argparse.ArgumentParser(description=descricao)
    parser.add_argument("--data-dir", default=config.DATA_DIR,
                        help="pasta do corpus (padrão: corpus/)")
    parser.add_argument("--work-dir", default=config.WORK_DIR,
                        help="pasta para ids pré-tokenizados, checkpoints e saídas (padrão: artifacts/)")
    parser.add_argument("--device", default="auto",
                        help="auto, cuda, mps ou cpu (padrão: auto)")
    return parser
