"""Pré-tokeniza train.txt e val.txt uma única vez e salva os ids em .npy."""

import time

from ..corpus import conferir_corpus, localizar_corpus
from ..data import pre_tokenizar
from ..tokenizer import TokenizadorUFCG
from . import parser_base


def main():
    args = parser_base(__doc__).parse_args()
    data_dir = localizar_corpus(args.data_dir)
    conferir_corpus(data_dir)
    tokenizer = TokenizadorUFCG.do_corpus(data_dir)

    t0 = time.time()
    train_ids = pre_tokenizar("train", tokenizer, data_dir, args.work_dir)
    val_ids = pre_tokenizar("val", tokenizer, data_dir, args.work_dir)
    print(f"Treino: {len(train_ids):,} tokens | Validação: {len(val_ids):,} tokens | "
          f"{time.time() - t0:.0f} s | salvos em {args.work_dir}/")


if __name__ == "__main__":
    main()
