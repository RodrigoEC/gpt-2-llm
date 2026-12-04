"""Localização do corpus de introduções da UFCG."""

import glob
import os

ARQUIVOS_ESPERADOS = ["train.txt", "val.txt", os.path.join("tokenizer_16k", "tokenizer.json")]


def localizar_corpus(data_dir=None):
    """Retorna a pasta do corpus.

    Ordem de busca: a pasta indicada, `corpus/`, `/content/corpus` (Colab) e
    `/kaggle/input/**` (Kaggle).
    """
    candidatos = [data_dir] if data_dir else []
    candidatos += ["corpus", "/content/corpus"]
    for pasta in candidatos:
        if pasta and os.path.exists(os.path.join(pasta, "train.txt")):
            return pasta

    achados = glob.glob("/kaggle/input/**/train.txt", recursive=True)
    if achados:
        return os.path.dirname(achados[0])

    raise FileNotFoundError(
        "Corpus não encontrado. Descompacte corpus_ufcg_introducoes_alunos.zip numa pasta "
        "`corpus/` na raiz do projeto, ou indique a pasta com --data-dir / ATIVIDADE1_DATA_DIR."
    )


def conferir_corpus(data_dir):
    faltando = [a for a in ARQUIVOS_ESPERADOS if not os.path.exists(os.path.join(data_dir, a))]
    if faltando:
        raise FileNotFoundError(f"Arquivos faltando em {data_dir}: {faltando}")
