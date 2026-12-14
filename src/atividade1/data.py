"""Pré-tokenização, Dataset e DataLoaders (equivalentes ao cap. 2 do livro)."""

import os
from itertools import islice

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

SEP = "\n<|endoftext|>\n"   # separador de documentos nos arquivos .txt


def pre_tokenizar(nome, tokenizer, data_dir, work_dir, tamanho_lote=1000):
    """Tokeniza `{nome}.txt` uma vez só e guarda os ids em `{work_dir}/{nome}_ids.npy`.

    Cada documento é codificado separadamente (em lote) e recebe o <|endoftext|> no fim.
    Com vocabulário de 16k, os ids cabem em uint16.
    """
    destino = os.path.join(work_dir, f"{nome}_ids.npy")
    if os.path.exists(destino):
        return np.load(destino)
    os.makedirs(work_dir, exist_ok=True)
    docs = ler_documentos(os.path.join(data_dir, f"{nome}.txt"))
    tokens = tokenizar_documentos(docs, tokenizer, tamanho_lote)
    np.save(destino, tokens)
    return tokens


def ler_documentos(caminho):
    """Documentos de um arquivo do corpus: `.txt` separado por <|endoftext|> ou `.parquet`
    (coluna `texto`). Um `.txt` sem separador vira um documento só."""
    if caminho.endswith(".parquet"):
        import pandas as pd
        return [d for d in pd.read_parquet(caminho, columns=["texto"])["texto"] if d.strip()]
    with open(caminho, encoding="utf-8") as f:
        return [d for d in f.read().split(SEP) if d.strip()]


def tokenizar_documentos(docs, tokenizer, tamanho_lote=1000):
    """Cada documento codificado separadamente (em lote), com o <|endoftext|> no fim."""
    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizer.encode_batch(docs[i:i + tamanho_lote]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))
    return np.concatenate(pedacos)


class GPTDatasetV1(Dataset):
    """Cópia do GPTDatasetV1 do livro (cap. 2), usada só para conferência num trecho pequeno."""

    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids, self.target_ids = [], []
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        for i in range(0, len(token_ids) - max_length, stride):
            self.input_ids.append(torch.tensor(token_ids[i:i + max_length]))
            self.target_ids.append(torch.tensor(token_ids[i + 1:i + max_length + 1]))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


class GPTDatasetTokens(Dataset):
    """Mesmas janelas do GPTDatasetV1, recortadas sob demanda de um array de ids pré-tokenizado."""

    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.ids[i:i + self.max_length]
        y = self.ids[i + 1:i + self.max_length + 1]
        return x, y


def criar_dataloader(token_ids, batch_size=32, max_length=256, stride=256, shuffle=True,
                     drop_last=True, num_workers=2, seed=123, pin_memory=False):
    """Segue o create_dataloader_v1 do livro, mas recebe os ids já tokenizados.

    `seed` torna o embaralhamento reprodutível, o que permite retomar um treino interrompido.
    """
    dataset = GPTDatasetTokens(token_ids, max_length, stride)
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last,
                      num_workers=num_workers, pin_memory=pin_memory, generator=gerador)


def lotes_da_epoca(train_ids, epoca, batch_size, context_length, pular=0, **kwargs):
    """Dataloader de treino da época, com semente própria, pulando os lotes já vistos."""
    loader = criar_dataloader(train_ids, batch_size, context_length, context_length,
                              seed=123 + epoca, **kwargs)
    return islice(iter(loader), pular, None)
