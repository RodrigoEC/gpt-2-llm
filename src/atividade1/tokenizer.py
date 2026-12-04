"""Tokenizador BPE de 16k do corpus com a interface do tiktoken usada no livro."""

import os

from tokenizers import Tokenizer


class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face com a interface do tiktoken usada no livro."""

    def __init__(self, caminho):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    @classmethod
    def do_corpus(cls, data_dir):
        return cls(os.path.join(data_dir, "tokenizer_16k", "tokenizer.json"))

    def encode(self, texto, allowed_special=None):
        # <|endoftext|> já é reconhecido como token especial pelo tokenizer.json
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


def fertilidade(tokenizer, texto):
    """Número médio de tokens por palavra."""
    return len(tokenizer.encode(texto)) / len(texto.split())
