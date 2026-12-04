"""Módulos de atenção. Cada variação fica no seu próprio arquivo.

- `multi_head_attention.py`: `MultiHeadAttention` do livro (ingênua, monta a matriz T × T).
- `flash_attention.py`: `FlashMultiHeadAttention` (QKV unificado + `scaled_dot_product_attention`).

`ATENCOES` liga o nome usado na linha de comando (`--atencao`) à classe.
"""

from .flash_attention import FlashMultiHeadAttention
from .multi_head_attention import MultiHeadAttention

ATENCOES = {
    "ingenua": MultiHeadAttention,
    "flash": FlashMultiHeadAttention,
}

__all__ = ["ATENCOES", "FlashMultiHeadAttention", "MultiHeadAttention"]
