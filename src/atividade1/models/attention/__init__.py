"""Módulos de atenção. Cada variação (ex.: FlashAttention) fica no seu próprio arquivo."""

from .multi_head_attention import MultiHeadAttention

__all__ = ["MultiHeadAttention"]
