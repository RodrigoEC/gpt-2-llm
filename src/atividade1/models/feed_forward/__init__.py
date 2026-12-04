"""Módulos feed-forward. Cada variação (ex.: MoE) fica no seu próprio arquivo."""

from .feed_forward import GELU, FeedForward

__all__ = ["FeedForward", "GELU"]
