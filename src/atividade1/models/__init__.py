"""Implementações dos modelos.

Cada variação fica no seu próprio arquivo (ex.: `base_model.py`). As funções comuns a
todos os modelos ficam em `utils.py`.
"""

from .base_model import BasicModel
from .utils import contar_parametros, generate_text_simple

__all__ = ["BasicModel", "contar_parametros", "generate_text_simple"]
