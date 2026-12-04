"""Implementações dos modelos.

- `base_model.py`: o modelo base (`BasicModel`) e o `TransformerBlock`.
- `attention/`: módulos de atenção (`MultiHeadAttention` do livro e `FlashMultiHeadAttention`).
- `feed_forward/`: módulos feed-forward (hoje, o `FeedForward` denso do livro).
- `normalization.py`: `LayerNorm`.
- `utils.py`: funções comuns a todos os modelos.

Cada variação nova fica no seu próprio arquivo, ao lado da original.
"""

from .attention import ATENCOES, FlashMultiHeadAttention, MultiHeadAttention
from .base_model import BasicModel, TransformerBlock
from .feed_forward import GELU, FeedForward
from .normalization import LayerNorm
from .utils import contar_parametros, detectar_atencao, generate_text_simple

__all__ = [
    "BasicModel", "TransformerBlock", "ATENCOES", "MultiHeadAttention", "FlashMultiHeadAttention",
    "FeedForward", "GELU", "LayerNorm", "contar_parametros", "detectar_atencao", "generate_text_simple",
]
