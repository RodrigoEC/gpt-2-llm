"""Implementações dos modelos.

- `base_model.py`: o modelo base (`BasicModel`) e o `TransformerBlock`.
- `attention/`: módulos de atenção (`MultiHeadAttention` do livro e `FlashMultiHeadAttention`).
- `feed_forward/`: módulos feed-forward (o `FeedForward` denso do livro e as duas variações MoE).
- `normalization.py`: `LayerNorm`.
- `utils.py`: funções comuns a todos os modelos.

Cada variação nova fica no seu próprio arquivo, ao lado da original.
"""

from .attention import ATENCOES, FlashMultiHeadAttention, MultiHeadAttention
from .base_model import BasicModel, TransformerBlock
from .feed_forward import (FEED_FORWARDS, GELU, FeedForward, MoEFeedForward, MoEMesmosAtivos,
                           MoEMesmosTotais)
from .normalization import LayerNorm
from .utils import (contar_parametros, contar_parametros_ativos, detectar_atencao,
                    detectar_feed_forward, generate_text_simple)

__all__ = [
    "BasicModel", "TransformerBlock", "ATENCOES", "MultiHeadAttention", "FlashMultiHeadAttention",
    "FEED_FORWARDS", "FeedForward", "GELU", "MoEFeedForward", "MoEMesmosAtivos", "MoEMesmosTotais",
    "LayerNorm", "contar_parametros", "contar_parametros_ativos", "detectar_atencao",
    "detectar_feed_forward", "generate_text_simple",
]
