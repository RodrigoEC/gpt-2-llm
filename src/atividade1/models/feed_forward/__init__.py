"""Módulos feed-forward. Cada variação fica no seu próprio arquivo.

- `feed_forward.py`: `FeedForward` denso do livro (Linear → GELU → Linear).
- `moe.py`: `MoEFeedForward`, a camada MoE comum (roteador top-k, loss de balanceamento, capacidade).
- `moe_ativos.py`: `MoEMesmosAtivos`, mesmos parâmetros ativos por token que o denso (treino 2).
- `moe_totais.py`: `MoEMesmosTotais`, mesmos parâmetros totais que o denso (treino 3).

`FEED_FORWARDS` liga o nome usado na linha de comando (`--feed-forward`) à classe.
"""

from .feed_forward import GELU, FeedForward
from .moe import MoEFeedForward
from .moe_ativos import MoEMesmosAtivos
from .moe_totais import MoEMesmosTotais

FEED_FORWARDS = {
    "denso": FeedForward,
    "moe-ativos": MoEMesmosAtivos,
    "moe-totais": MoEMesmosTotais,
}

__all__ = ["FEED_FORWARDS", "FeedForward", "GELU", "MoEFeedForward", "MoEMesmosAtivos",
           "MoEMesmosTotais"]
