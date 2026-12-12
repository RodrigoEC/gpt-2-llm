"""Cronograma do learning rate do Apêndice D do livro: warmup linear e depois cosine decay.

Segue o `train_model` do Apêndice D: no passo `p` (contando de 0),

- warmup (`p < warmup`): o lr sobe em linha reta de `lr_inicial` até `lr_pico`;
- depois: o lr desce em meia curva de cosseno de `lr_pico` até `lr_minimo` no último passo.

O lr depende só do passo, então retomar um treino no passo `p` volta ao mesmo ponto da curva.

Adaptado de `appendix-D` de LLMs-from-scratch:
Copyright (c) Sebastian Raschka, Apache License 2.0 (https://github.com/rasbt/LLMs-from-scratch).
"""

import math
from dataclasses import asdict, dataclass

# Valores do Apêndice D do livro
LR_INICIAL = 3e-5
LR_MINIMO = 1e-6
FRACAO_WARMUP = 0.2      # o livro usa 20% dos passos de warmup
MAX_NORMA_GRAD = 1.0     # gradient clipping (só depois do warmup, como no livro)


@dataclass(frozen=True)
class AgendaLR:
    total_passos: int
    lr_pico: float
    lr_inicial: float = LR_INICIAL
    lr_minimo: float = LR_MINIMO
    fracao_warmup: float = FRACAO_WARMUP

    def __post_init__(self):
        if self.total_passos <= 0:
            raise ValueError(f"total_passos deve ser positivo, não {self.total_passos}")
        if not 0 <= self.fracao_warmup < 1:
            raise ValueError(f"fracao_warmup deve estar em [0, 1), não {self.fracao_warmup}")

    @property
    def warmup(self):
        """Número de passos de warmup."""
        return int(self.fracao_warmup * self.total_passos)

    def __call__(self, passo):
        """Learning rate do passo `passo` (0 = primeiro passo)."""
        if passo < self.warmup:
            return self.lr_inicial + passo * (self.lr_pico - self.lr_inicial) / self.warmup
        # Depois do último passo (ex.: treino estendido), o lr fica no mínimo
        progresso = min(1.0, (passo - self.warmup) / max(1, self.total_passos - self.warmup))
        return self.lr_minimo + (self.lr_pico - self.lr_minimo) * 0.5 * (1 + math.cos(math.pi * progresso))

    def como_dict(self):
        return asdict(self)
