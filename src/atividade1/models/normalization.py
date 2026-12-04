"""LayerNorm do livro (cap. 4).

Copiado de `llms_from_scratch.ch04`:
Copyright (c) Sebastian Raschka, Apache License 2.0
(https://github.com/rasbt/LLMs-from-scratch, ver LLMs-from-scratch/LICENSE.txt).
"""

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift
