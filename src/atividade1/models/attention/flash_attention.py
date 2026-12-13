"""Atenção multi-cabeça causal otimizada: QKV unificado + `scaled_dot_product_attention`.

Mesma matemática da `MultiHeadAttention` do livro, com duas diferenças:

- Q, K e V saem de **uma** camada linear (`qkv`, com 3 × d_out saídas) em vez de três: uma
  multiplicação de matriz grande no lugar de três pequenas.
- A atenção é feita por `torch.nn.functional.scaled_dot_product_attention` com `is_causal=True`.
  O PyTorch escolhe o kernel (FlashAttention, memory-efficient ou o matemático), que processa
  Q × Kᵀ em blocos e nunca monta a matriz T × T inteira na memória. Por isso não há `mask`.

Com `rope=(cos, sin)` no forward (modelo com `posicao="rope"`), Q e K são girados antes da atenção.

Baseado em `ch05/10_llm-training-speed/01_opt_single_gpu.py` de
https://github.com/rasbt/LLMs-from-scratch (Copyright (c) Sebastian Raschka, Apache License 2.0).
"""

import torch.nn as nn
import torch.nn.functional as F

from ..rope import apply_rope


class FlashMultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by n_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.context_length = context_length

        self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)  # W_query, W_key e W_value juntos
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = dropout  # probabilidade, aplicada dentro do kernel só no treino

    def forward(self, x, rope=None):
        b, num_tokens, _ = x.shape

        # (b, T, 3 * d_out) -> (b, T, 3, heads, head_dim) -> (3, b, heads, T, head_dim)
        qkv = self.qkv(x).view(b, num_tokens, 3, self.num_heads, self.head_dim)
        queries, keys, values = qkv.permute(2, 0, 3, 1, 4)
        if rope is not None:  # posição relativa: gira Q e K (V fica como está)
            queries, keys = apply_rope(queries, *rope), apply_rope(keys, *rope)

        context_vec = F.scaled_dot_product_attention(
            queries, keys, values,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )  # (b, heads, T, head_dim)

        context_vec = context_vec.transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)
