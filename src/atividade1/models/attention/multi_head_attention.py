"""Atenção multi-cabeça causal do livro (cap. 3), na versão ingênua: monta a matriz T × T.

Copiado de `llms_from_scratch.ch03`:
Copyright (c) Sebastian Raschka, Apache License 2.0
(https://github.com/rasbt/LLMs-from-scratch, ver LLMs-from-scratch/LICENSE.txt).

Duas adições para o RoPE: `rope=(cos, sin)` no forward gira Q e K antes do produto, e a máscara
causal é refeita no tamanho certo quando a janela passa do `context_length` (avaliação em 512
e 1024 de um modelo treinado com 256).
"""

import torch
import torch.nn as nn

from ..rope import apply_rope


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by n_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads  # Reduce the projection dim to match desired output dim

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)  # Linear layer to combine head outputs
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x, rope=None):
        b, num_tokens, d_in = x.shape

        keys = self.W_key(x)  # Shape: (b, num_tokens, d_out)
        queries = self.W_query(x)
        values = self.W_value(x)

        # We implicitly split the matrix by adding a `num_heads` dimension
        # Unroll last dim: (b, num_tokens, d_out) -> (b, num_tokens, num_heads, head_dim)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)

        # Transpose: (b, num_tokens, num_heads, head_dim) -> (b, num_heads, num_tokens, head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        if rope is not None:  # posição relativa: gira Q e K (V fica como está)
            queries, keys = apply_rope(queries, *rope), apply_rope(keys, *rope)

        # Compute scaled dot-product attention (aka self-attention) with a causal mask
        attn_scores = queries @ keys.transpose(2, 3)  # Dot product for each head

        # Original mask truncated to the number of tokens and converted to boolean
        if num_tokens <= self.mask.shape[0]:
            mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        else:  # janela maior que a do treino (só acontece com RoPE)
            mask_bool = torch.ones(num_tokens, num_tokens, dtype=torch.bool,
                                   device=x.device).triu(diagonal=1)

        # Use the mask to fill attention scores
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Shape: (b, num_tokens, num_heads, head_dim)
        context_vec = (attn_weights @ values).transpose(1, 2)

        # Combine heads, where self.d_out = self.num_heads * self.head_dim
        context_vec = context_vec.reshape(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)  # optional projection

        return context_vec
