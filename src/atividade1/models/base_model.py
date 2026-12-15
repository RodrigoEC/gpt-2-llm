"""Modelo base (`BasicModel`): o GPTModel do livro (caps. 3 e 4), sem otimizações.

Copiado de `llms_from_scratch.ch03` e `llms_from_scratch.ch04`:
Copyright (c) Sebastian Raschka, Apache License 2.0
(https://github.com/rasbt/LLMs-from-scratch, ver LLMs-from-scratch/LICENSE.txt).

Este arquivo monta o modelo (TransformerBlock e BasicModel). As peças ficam nas pastas
`attention/` e `feed_forward/` e em `normalization.py`, para que as variações da atividade
(FlashAttention, MoE, ...) possam ser criadas ao lado das originais e trocadas no bloco.

`posicao` escolhe como o modelo sabe a ordem dos tokens: "aprendida" é o embedding posicional
do livro (uma tabela de `context_length` vetores somada na entrada); "rope" tira essa tabela e
gira Q e K em todas as camadas (ver `rope.py`), o que deixa o modelo rodar com janelas maiores
que a do treino.
"""

import torch
import torch.nn as nn

from .attention import ATENCOES
from .feed_forward import FEED_FORWARDS
from .normalization import LayerNorm
from .rope import compute_rope_params

POSICOES = ("aprendida", "rope")


class TransformerBlock(nn.Module):
    """`atencao` escolhe o módulo de atenção em `ATENCOES` ("ingenua" = a do livro, "flash" = SDPA).

    `feed_forward` escolhe o FFN em `FEED_FORWARDS` ("denso" = o do livro, "moe-ativos" ou
    "moe-totais"); `moe` são os argumentos do MoE (num_experts, top_k, fator_capacidade).
    O forward devolve `(x, info)`: `info` é o dicionário do MoE, ou None no FFN denso.
    """

    def __init__(self, cfg, atencao="ingenua", feed_forward="denso", moe=None):
        super().__init__()
        self.att = ATENCOES[atencao](
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"])
        classe_ff = FEED_FORWARDS[feed_forward]
        self.moe = getattr(classe_ff, "moe", False)
        self.ff = classe_ff(cfg, **(moe or {})) if self.moe else classe_ff(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_resid = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, rope=None):
        # Shortcut connection for attention block
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, rope=rope)   # Shape [batch_size, num_tokens, emb_size]
        x = self.drop_resid(x)
        x = x + shortcut  # Add the original input back

        # Shortcut connection for feed-forward block
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        info = None
        if self.moe:
            x, info = x   # o MoE devolve também a loss de balanceamento e as escolhas
        x = self.drop_resid(x)
        x = x + shortcut  # Add the original input back

        return x, info


class BasicModel(nn.Module):
    """GPT do livro. `atencao` e `feed_forward` escolhem as peças do bloco (ver TransformerBlock);
    `posicao` escolhe entre o embedding posicional aprendido e o RoPE.

    `forward(idx)` devolve os logits. `forward(idx, com_info=True)` devolve `(logits, info)`,
    com `info` = `{"aux": soma das losses de balanceamento, "contagem": (camadas, E),
    "descartados": total, "escolhas": [(b, T, top_k) por camada]}` no MoE, ou None no denso.
    """

    def __init__(self, cfg, atencao="ingenua", feed_forward="denso", moe=None, posicao="aprendida"):
        super().__init__()
        if posicao not in POSICOES:
            raise ValueError(f"posicao deve ser uma de {POSICOES}, não {posicao!r}")
        
        self.atencao = atencao
        self.feed_forward = feed_forward
        self.posicao = posicao
        self.context_length = cfg["context_length"]
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        
        if posicao == "aprendida":
            self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        else:
            # cos/sin de cada posição do contexto de treino. Não são pesos (nada é aprendido),
            # por isso ficam fora do state_dict: um modelo.pt com RoPE é o do livro sem pos_emb
            self.head_dim = cfg["emb_dim"] // cfg["n_heads"]
            cos, sin = compute_rope_params(self.head_dim, context_length=cfg["context_length"])
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg, atencao, feed_forward, moe) for _ in range(cfg["n_layers"])])
        
        self.usa_moe = self.trf_blocks[0].moe

        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def _rope(self, seq_len, device):
        """(cos, sin) das posições 0..seq_len-1; acima do contexto de treino, calculados na hora."""
        if seq_len <= self.rope_cos.shape[0]:
            return self.rope_cos[:seq_len], self.rope_sin[:seq_len]
        cos, sin = compute_rope_params(self.head_dim, context_length=seq_len)
        return cos.to(device), sin.to(device)

    def forward(self, in_idx, com_info=False):
        batch_size, seq_len = in_idx.shape
        x = self.tok_emb(in_idx)  # Shape [batch_size, num_tokens, emb_size]
        rope = None
        if self.posicao == "aprendida":
            if seq_len > self.context_length:
                raise ValueError(f"O embedding posicional aprendido só tem {self.context_length} "
                                 f"posições; a janela tem {seq_len} tokens (use posicao='rope')")
            x = x + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        else:
            rope = self._rope(seq_len, in_idx.device)
            
        x = self.drop_emb(x)
        infos = []
        for bloco in self.trf_blocks:
            x, info = bloco(x, rope=rope)
            infos.append(info)
            
        x = self.final_norm(x)
        logits = self.out_head(x)
        if not com_info:
            return logits
        if not self.usa_moe:
            return logits, None
        return logits, {
            "aux": sum(i["aux"] for i in infos),
            "contagem": torch.stack([i["contagem"] for i in infos]),
            "descartados": sum(i["descartados"] for i in infos),
            "escolhas": [i["escolhas"] for i in infos],
        }
