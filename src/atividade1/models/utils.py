"""Funções que servem para qualquer modelo da pasta `models/`.

`generate_text_simple` foi copiada de `llms_from_scratch.ch04`:
Copyright (c) Sebastian Raschka, Apache License 2.0 (https://github.com/rasbt/LLMs-from-scratch).
"""

import torch


def generate_text_simple(model, idx, max_new_tokens, context_size):
    # idx is (B, T) array of indices in the current context
    for _ in range(max_new_tokens):

        # Crop current context if it exceeds the supported context size
        idx_cond = idx[:, -context_size:]

        # Get the predictions
        with torch.no_grad():
            logits = model(idx_cond)

        # Focus only on the last time step
        # (batch, n_token, vocab_size) becomes (batch, vocab_size)
        logits = logits[:, -1, :]

        # Get the idx of the vocab entry with the highest logits value
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)  # (batch, 1)

        # Append sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1)  # (batch, n_tokens+1)

    return idx


def detectar_atencao(state_dict):
    """Descobre, pelos nomes dos pesos, com qual atenção um `modelo.pt` foi treinado."""
    if any(k.endswith("att.qkv.weight") for k in state_dict):
        return "flash"
    return "ingenua"


def contar_parametros(model):
    """Total de parâmetros e o total se a cabeça de saída compartilhasse os pesos do embedding."""
    total = sum(p.numel() for p in model.parameters())
    return total, total - model.out_head.weight.numel()
