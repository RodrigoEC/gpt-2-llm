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


def detectar_posicao(state_dict):
    """Embedding posicional aprendido (tem `pos_emb.weight`) ou RoPE (não tem: cos/sin não são pesos)."""
    if any(k.endswith("pos_emb.weight") for k in state_dict):
        return "aprendida"
    return "rope"


def detectar_config(state_dict, base):
    """Config de um `modelo.pt` sem registro: vocabulário, `emb_dim` e camadas saem das formas
    dos pesos. O número de cabeças não muda nenhuma forma, então vem de `base`."""
    vocab, emb_dim = state_dict["tok_emb.weight"].shape
    camadas = 1 + max(int(k.split(".")[1]) for k in state_dict if k.startswith("trf_blocks."))
    return {**base, "vocab_size": vocab, "emb_dim": emb_dim, "n_layers": camadas}


def contar_parametros(model):
    """Total de parâmetros e o total se a cabeça de saída compartilhasse os pesos do embedding."""
    total = sum(p.numel() for p in model.parameters())
    return total, total - model.out_head.weight.numel()


def detectar_feed_forward(state_dict, cfg):
    """Descobre, pelos pesos, qual FFN um `modelo.pt` usa: `(nome, argumentos do MoE ou None)`.

    O número de especialistas sai da forma do roteador, o top_k do buffer `k` e a variação
    (mesmos ativos ou mesmos totais) da dimensão oculta de cada especialista.
    """
    from .feed_forward import FEED_FORWARDS  # import local: feed_forward importa deste pacote

    chave = next((c for c in state_dict if c.endswith("ff.router.weight")), None)
    if chave is None:
        return "denso", None
    prefixo = chave[: -len("router.weight")]
    num_experts = state_dict[chave].shape[0]
    top_k = int(state_dict[prefixo + "k"])
    dim_oculta = state_dict[prefixo + "w1"].shape[-1]
    for nome, classe in FEED_FORWARDS.items():
        if getattr(classe, "moe", False) and classe.dim_oculta_para(cfg, num_experts, top_k) == dim_oculta:
            return nome, {"num_experts": num_experts, "top_k": top_k}
    raise ValueError(f"MoE com dimensão oculta {dim_oculta} não corresponde a nenhuma variação "
                     f"de FEED_FORWARDS ({num_experts} especialistas, top-{top_k})")


def contar_parametros_ativos(model):
    """Parâmetros usados por token: o total menos os especialistas que não foram escolhidos."""
    total = sum(p.numel() for p in model.parameters())
    inativos = 0
    for modulo in model.modules():
        if getattr(modulo, "moe", False) is True and hasattr(modulo, "params_por_especialista"):
            inativos += (modulo.num_experts - modulo.top_k) * modulo.params_por_especialista()
    return total - inativos
