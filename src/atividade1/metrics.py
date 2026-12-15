"""Bits por byte (BPB) na validação.

BPB = soma das losses (em nats) / (ln 2 × número de bytes)

Permite comparar modelos com tokenizadores diferentes. Usa as janelas sem sobreposição
do val_loader; os poucos tokens do fim que não completam uma janela ficam de fora.
"""

import math

import torch


def calcular_bytes_por_token(tokenizer):
    """Bytes em UTF-8 de cada token do vocabulário."""
    bytes_por_token = torch.tensor(
        [len(tokenizer.decode([i]).encode("utf-8")) for i in range(tokenizer.n_vocab)])
    bytes_por_token[tokenizer.eot_id] = 1  # o separador conta como um caractere de quebra de linha
    return bytes_por_token


def bpb_da_loss(loss_media, n_tokens, n_bytes):
    """Converte a loss média por token (nats) em bits por byte."""
    return loss_media * n_tokens / (math.log(2) * n_bytes)


@torch.no_grad()
def bits_por_byte(model, loader, bytes_por_token, device, max_lotes=None):
    model.eval()
    soma_loss, soma_bytes = 0.0, 0
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        logits = model(xb.to(device))
        soma_loss += torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), yb.to(device).flatten(), reduction="sum").item()
        soma_bytes += bytes_por_token[yb].sum().item()
    model.train()
    return soma_loss / (math.log(2) * soma_bytes)


@torch.no_grad()
def perda_por_posicao(model, loader, bytes_por_token, device, max_lotes=None):
    """Loss média por posição dentro da janela, além da loss, do BPB e da perplexidade gerais.

    Serve para o teste de extrapolação do RoPE: com janelas maiores que as do treino, as posições
    além do contexto de treino são as que dependem de distâncias que o modelo nunca viu.
    `perda_por_posicao[p]` é a loss média dos tokens na posição p (prevendo o token p + 1).
    """
    model.eval()
    soma_pos, n_pos = None, None
    soma_bytes = 0
    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        logits = model(xb.to(device)).float()
        
        perdas = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), yb.to(device).flatten(), reduction="none").view(yb.shape)
        
        if soma_pos is None:
            soma_pos = torch.zeros(yb.shape[1], dtype=torch.float64)
            n_pos = torch.zeros(yb.shape[1], dtype=torch.int64)
            
        soma_pos += perdas.sum(0).cpu().double()  # MPS não tem float64: converte na CPU; todas as janelas têm o mesmo tamanho
        n_pos += yb.shape[0]
        soma_bytes += bytes_por_token[yb].sum().item()
    model.train()
    soma, n = soma_pos.sum().item(), n_pos.sum().item()
    loss = soma / n
    return {
        "loss": loss,
        "bpb": soma / (math.log(2) * soma_bytes),
        "perplexidade": math.exp(loss),
        "n_tokens": n,
        "perda_por_posicao": (soma_pos / n_pos).tolist(),
    }
