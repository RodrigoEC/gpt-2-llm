"""Checkpoint e retomada do treino."""

import os

import torch


def salvar_checkpoint(caminho, model, optimizer, passo, epoca, lote_na_epoca, extra=None):
    """Salva modelo, otimizador e posição no treino.

    Grava num arquivo temporário e depois renomeia, para que uma interrupção no meio
    da gravação não corrompa o checkpoint anterior.
    """
    temporario = f"{caminho}.tmp"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "passo": passo, "epoca": epoca, "lote_na_epoca": lote_na_epoca,
                "extra": extra or {}}, temporario)
    os.replace(temporario, caminho)


def carregar_checkpoint(caminho, model, optimizer, device=None, conferir=None):
    """Carrega pesos e otimizador. `conferir(extra)`, se dado, roda antes de carregar os pesos
    (para recusar um checkpoint incompatível com uma mensagem clara)."""
    # Carrega na CPU: load_state_dict já copia pesos e estado do otimizador para o dispositivo
    # dos parâmetros, e o estado do gerador aleatório precisa ficar na CPU.
    # weights_only=False porque o checkpoint também guarda listas e o estado do gerador.
    ck = torch.load(caminho, map_location="cpu", weights_only=False)
    if conferir is not None:
        conferir(ck["extra"])
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    return ck["passo"], ck["epoca"], ck["lote_na_epoca"], ck["extra"]
