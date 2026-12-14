"""Configuração do modelo base e caminhos padrão."""

import os

import torch

# Configuração base da atividade (~11M parâmetros)
GPT_CONFIG = {
    "vocab_size": 16000,     # tokenizador de referência
    "context_length": 256,   # contexto da configuração base da atividade
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 4,
    "drop_rate": 0.1,
    "qkv_bias": False,
}

# Mixture of Experts (treinos 2 e 3): 8 especialistas, top-2, loss de balanceamento do Switch
MOE = {
    "num_experts": 8,
    "top_k": 2,
    "fator_capacidade": 1.25,   # só no treino; na avaliação nenhum token é descartado
}
COEF_BALANCEAMENTO = 0.01      # α da loss auxiliar (Switch Transformer)

# Prompts fixos da disciplina para as amostras geradas
PROMPTS_FIXOS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]

BATCH_SIZE = 64  # ajuste conforme a memória da GPU
LEARNING_RATE = 4e-4
WEIGHT_DECAY = 0.1
SEED = 123

# Pastas padrão (podem ser trocadas pelas variáveis de ambiente ou pela linha de comando)
DATA_DIR = os.environ.get("ATIVIDADE1_DATA_DIR", "corpus")
WORK_DIR = os.environ.get("ATIVIDADE1_WORK_DIR", "artifacts")


def escolher_dispositivo(nome="auto"):
    """'auto' usa CUDA se houver, depois MPS (Apple Silicon), senão CPU."""
    if nome != "auto":
        return torch.device(nome)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def descrever_dispositivo(device):
    if device.type == "cuda":
        return f"{device} | {torch.cuda.get_device_name(0)}"
    if device.type == "mps":
        return f"{device} | Apple Silicon (MPS)"
    return f"{device} | sem GPU"
