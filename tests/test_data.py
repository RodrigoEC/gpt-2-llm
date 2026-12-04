import numpy as np
import torch

from atividade1.checkpoint import carregar_checkpoint, salvar_checkpoint
from atividade1.config import GPT_CONFIG
from atividade1.data import GPTDatasetTokens, criar_dataloader
from atividade1.models import BasicModel


def test_janelas_deslocadas_uma_posicao():
    ids = np.arange(1000, dtype=np.uint16)
    ds = GPTDatasetTokens(ids, max_length=64, stride=64)
    x, y = ds[3]
    assert torch.equal(x[1:], y[:-1])
    assert x[0].item() == 3 * 64


def test_mesmo_numero_de_janelas_que_o_livro():
    ids = np.arange(1000, dtype=np.uint16)
    ds = GPTDatasetTokens(ids, max_length=64, stride=32)
    assert len(ds) == len(range(0, 1000 - 64, 32))


def test_embaralhamento_reprodutivel():
    ids = np.arange(5000, dtype=np.uint16)
    a = next(iter(criar_dataloader(ids, batch_size=4, max_length=16, stride=16, num_workers=0, seed=7)))
    b = next(iter(criar_dataloader(ids, batch_size=4, max_length=16, stride=16, num_workers=0, seed=7)))
    assert torch.equal(a[0], b[0])


def test_modelo_e_checkpoint(tmp_path):
    model = BasicModel(GPT_CONFIG)
    x = torch.randint(0, GPT_CONFIG["vocab_size"], (2, 32))
    assert model(x).shape == (2, 32, GPT_CONFIG["vocab_size"])

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4)
    caminho = tmp_path / "ck.pt"
    salvar_checkpoint(caminho, model, optimizer, passo=10, epoca=0, lote_na_epoca=10)
    assert carregar_checkpoint(caminho, model, optimizer, "cpu")[:3] == (10, 0, 10)
