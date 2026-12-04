"""Otimizações: a atenção com SDPA faz a mesma conta que a do livro, e o treino com precisão
mista salva e retoma corretamente."""

import numpy as np
import pytest
import torch

from atividade1.data import criar_dataloader, lotes_da_epoca
from atividade1.models import (BasicModel, FlashMultiHeadAttention, MultiHeadAttention,
                               contar_parametros, detectar_atencao)
from atividade1.training import ModelTrainer

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.1, "qkv_bias": False}


def test_flash_igual_a_atencao_do_livro():
    torch.manual_seed(0)
    livro = MultiHeadAttention(16, 16, context_length=8, dropout=0.0, num_heads=2)
    flash = FlashMultiHeadAttention(16, 16, context_length=8, dropout=0.0, num_heads=2)
    with torch.no_grad():  # mesmos pesos: qkv = [W_query; W_key; W_value]
        flash.qkv.weight.copy_(torch.cat([livro.W_query.weight, livro.W_key.weight,
                                          livro.W_value.weight]))
        flash.out_proj.load_state_dict(livro.out_proj.state_dict())
    x = torch.randn(3, 8, 16)
    assert torch.allclose(livro(x), flash(x), atol=1e-6)
    # contexto menor que o máximo também respeita a máscara causal
    assert torch.allclose(livro(x[:, :5]), flash(x[:, :5]), atol=1e-6)


def test_flash_e_causal():
    torch.manual_seed(0)
    att = FlashMultiHeadAttention(16, 16, context_length=8, dropout=0.0, num_heads=2).eval()
    x = torch.randn(1, 8, 16)
    y = x.clone()
    y[:, 5:] = torch.randn(1, 3, 16)  # mudar o futuro não muda as saídas do passado
    assert torch.allclose(att(x)[:, :5], att(y)[:, :5], atol=1e-6)


def test_modelo_flash_mesmos_parametros_e_deteccao():
    ingenua, flash = BasicModel(CFG), BasicModel(CFG, atencao="flash")
    assert contar_parametros(ingenua) == contar_parametros(flash)
    assert flash(torch.randint(0, 50, (2, 8))).shape == (2, 8, 50)
    assert detectar_atencao(ingenua.state_dict()) == "ingenua"
    assert detectar_atencao(flash.state_dict()) == "flash"


class TokenizadorFalso:
    def encode(self, texto, allowed_special=None):
        return [1, 2, 3]

    def decode(self, ids):
        return " ".join(map(str, ids))


def criar_trainer(checkpoint_path, atencao="flash", precisao="bf16"):
    ids = np.random.default_rng(0).integers(0, CFG["vocab_size"], 200).astype(np.uint16)
    loader = criar_dataloader(ids, 4, 8, 8, num_workers=0)
    torch.manual_seed(123)
    model = BasicModel(CFG, atencao=atencao)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    return ModelTrainer(
        model, opt, loader, loader, "cpu", TokenizadorFalso(),
        eval_freq=3, eval_iter=1, start_context="x",
        lotes_da_epoca=lambda e, p: lotes_da_epoca(ids, e, 4, 8, pular=p, num_workers=0),
        checkpoint_path=checkpoint_path, checkpoint_every=4,
        metadados={"config": CFG, "batch_size": 4, "atencao": atencao, "precisao": precisao},
        precisao=precisao)


def test_precisao_mista_treina_e_retoma(tmp_path):
    continuo = criar_trainer(tmp_path / "a.pt")
    hist = continuo.train(num_epochs=2, max_steps=8)
    assert all(np.isfinite(hist["train_losses"]))

    criar_trainer(tmp_path / "b.pt").train(num_epochs=2, max_steps=5)
    retomado = criar_trainer(tmp_path / "b.pt")
    retomado.load_checkpoint()
    retomado.train(num_epochs=2, max_steps=8)
    for pa, pb in zip(continuo.model.parameters(), retomado.model.parameters()):
        assert torch.equal(pa, pb)


def test_retomar_com_outra_atencao_falha(tmp_path):
    criar_trainer(tmp_path / "c.pt").train(num_epochs=1, max_steps=2)
    with pytest.raises(ValueError, match="atencao"):
        criar_trainer(tmp_path / "c.pt", atencao="ingenua").load_checkpoint()


def test_precisao_invalida():
    with pytest.raises(ValueError, match="precisao"):
        criar_trainer(None, precisao="fp8")
