"""MoE: o despacho com capacidade faz a mesma conta que um laço token a token, a loss de
balanceamento se comporta como no Switch Transformer, as duas variações têm os parâmetros
prometidos e o treino com MoE salva e retoma corretamente."""

import numpy as np
import pytest
import torch

from atividade1.data import criar_dataloader, lotes_da_epoca
from atividade1.models import (BasicModel, MoEFeedForward, MoEMesmosAtivos, MoEMesmosTotais,
                               contar_parametros, contar_parametros_ativos, detectar_feed_forward)
from atividade1.training import ModelTrainer

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}
MOE = {"num_experts": 4, "top_k": 2}


def referencia(moe, x):
    """MoE sem truques: para cada token, soma g_i · FFN_i(x) dos top_k especialistas."""
    saida = torch.zeros_like(x)
    for b in range(x.shape[0]):
        for t in range(x.shape[1]):
            v = x[b, t]
            p = torch.softmax(moe.router.weight @ v, dim=-1)
            pesos, idx = torch.topk(p, moe.top_k)
            pesos = pesos / pesos.sum()
            for g, i in zip(pesos, idx):
                h = moe.gelu(v @ moe.w1[i] + moe.b1[i])
                saida[b, t] += g * (h @ moe.w2[i] + moe.b2[i])
    return saida


def test_moe_igual_a_referencia_sem_descarte():
    torch.manual_seed(0)
    moe = MoEFeedForward(CFG, num_experts=4, top_k=2, dim_oculta=24).eval()  # eval: sem descarte
    x = torch.randn(3, 5, 16)
    y, info = moe(x)
    assert torch.allclose(y, referencia(moe, x), atol=1e-5)
    assert info["descartados"].item() == 0
    assert info["contagem"].sum().item() == 3 * 5 * 2
    assert info["escolhas"].shape == (3, 5, 2)


def test_capacidade_descarta_excedentes():
    torch.manual_seed(0)
    moe = MoEFeedForward(CFG, num_experts=4, top_k=2, dim_oculta=24, fator_capacidade=0.5).train()
    with torch.no_grad():  # empurra quase todos os tokens para os especialistas 0 e 1
        moe.router.weight.zero_()
        moe.router.weight[0, 0] = moe.router.weight[1, 1] = 5.0
    x = torch.randn(2, 8, 16).abs()
    y, info = moe(x)
    cap = moe.capacidade(16)
    esperado = sum(max(0, int(c) - cap) for c in info["contagem"])
    assert info["descartados"].item() == esperado > 0
    # Um token cujas duas escolhas foram descartadas sai zerado (o residual do bloco o carrega)
    assert torch.isfinite(y).all()


def test_loss_de_balanceamento():
    moe = MoEFeedForward(CFG, num_experts=4, top_k=2, dim_oculta=24)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        moe.router.weight.zero_()   # probabilidades uniformes: L_aux = 1
    assert moe(x)[1]["aux"].item() == pytest.approx(1.0)
    with torch.no_grad():
        moe.router.weight.zero_()
        moe.router.weight[0] = 10.0
    x = x.abs()                      # todos preferem o especialista 0: L_aux > 1
    assert moe(x)[1]["aux"].item() > 1.5


def test_gradiente_chega_ao_roteador():
    torch.manual_seed(0)
    moe = MoEFeedForward(CFG, num_experts=4, top_k=2, dim_oculta=24)
    y, info = moe(torch.randn(2, 8, 16))
    (y.sum() + info["aux"]).backward()
    assert moe.router.weight.grad.abs().sum() > 0
    assert moe.w1.grad.abs().sum() > 0


def test_parametros_das_variacoes():
    denso = BasicModel(CFG)
    ativos = BasicModel(CFG, feed_forward="moe-ativos", moe=MOE)
    totais = BasicModel(CFG, feed_forward="moe-totais", moe=MOE)
    d, camadas, e, k = CFG["emb_dim"], CFG["n_layers"], MOE["num_experts"], MOE["top_k"]
    roteador = d * e
    assert ativos.trf_blocks[0].ff.dim_oculta == 4 * d // k
    assert totais.trf_blocks[0].ff.dim_oculta == 4 * d // e
    # Ativos: as k partes ativas somam a matriz do denso (só o viés de saída se repete k vezes)
    assert contar_parametros_ativos(ativos) == (contar_parametros(denso)[0]
                                                + camadas * (roteador + (k - 1) * d))
    # Totais: os E especialistas somam a matriz do denso (o viés de saída se repete E vezes)
    assert contar_parametros(totais)[0] == (contar_parametros(denso)[0]
                                            + camadas * (roteador + (e - 1) * d))
    assert contar_parametros_ativos(denso) == contar_parametros(denso)[0]


@pytest.mark.parametrize("nome", ["moe-ativos", "moe-totais"])
def test_detectar_feed_forward(nome):
    model = BasicModel(CFG, atencao="flash", feed_forward=nome, moe=MOE)
    assert detectar_feed_forward(model.state_dict(), CFG) == (nome, MOE)
    assert detectar_feed_forward(BasicModel(CFG).state_dict(), CFG) == ("denso", None)
    logits, info = model(torch.randint(0, 50, (2, 8)), com_info=True)
    assert logits.shape == (2, 8, 50) and info["contagem"].shape == (2, 4)
    assert isinstance(model(torch.randint(0, 50, (2, 8))), torch.Tensor)  # geração não muda


class TokenizadorFalso:
    def encode(self, texto, allowed_special=None):
        return [1, 2, 3]

    def decode(self, ids):
        return " ".join(map(str, ids))


def criar_trainer(checkpoint_path, feed_forward="moe-ativos"):
    ids = np.random.default_rng(0).integers(0, CFG["vocab_size"], 200).astype(np.uint16)
    loader = criar_dataloader(ids, 4, 8, 8, num_workers=0)
    torch.manual_seed(123)
    model = BasicModel(CFG, atencao="flash", feed_forward=feed_forward, moe=MOE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    return ModelTrainer(
        model, opt, loader, loader, "cpu", TokenizadorFalso(),
        eval_freq=3, eval_iter=1, start_context="x",
        lotes_da_epoca=lambda e, p: lotes_da_epoca(ids, e, 4, 8, pular=p, num_workers=0),
        checkpoint_path=checkpoint_path, checkpoint_every=4,
        metadados={"config": CFG, "feed_forward": feed_forward, "moe": MOE},
        precisao="bf16")


def test_treino_moe_registra_uso_e_retoma(tmp_path):
    continuo = criar_trainer(tmp_path / "a.pt")
    hist = continuo.train(num_epochs=2, max_steps=8)
    assert all(np.isfinite(hist["train_losses"]))
    assert len(hist["moe"]) == len(hist["val_losses"])
    for reg in hist["moe"]:
        assert np.allclose(np.sum(reg["uso"], axis=1), 1.0)
        assert reg["aux"] >= 1.0 - 1e-4   # o mínimo teórico é 1 (carga uniforme)

    criar_trainer(tmp_path / "b.pt").train(num_epochs=2, max_steps=5)
    retomado = criar_trainer(tmp_path / "b.pt")
    retomado.load_checkpoint()
    hist_b = retomado.train(num_epochs=2, max_steps=8)
    for pa, pb in zip(continuo.model.parameters(), retomado.model.parameters()):
        assert torch.equal(pa, pb)
    assert len(hist_b["moe"]) == len(hist["moe"])


def test_retomar_com_outro_feed_forward_falha(tmp_path):
    criar_trainer(tmp_path / "c.pt").train(num_epochs=1, max_steps=2)
    with pytest.raises(ValueError, match="feed_forward"):
        criar_trainer(tmp_path / "c.pt", feed_forward="moe-totais").load_checkpoint()
