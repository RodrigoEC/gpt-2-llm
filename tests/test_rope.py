"""RoPE (treino 4): a posição só entra pela distância, Q e K são girados e V não, o modelo roda
com janelas maiores que a do treino e a avaliação por posição soma certo."""

import math

import numpy as np
import pytest
import torch

from atividade1.cli.avaliar_contexto import avaliar_contextos, faixas_de_posicao
from atividade1.data import criar_dataloader
from atividade1.metrics import bits_por_byte, perda_por_posicao
from atividade1.models import (BasicModel, FlashMultiHeadAttention, MultiHeadAttention,
                               contar_parametros, detectar_posicao)
from atividade1.models.rope import apply_rope, compute_rope_params

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 2, "drop_rate": 0.0, "qkv_bias": False}


def test_score_depende_so_da_distancia():
    """q na posição m e k na posição n: o produto girado é o mesmo para (m + s, n + s)."""
    torch.manual_seed(0)
    head_dim = 16
    cos, sin = compute_rope_params(head_dim, context_length=2048)
    q, k = torch.randn(head_dim), torch.randn(head_dim)

    def girar(v, posicao):
        x = torch.zeros(1, 1, posicao + 1, head_dim)
        x[0, 0, posicao] = v
        return apply_rope(x, cos, sin)[0, 0, posicao]

    def score(m, n):
        return (girar(q, m) @ girar(k, n)).item()

    for m, n in [(5, 2), (40, 3), (200, 199)]:
        for s in [1, 300, 1500]:
            assert score(m, n) == pytest.approx(score(m + s, n + s), abs=1e-3)
    assert score(5, 2) != pytest.approx(score(5, 4), abs=1e-3)  # a distância importa


def test_rotacao_preserva_a_norma_e_posicao_zero_nao_gira():
    cos, sin = compute_rope_params(8, context_length=16)
    x = torch.randn(2, 3, 16, 8)
    girado = apply_rope(x, cos, sin)
    assert torch.allclose(girado.norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    assert torch.allclose(girado[:, :, 0], x[:, :, 0])


@pytest.mark.parametrize("classe", [MultiHeadAttention, FlashMultiHeadAttention])
def test_atencao_gira_q_e_k_mas_nao_v(classe):
    """Com uma janela de 1 token o softmax é 1 e a saída é só V: o RoPE não pode mudá-la."""
    torch.manual_seed(0)
    att = classe(16, 16, context_length=8, dropout=0.0, num_heads=2).eval()
    cos, sin = compute_rope_params(8, context_length=8)
    deslocado = (cos[5:6], sin[5:6])  # finge que o token está na posição 5
    x = torch.randn(2, 1, 16)
    assert torch.allclose(att(x), att(x, rope=deslocado), atol=1e-6)
    # com mais tokens o RoPE muda os scores e, portanto, a saída
    x = torch.randn(2, 8, 16)
    assert not torch.allclose(att(x), att(x, rope=(cos, sin)), atol=1e-4)


def test_flash_e_ingenua_iguais_com_rope():
    torch.manual_seed(0)
    livro = MultiHeadAttention(16, 16, context_length=8, dropout=0.0, num_heads=2)
    flash = FlashMultiHeadAttention(16, 16, context_length=8, dropout=0.0, num_heads=2)
    with torch.no_grad():
        flash.qkv.weight.copy_(torch.cat([livro.W_query.weight, livro.W_key.weight,
                                          livro.W_value.weight]))
        flash.out_proj.load_state_dict(livro.out_proj.state_dict())
    cos, sin = compute_rope_params(8, context_length=32)
    x = torch.randn(3, 32, 16)  # maior que o context_length: a máscara da ingênua é refeita
    assert torch.allclose(livro(x, rope=(cos, sin)), flash(x, rope=(cos, sin)), atol=1e-5)


def test_modelo_rope_sem_pos_emb_e_deteccao():
    aprendida, rope = BasicModel(CFG), BasicModel(CFG, posicao="rope")
    assert "pos_emb.weight" not in rope.state_dict()
    assert not any("rope" in k for k in rope.state_dict())  # cos/sin não são pesos
    diferenca = contar_parametros(aprendida)[0] - contar_parametros(rope)[0]
    assert diferenca == CFG["context_length"] * CFG["emb_dim"]
    assert detectar_posicao(aprendida.state_dict()) == "aprendida"
    assert detectar_posicao(rope.state_dict()) == "rope"
    with pytest.raises(ValueError, match="posicao"):
        BasicModel(CFG, posicao="sinusoidal")


@pytest.mark.parametrize("atencao", ["ingenua", "flash"])
def test_rope_roda_com_janela_maior_e_aprendida_nao(atencao):
    torch.manual_seed(0)
    rope = BasicModel(CFG, atencao=atencao, posicao="rope").eval()
    idx = torch.randint(0, 50, (2, 32))  # 4× o contexto de treino
    with torch.no_grad():
        longo = rope(idx)
        # causal: as primeiras 8 posições dão o mesmo resultado com ou sem o resto da janela
        assert torch.allclose(longo[:, :8], rope(idx[:, :8]), atol=1e-5)
    assert longo.shape == (2, 32, 50) and torch.isfinite(longo).all()
    with pytest.raises(ValueError, match="aprendido"):
        BasicModel(CFG, atencao=atencao)(idx)


def test_perda_por_posicao_bate_com_o_bpb():
    torch.manual_seed(0)
    model = BasicModel(CFG, posicao="rope")
    ids = np.random.default_rng(0).integers(0, 50, 300).astype(np.uint16)
    bytes_por_token = torch.randint(1, 5, (50,))
    loader = criar_dataloader(ids, 4, 8, 8, shuffle=False, drop_last=False, num_workers=0)
    r = perda_por_posicao(model, loader, bytes_por_token, "cpu")
    assert r["bpb"] == pytest.approx(bits_por_byte(model, loader, bytes_por_token, "cpu"))
    assert r["loss"] == pytest.approx(sum(r["perda_por_posicao"]) / 8)
    assert r["perplexidade"] == pytest.approx(math.exp(r["loss"]))
    assert r["n_tokens"] == len(loader.dataset) * 8


def test_faixas_e_avaliar_contextos():
    assert faixas_de_posicao([1.0] * 4 + [3.0] * 4 + [5.0] * 2, 4) == {
        "0-3": 1.0, "4-7": 3.0, "8-9": 5.0}
    ids = np.random.default_rng(1).integers(0, 50, 400).astype(np.uint16)
    bytes_por_token = torch.ones(50, dtype=torch.long)
    rope = avaliar_contextos(BasicModel(CFG, posicao="rope"), ids, [8, 16, 32], 4,
                             bytes_por_token, "cpu")
    assert list(rope[32]["faixas"]) == ["0-7", "8-15", "16-23", "24-31"]
    aprendida = avaliar_contextos(BasicModel(CFG), ids, [8, 16], 4, bytes_por_token, "cpu")
    assert aprendida[8] is not None and aprendida[16] is None
