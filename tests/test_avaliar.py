"""evaluate.py (texto → BPB) e amostras dos prompts fixos."""

import numpy as np
import pytest
import torch

from atividade1.cli.amostras import gerar_amostras
from atividade1.cli.avaliar import avaliar_ids, sha256
from atividade1.cli.inferir import carregar_modelo
from atividade1.data import SEP, criar_dataloader, ler_documentos, tokenizar_documentos
from atividade1.metrics import bits_por_byte, calcular_bytes_por_token
from atividade1.models import BasicModel

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}


class TokenizadorFalso:
    """Um token por caractere (a → 1, b → 2, ...); <|endoftext|> é o 0."""
    n_vocab = CFG["vocab_size"]
    eot_id = 0

    def encode(self, texto, allowed_special=None):
        return [ord(c) - ord("a") + 1 for c in texto]

    def encode_batch(self, textos):
        return [self.encode(t) for t in textos]

    def decode(self, ids):
        return "".join(chr(i + ord("a") - 1) if i else "\n" for i in ids)


def test_ler_documentos_txt_com_e_sem_separador(tmp_path):
    corpus = tmp_path / "teste.txt"
    corpus.write_text(f"abc{SEP}de{SEP}\n", encoding="utf-8")
    assert ler_documentos(str(corpus)) == ["abc", "de"]
    solto = tmp_path / "solto.txt"
    solto.write_text("um texto só", encoding="utf-8")
    assert ler_documentos(str(solto)) == ["um texto só"]


def test_tokenizar_documentos_poe_eot_no_fim_de_cada_um():
    ids = tokenizar_documentos(["abc", "de"], TokenizadorFalso(), tamanho_lote=1)
    assert ids.tolist() == [1, 2, 3, 0, 4, 5, 0]
    assert ids.dtype == np.uint16


def test_avaliar_ids_bate_com_o_bpb_da_validacao():
    """Mesmas janelas do val_loader do treino: o BPB tem de ser o de `bits_por_byte`."""
    torch.manual_seed(0)
    model = BasicModel(CFG).eval()
    ids = np.random.default_rng(0).integers(0, CFG["vocab_size"], 100).astype(np.uint16)
    tok = TokenizadorFalso()
    bytes_por_token = calcular_bytes_por_token(tok)
    loader = criar_dataloader(ids, 4, 8, 8, shuffle=False, drop_last=False, num_workers=0)
    r = avaliar_ids(model, ids, bytes_por_token, "cpu", batch_size=3)
    assert r["bpb"] == pytest.approx(bits_por_byte(model, loader, bytes_por_token, "cpu"), rel=1e-5)
    assert r["n_tokens"] == len(loader.dataset) * 8
    assert r["perplexidade"] == pytest.approx(np.exp(r["loss"]))
    with pytest.raises(ValueError):
        avaliar_ids(model, ids[:8], bytes_por_token, "cpu")


def test_sha256_e_carregar_modelo(tmp_path):
    torch.manual_seed(0)
    model = BasicModel(CFG, posicao="rope")
    caminho = tmp_path / "modelo.pt"
    torch.save(model.state_dict(), caminho)
    assert len(sha256(caminho)) == 64 and sha256(caminho) == sha256(caminho)
    carregado = carregar_modelo(str(caminho), "cpu", CFG)
    assert carregado.posicao == "rope" and not carregado.training
    x = torch.randint(0, CFG["vocab_size"], (1, 8))
    assert torch.equal(carregado(x), model.eval()(x))


def test_gerar_amostras_greedy_e_reprodutivel():
    torch.manual_seed(0)
    model = BasicModel(CFG).eval()
    tok = TokenizadorFalso()
    a = gerar_amostras(model, tok, ["abc", "de"], 5, "cpu")
    assert list(a) == ["abc", "de"]
    assert a["abc"].startswith("abc") and len(a["abc"]) == 3 + 5
    assert a == gerar_amostras(model, tok, ["abc", "de"], 5, "cpu")


def test_tamanho_do_modelo_sai_do_historico_ou_dos_pesos(tmp_path):
    """Modelos com outro tamanho (--emb-dim/--camadas/--cabecas) carregam com o tamanho certo."""
    import json

    from atividade1.cli.inferir import config_do_modelo
    from atividade1.config import GPT_CONFIG
    from atividade1.models import detectar_config

    cfg = {**CFG, "emb_dim": 24, "n_layers": 3, "n_heads": 3}
    torch.manual_seed(0)
    model = BasicModel(cfg, feed_forward="moe-ativos", moe={"num_experts": 4, "top_k": 2})
    pesos = model.state_dict()
    lido = detectar_config(pesos, GPT_CONFIG)
    assert (lido["vocab_size"], lido["emb_dim"], lido["n_layers"]) == (50, 24, 3)
    assert lido["n_heads"] == GPT_CONFIG["n_heads"]  # cabeças não aparecem nas formas

    caminho = tmp_path / "modelo.pt"
    torch.save(pesos, caminho)
    (tmp_path / "historico.json").write_text(json.dumps({"config": cfg}))
    assert config_do_modelo(str(caminho), pesos)["n_heads"] == 3
    carregado = carregar_modelo(str(caminho), "cpu")
    x = torch.randint(0, 50, (1, 8))
    assert torch.allclose(carregado(x), model.eval()(x))


def test_config_do_treino_valida_cabecas():
    import argparse

    from atividade1.cli.treinar import config_do_treino

    def args(**kw):
        return argparse.Namespace(**{"emb_dim": 512, "camadas": 4, "cabecas": 4,
                                     "posicao": "rope", **kw})
    cfg = config_do_treino(args())
    assert (cfg["emb_dim"], cfg["n_layers"], cfg["n_heads"], cfg["context_length"]) == (512, 4, 4, 256)
    with pytest.raises(SystemExit):
        config_do_treino(args(emb_dim=100, cabecas=3))   # não divide
    with pytest.raises(SystemExit):
        config_do_treino(args(emb_dim=12, cabecas=4))    # cabeça de 3 números: RoPE precisa de pares
