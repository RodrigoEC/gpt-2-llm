"""O BPB registrado em cada avaliação deve bater com `bits_por_byte` nos mesmos lotes."""

import json

import numpy as np
import pytest
import torch

from atividade1.data import criar_dataloader
from atividade1.metrics import bits_por_byte, calcular_bytes_por_token
from atividade1.models import BasicModel
from atividade1.training import ModelTrainer

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.0, "qkv_bias": False}


class TokenizadorFalso:
    n_vocab = CFG["vocab_size"]
    eot_id = 0

    def encode(self, texto, allowed_special=None):
        return [1, 2, 3]

    def decode(self, ids):
        return "".join("ab" if i % 2 else "ç" for i in ids)  # 2 bytes por token


def test_bpb_por_avaliacao_e_final(tmp_path):
    ids = np.random.default_rng(0).integers(0, CFG["vocab_size"], 200).astype(np.uint16)
    loader = criar_dataloader(ids, 4, 8, 8, shuffle=False, drop_last=True, num_workers=0)
    torch.manual_seed(123)
    model = BasicModel(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    tok = TokenizadorFalso()
    trainer = ModelTrainer(model, opt, loader, loader, "cpu", tok, eval_freq=3, eval_iter=2,
                           start_context="x", historico_path=tmp_path / "h.json")
    trainer.train(num_epochs=1, max_steps=6)

    assert len(trainer.val_bpbs) == len(trainer.val_losses) == 2
    # A última avaliação foi no passo 3 e o modelo seguiu treinando: confere uma avaliação nova
    trainer.evaluate()
    esperado = bits_por_byte(model, loader, calcular_bytes_por_token(tok), "cpu", max_lotes=2)
    assert trainer.val_bpbs[-1] == pytest.approx(esperado, rel=1e-5)

    final = trainer.avaliar_bpb_final()
    assert final == pytest.approx(bits_por_byte(model, loader, calcular_bytes_por_token(tok), "cpu"))
    historico = json.loads((tmp_path / "h.json").read_text())
    assert historico["val_bpb_final"] == pytest.approx(final)
    assert len(historico["val_bpbs"]) == 3


def test_sem_vocabulario_no_tokenizador_bpb_fica_desligado():
    class SemVocab:
        def decode(self, ids):
            return ""
    model = BasicModel(CFG)
    loader = criar_dataloader(np.zeros(100, dtype=np.uint16), 4, 8, 8, num_workers=0)
    trainer = ModelTrainer(model, torch.optim.AdamW(model.parameters()), loader, loader, "cpu",
                           SemVocab(), eval_iter=1)
    trainer.evaluate()
    assert trainer.val_bpbs == [None]
    assert trainer.avaliar_bpb_final() is None
