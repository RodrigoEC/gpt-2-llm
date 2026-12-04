"""Retomar de um checkpoint deve dar exatamente o mesmo resultado que treinar sem parar."""

import json

import numpy as np
import pytest
import torch

from atividade1.data import criar_dataloader, lotes_da_epoca
from atividade1.models import BasicModel
from atividade1.training import ModelTrainer

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.1, "qkv_bias": False}
BATCH = 4


class TokenizadorFalso:
    def encode(self, texto, allowed_special=None):
        return [1, 2, 3]

    def decode(self, ids):
        return " ".join(map(str, ids))


def criar_trainer(checkpoint_path, batch_size=BATCH):
    ids = np.random.default_rng(0).integers(0, CFG["vocab_size"], 200).astype(np.uint16)
    loader = criar_dataloader(ids, batch_size, 8, 8, num_workers=0)  # 6 lotes por época
    torch.manual_seed(123)
    model = BasicModel(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    return ModelTrainer(
        model, opt, loader, loader, "cpu", TokenizadorFalso(),
        eval_freq=3, eval_iter=1, start_context="x",
        lotes_da_epoca=lambda e, p: lotes_da_epoca(ids, e, batch_size, 8, pular=p, num_workers=0),
        checkpoint_path=checkpoint_path, checkpoint_every=4,
        metadados={"config": CFG, "batch_size": batch_size})


def test_retomar_da_o_mesmo_resultado(tmp_path):
    # Treino contínuo: 14 passos, atravessando o fim da 1ª e da 2ª época
    continuo = criar_trainer(tmp_path / "a.pt")
    hist_continuo = continuo.train(num_epochs=3, max_steps=14)

    # Treino interrompido no passo 9 (meio da 2ª época) e retomado até o 14
    criar_trainer(tmp_path / "b.pt").train(num_epochs=3, max_steps=9)

    retomado = criar_trainer(tmp_path / "b.pt")
    torch.manual_seed(999)  # o estado aleatório deve vir do checkpoint, não daqui
    retomado.load_checkpoint()
    assert (retomado.global_step, retomado.epoca, retomado.lote_na_epoca) == (8, 1, 3)
    hist_retomado = retomado.train(num_epochs=3, max_steps=14)

    for pa, pb in zip(continuo.model.parameters(), retomado.model.parameters()):
        assert torch.equal(pa, pb)
    # tempos e vazão mudam de uma execução para outra; o resto tem que ser idêntico
    for chave in ["train_losses", "val_losses", "tokens_seen", "passos"]:
        assert hist_continuo[chave] == hist_retomado[chave]
    assert len(hist_retomado["tokens_por_s"]) == len(hist_continuo["tokens_por_s"])
    assert continuo.tokens_seen == retomado.tokens_seen


def test_historico_salvo_com_checkpoints_vazao_e_memoria(tmp_path):
    trainer = criar_trainer(tmp_path / "d.pt")
    trainer.historico_path = tmp_path / "historico.json"

    # interrompido no meio: o histórico já tem que existir, gravado junto com o checkpoint
    trainer.train(num_epochs=3, max_steps=9)
    hist = json.loads((tmp_path / "historico.json").read_text())
    assert hist["passos"] == 9
    assert [c["passo"] for c in hist["checkpoints"]] == [3, 5, 7, 8]  # a cada 4, fim da época 1, parada
    assert len(hist["tokens_por_s"]) == len(hist["val_losses"]) == 3   # avaliações nos passos 0, 3, 6
    assert hist["tokens_por_s_medio"] > 0
    assert hist["tempo_treino_s"] <= hist["duracao_s"]
    assert hist["memoria_pico_gb"] > 0


def test_retomar_com_outro_batch_size_falha(tmp_path):
    criar_trainer(tmp_path / "c.pt").train(num_epochs=1, max_steps=2)
    with pytest.raises(ValueError, match="batch_size"):
        criar_trainer(tmp_path / "c.pt", batch_size=2).load_checkpoint()
