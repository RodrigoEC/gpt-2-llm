"""Loop do Apêndice D: warmup linear + cosine decay do learning rate e gradient clipping."""

import argparse
import math

import numpy as np
import pytest
import torch

from atividade1.agenda import AgendaLR
from atividade1.cli.treinar import criar_agenda
from atividade1.data import criar_dataloader, lotes_da_epoca
from atividade1.models import BasicModel
from atividade1.training import ModelTrainer

CFG = {"vocab_size": 50, "context_length": 8, "emb_dim": 16, "n_heads": 2,
       "n_layers": 1, "drop_rate": 0.1, "qkv_bias": False}


def lr_do_livro(passo, total, warmup, pico, inicial=3e-5, minimo=1e-6):
    """O cálculo do `train_model` do Apêndice D, copiado do notebook do livro."""
    if passo < warmup:
        return inicial + passo * (pico - inicial) / warmup
    progresso = (passo - warmup) / (total - warmup)
    return minimo + (pico - minimo) * 0.5 * (1 + math.cos(math.pi * progresso))


def test_agenda_igual_ao_livro():
    agenda = AgendaLR(total_passos=1675, lr_pico=4e-4)
    assert agenda.warmup == 335
    for passo in range(1675):
        assert agenda(passo) == pytest.approx(lr_do_livro(passo, 1675, 335, 4e-4))


def test_forma_da_curva():
    agenda = AgendaLR(total_passos=100, lr_pico=1e-3, lr_inicial=1e-5, lr_minimo=1e-6)
    lrs = [agenda(p) for p in range(100)]
    assert lrs[0] == 1e-5                                  # começa no lr inicial
    assert lrs[20] == pytest.approx(1e-3)                  # pico no fim do warmup (20%)
    assert all(a < b for a, b in zip(lrs[:20], lrs[1:21]))      # sobe no warmup
    assert all(a > b for a, b in zip(lrs[20:-1], lrs[21:]))     # desce depois
    assert lrs[-1] < 1e-5 and agenda(100) == pytest.approx(1e-6)  # termina perto do mínimo
    assert agenda(500) == pytest.approx(1e-6)              # passou do fim: fica no mínimo


class TokenizadorFalso:
    def encode(self, texto, allowed_special=None):
        return [1, 2, 3]

    def decode(self, ids):
        return " ".join(map(str, ids))


def criar_trainer(checkpoint_path=None, max_norma_grad=1.0, precisao="fp32"):
    ids = np.random.default_rng(0).integers(0, CFG["vocab_size"], 200).astype(np.uint16)
    loader = criar_dataloader(ids, 4, 8, 8, num_workers=0)  # 6 lotes por época
    torch.manual_seed(123)
    model = BasicModel(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    agenda = AgendaLR(total_passos=12, lr_pico=1e-2)
    return ModelTrainer(
        model, opt, loader, loader, "cpu", TokenizadorFalso(),
        eval_freq=3, eval_iter=1, start_context="x",
        lotes_da_epoca=lambda e, p: lotes_da_epoca(ids, e, 4, 8, pular=p, num_workers=0),
        checkpoint_path=checkpoint_path, checkpoint_every=4, precisao=precisao,
        metadados={"config": CFG, "agenda_lr": agenda.como_dict()},
        agenda_lr=agenda, max_norma_grad=max_norma_grad)


def test_trainer_aplica_a_agenda():
    trainer = criar_trainer()
    usados = []
    passo_original = trainer.optimizer.step

    def registrar(*args, **kwargs):
        usados.append(trainer.optimizer.param_groups[0]["lr"])
        return passo_original(*args, **kwargs)

    trainer.optimizer.step = registrar
    hist = trainer.train(num_epochs=2)
    assert usados == pytest.approx([trainer.agenda_lr(p) for p in range(12)])
    assert hist["lrs"] == pytest.approx([usados[p] for p in (0, 3, 6, 9)])  # lr em cada avaliação
    assert hist["agenda_lr"]["total_passos"] == 12 and hist["max_norma_grad"] == 1.0


def normas_no_step(trainer):
    """Troca o optimizer.step para registrar (passo, norma dos gradientes) na hora do passo."""
    normas = []
    passo_original = trainer.optimizer.step

    def medir(*args, **kwargs):
        grads = [p.grad.float() for p in trainer.model.parameters() if p.grad is not None]
        norma = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).item()
        normas.append((trainer.global_step + 1, norma))
        return passo_original(*args, **kwargs)

    trainer.optimizer.step = medir
    return normas


def test_clipping_limita_a_norma_depois_do_warmup():
    trainer = criar_trainer(max_norma_grad=1e-3)  # limite baixo: todo passo é cortado
    normas = normas_no_step(trainer)
    trainer.train(num_epochs=2)
    warmup = trainer.agenda_lr.warmup
    assert warmup == 2 and len(normas) == 12
    assert all(n > 1e-3 for p, n in normas if p < warmup)                         # sem corte
    assert all(n == pytest.approx(1e-3, rel=1e-3) for p, n in normas if p >= warmup)  # cortada


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()),
                    reason="o GradScaler com fp16 precisa de GPU")
def test_clipping_com_fp16_desfaz_a_escala():
    # Sem o unscale_ antes do corte, o limite valeria para os gradientes multiplicados pela
    # escala do GradScaler (65536), e o gradiente real ficaria 65536 vezes menor que o limite
    device = "cuda" if torch.cuda.is_available() else "mps"
    trainer = criar_trainer(max_norma_grad=1e-3, precisao="fp16")
    trainer.model.to(device)
    trainer.device = torch.device(device)
    trainer.scaler = torch.amp.GradScaler(device, enabled=True)
    normas = normas_no_step(trainer)
    trainer.train(num_epochs=2)
    depois = [n for p, n in normas if p >= trainer.agenda_lr.warmup]
    assert depois and all(n == pytest.approx(1e-3, rel=1e-2) for n in depois)


def test_retomar_continua_na_mesma_curva(tmp_path):
    continuo = criar_trainer(tmp_path / "a.pt")
    hist_continuo = continuo.train(num_epochs=2)

    criar_trainer(tmp_path / "b.pt").train(num_epochs=2, max_steps=7)
    retomado = criar_trainer(tmp_path / "b.pt")
    retomado.load_checkpoint()
    hist_retomado = retomado.train(num_epochs=2)

    for pa, pb in zip(continuo.model.parameters(), retomado.model.parameters()):
        assert torch.equal(pa, pb)
    assert hist_continuo["lrs"] == hist_retomado["lrs"]
    assert hist_continuo["val_losses"] == hist_retomado["val_losses"]


def args_cli(**kwargs):
    padrao = dict(agenda="cosseno", epochs=1, max_steps=None, lr=4e-4, lr_inicial=3e-5,
                  lr_minimo=1e-6, fracao_warmup=0.2)
    return argparse.Namespace(**{**padrao, **kwargs})


def test_criar_agenda_da_linha_de_comando():
    assert criar_agenda(args_cli(), 1675).total_passos == 1675
    assert criar_agenda(args_cli(epochs=2), 1675).total_passos == 3350
    assert criar_agenda(args_cli(max_steps=200), 1675).total_passos == 200  # curva inteira em 200
    assert criar_agenda(args_cli(agenda="constante"), 1675) is None
    # Na retomada, vale a curva salva, não os argumentos atuais
    salva = AgendaLR(total_passos=1675, lr_pico=4e-4).como_dict()
    assert criar_agenda(args_cli(max_steps=10, agenda_salva=salva), 1675).total_passos == 1675
