"""Treino dos modelos: o loop do cap. 5 do livro (sem otimizações), com checkpoint e retomada.

As funções de loss e de amostra foram adaptadas de `llms_from_scratch.ch05`:
Copyright (c) Sebastian Raschka, Apache License 2.0 (https://github.com/rasbt/LLMs-from-scratch).
"""

import time

import torch

from .checkpoint import carregar_checkpoint, salvar_checkpoint
from .models import generate_text_simple


# ---------------------------------------------------------------------------
# Funções do livro (cap. 5)
# ---------------------------------------------------------------------------

def text_to_token_ids(text, tokenizer):
    encoded = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
    return torch.tensor(encoded).unsqueeze(0)  # add batch dimension


def token_ids_to_text(token_ids, tokenizer):
    return tokenizer.decode(token_ids.squeeze(0).tolist())


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    total_loss = 0.
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


# ---------------------------------------------------------------------------
# Treinador
# ---------------------------------------------------------------------------

class ModelTrainer:
    """Treina um modelo com o loop do `train_model_simple` do livro.

    Além do loop original, guarda o progresso (passo, época, lote dentro da época,
    histórico de losses) para salvar checkpoints e retomar um treino interrompido.

    Uso típico::

        trainer = ModelTrainer(model, optimizer, train_loader, val_loader, device, tokenizer,
                               lotes_da_epoca=..., checkpoint_path="artifacts/checkpoint.pt",
                               checkpoint_every=200)
        trainer.load_checkpoint()      # opcional: continua de onde parou
        trainer.train(num_epochs=1)
        trainer.save_model("artifacts/modelo.pt")

    Args:
        lotes_da_epoca: função `(epoca, pular) -> lotes` que recria os lotes de treino da época
            pulando os já vistos. Sem ela, todas as épocas usam `train_loader` e não é possível
            retomar no meio de uma época.
        checkpoint_path, checkpoint_every: onde e a cada quantos passos salvar o checkpoint.
            Também salva ao fim de cada época e ao parar por `max_steps`. Sem `checkpoint_path`,
            nada é salvo.
        metadados: valores que precisam ser iguais para retomar (ex.: config e batch size).
            São gravados no checkpoint e conferidos em `load_checkpoint`.
    """

    def __init__(self, model, optimizer, train_loader, val_loader, device, tokenizer, *,
                 eval_freq=5, eval_iter=5, start_context="Este trabalho tem como objetivo",
                 lotes_da_epoca=None, checkpoint_path=None, checkpoint_every=None, metadados=None):
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.tokenizer = tokenizer
        self.eval_freq = eval_freq
        self.eval_iter = eval_iter
        self.start_context = start_context
        self.lotes_da_epoca = lotes_da_epoca
        self.checkpoint_path = checkpoint_path
        self.checkpoint_every = checkpoint_every
        self.metadados = metadados or {}

        # Progresso do treino (é o que vai para o checkpoint)
        self.global_step = -1          # último passo concluído (-1 = nenhum)
        self.epoca = 0                 # época atual (começa em 0)
        self.lote_na_epoca = 0         # lotes já usados na época atual
        self.tokens_seen = 0
        self.train_losses, self.val_losses, self.track_tokens_seen = [], [], []
        self._duracao_anterior = 0.0   # segundos de treino antes da retomada
        self._inicio = None

    # ----- loop de treino --------------------------------------------------

    def train(self, num_epochs, max_steps=None):
        """Treina até completar `num_epochs` épocas, ou até `max_steps` passos no total."""
        self._inicio = time.time()
        for epoca in range(self.epoca, num_epochs):
            self.epoca = epoca
            parou = self._train_epoch(max_steps)
            if not parou:
                self.epoca, self.lote_na_epoca = epoca + 1, 0  # a retomada começa na próxima
            self.save_checkpoint()
            self.generate_sample()
            if parou:
                break
        return self.history

    def _train_epoch(self, max_steps):
        """Uma época. Retorna True se parou antes do fim por causa de `max_steps`."""
        self.model.train()
        for input_batch, target_batch in self._lotes():
            self.train_step(input_batch, target_batch)

            if self.global_step % self.eval_freq == 0:
                self.evaluate()

            if self.checkpoint_every and (self.global_step + 1) % self.checkpoint_every == 0:
                self.save_checkpoint()
                print(f"Checkpoint salvo (Step {self.global_step:06d}, "
                      f"{self.global_step + 1} passos feitos)", flush=True)

            if max_steps is not None and self.global_step + 1 >= max_steps:
                return True
        return False

    def _lotes(self):
        if self.lotes_da_epoca is not None:
            return self.lotes_da_epoca(self.epoca, self.lote_na_epoca)
        if self.lote_na_epoca:
            raise ValueError("Para retomar no meio de uma época é preciso passar `lotes_da_epoca`.")
        return self.train_loader

    def train_step(self, input_batch, target_batch):
        """Um passo de otimização: forward, backward e atualização dos pesos."""
        self.optimizer.zero_grad()
        loss = calc_loss_batch(input_batch, target_batch, self.model, self.device)
        loss.backward()
        self.optimizer.step()
        self.tokens_seen += input_batch.numel()
        self.global_step += 1
        self.lote_na_epoca += 1

    # ----- avaliação e amostra ---------------------------------------------

    def evaluate(self):
        """Estima as losses de treino e validação em `eval_iter` lotes e guarda no histórico."""
        self.model.eval()
        with torch.no_grad():
            train_loss = calc_loss_loader(self.train_loader, self.model, self.device,
                                          num_batches=self.eval_iter)
            val_loss = calc_loss_loader(self.val_loader, self.model, self.device,
                                        num_batches=self.eval_iter)
        self.model.train()

        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.track_tokens_seen.append(self.tokens_seen)
        print(f"Ep {self.epoca + 1} (Step {self.global_step:06d}): "
              f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}", flush=True)
        return train_loss, val_loss

    def generate_sample(self, max_new_tokens=50):
        """Gera uma continuação de `start_context` (greedy) e imprime. Só para conferência."""
        self.model.eval()
        context_size = self.model.pos_emb.weight.shape[0]
        encoded = text_to_token_ids(self.start_context, self.tokenizer).to(self.device)
        with torch.no_grad():
            token_ids = generate_text_simple(model=self.model, idx=encoded,
                                             max_new_tokens=max_new_tokens,
                                             context_size=context_size)
        texto = token_ids_to_text(token_ids, self.tokenizer).replace("\n", " ")
        print(texto)
        self.model.train()
        return texto

    # ----- estado, checkpoint e saída --------------------------------------

    @property
    def history(self):
        return {"train_losses": self.train_losses, "val_losses": self.val_losses,
                "tokens_seen": self.track_tokens_seen}

    @property
    def duracao(self):
        """Segundos de treino, somando as execuções anteriores à retomada."""
        atual = time.time() - self._inicio if self._inicio is not None else 0.0
        return self._duracao_anterior + atual

    def save_checkpoint(self, caminho=None):
        caminho = caminho or self.checkpoint_path
        if caminho is None:
            return
        extra = {
            "tokens_seen": self.tokens_seen,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "track_tokens_seen": self.track_tokens_seen,
            "duracao_s": self.duracao,
            "rng": self._estado_rng(),
            "metadados": self.metadados,
        }
        salvar_checkpoint(caminho, self.model, self.optimizer, self.global_step,
                          self.epoca, self.lote_na_epoca, extra)

    def load_checkpoint(self, caminho=None):
        """Carrega pesos, otimizador e progresso para continuar o treino de onde parou."""
        caminho = caminho or self.checkpoint_path
        passo, epoca, lote, extra = carregar_checkpoint(caminho, self.model, self.optimizer)

        salvos = extra.get("metadados", {})
        diferentes = [k for k in self.metadados if k in salvos and salvos[k] != self.metadados[k]]
        if diferentes:
            raise ValueError(f"O checkpoint foi salvo com outros valores de {diferentes}: "
                             f"{ {k: salvos[k] for k in diferentes} }. Retome com os mesmos.")

        self.global_step, self.epoca, self.lote_na_epoca = passo, epoca, lote
        self.tokens_seen = extra["tokens_seen"]
        self.train_losses = list(extra["train_losses"])
        self.val_losses = list(extra["val_losses"])
        self.track_tokens_seen = list(extra["track_tokens_seen"])
        self._duracao_anterior = extra.get("duracao_s", 0.0)
        if "rng" in extra:
            self._restaurar_rng(extra["rng"])
        print(f"Retomando de {caminho}: passo {passo} (época {epoca + 1}, "
              f"lote {lote} da época)", flush=True)

    def save_model(self, caminho):
        """Salva só os pesos (o necessário para inferência e avaliação)."""
        torch.save(self.model.state_dict(), caminho)

    def _estado_rng(self):
        """Estado dos geradores aleatórios: dropout e embaralhamento do train_loader."""
        estado = {"torch": torch.get_rng_state()}
        if torch.cuda.is_available():
            estado["cuda"] = torch.cuda.get_rng_state_all()
        if torch.backends.mps.is_available():
            estado["mps"] = torch.mps.get_rng_state()
        # evaluate() sorteia lotes do train_loader para estimar a loss de treino
        if getattr(self.train_loader, "generator", None) is not None:
            estado["train_loader"] = self.train_loader.generator.get_state()
        return estado

    def _restaurar_rng(self, estado):
        torch.set_rng_state(estado["torch"])
        if "cuda" in estado and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(estado["cuda"])
        if "mps" in estado and torch.backends.mps.is_available():
            torch.mps.set_rng_state(estado["mps"])
        if "train_loader" in estado and getattr(self.train_loader, "generator", None) is not None:
            self.train_loader.generator.set_state(estado["train_loader"])
