"""Treino dos modelos: o loop do cap. 5 do livro com as melhorias do Apêndice D (warmup, cosine
decay e gradient clipping), checkpoint, retomada e otimizações opcionais (precisão mista com
GradScaler e `torch.compile`). Com um modelo MoE, soma a loss de balanceamento à cross-entropy e
registra a utilização dos especialistas.

As funções de loss e de amostra foram adaptadas de `llms_from_scratch.ch05`:
Copyright (c) Sebastian Raschka, Apache License 2.0 (https://github.com/rasbt/LLMs-from-scratch).
"""

import json
import resource
import sys
import time
from contextlib import nullcontext

import torch

from .checkpoint import carregar_checkpoint, salvar_checkpoint
from .metrics import bits_por_byte, bpb_da_loss, calcular_bytes_por_token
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


# ------------------------------------------------------------------------
# Treinador
# ------------------------------------------------------------------------

class ModelTrainer:
    """Treina um modelo com o loop do `train_model_simple` do livro.

    Além do loop original, guarda o progresso (passo, época, lote dentro da época,
    histórico de losses) para salvar checkpoints e retomar um treino interrompido, e mede
    a vazão (tokens/s) e o pico de memória.

    Uso típico::

        trainer = ModelTrainer(model, optimizer, train_loader, val_loader, device, tokenizer,
                               lotes_da_epoca=..., checkpoint_path="artifacts/checkpoint.pt",
                               checkpoint_every=200, historico_path="artifacts/historico.json")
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
        historico_path: onde gravar o histórico em JSON. É regravado junto com cada checkpoint
            e no fim do treino, então um treino interrompido também deixa o histórico.
        historico_extra: informações fixas que vão no topo do histórico (ex.: config e argumentos).
        metadados: valores que precisam ser iguais para retomar (ex.: config e batch size).
            São gravados no checkpoint e conferidos em `load_checkpoint`.
        precisao: "fp32" (padrão, sem precisão mista), "fp16" (autocast em float16 + GradScaler,
            para GPUs sem bf16 como a T4) ou "bf16" (autocast em bfloat16, sem GradScaler).
        compilar: usa `torch.compile(model)` no forward de treino e avaliação. `self.model`
            continua sendo o módulo original (checkpoints e geração não mudam).
        coef_balanceamento: peso α da loss de balanceamento do MoE (Switch Transformer). Só vale
            para modelos com `usa_moe`; a loss de treino e validação registrada continua sendo
            só a cross-entropy, comparável com a do modelo denso.
        agenda_lr: função `passo -> lr` (ex.: `AgendaLR`, warmup + cosine decay do Apêndice D)
            aplicada antes de cada passo. Sem ela, o lr do otimizador fica constante.
        max_norma_grad: gradient clipping (Apêndice D): limita a norma dos gradientes a este
            valor, a partir do fim do warmup da `agenda_lr` (ou desde o início, sem agenda).
            None desliga.
    """

    PRECISOES = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}

    def __init__(self, model, optimizer, train_loader, val_loader, device, tokenizer, *,
                 eval_freq=5, eval_iter=5, start_context="Este trabalho tem como objetivo",
                 lotes_da_epoca=None, checkpoint_path=None, checkpoint_every=None,
                 historico_path=None, historico_extra=None, metadados=None,
                 precisao="fp32", compilar=False, coef_balanceamento=0.01,
                 agenda_lr=None, max_norma_grad=None):
        if precisao not in self.PRECISOES:
            raise ValueError(f"precisao deve ser uma de {list(self.PRECISOES)}, não {precisao!r}")
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = torch.device(device)
        self.tokenizer = tokenizer
        self.eval_freq = eval_freq
        self.eval_iter = eval_iter
        self.start_context = start_context
        self.lotes_da_epoca = lotes_da_epoca
        self.checkpoint_path = checkpoint_path
        self.checkpoint_every = checkpoint_every
        self.historico_path = historico_path
        self.historico_extra = historico_extra or {}
        self.metadados = metadados or {}

        # Otimizações: precisão mista e compilação
        self.precisao = precisao
        self.compilar = compilar
        # Mesmos pesos; o compilado só troca como o forward é executado
        self._modelo_forward = torch.compile(model) if compilar else model
        # Com fp16, os gradientes pequenos viram zero (underflow). O GradScaler multiplica a loss
        # antes do backward e divide os gradientes antes do step. Desligado, ele não faz nada.
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=(precisao == "fp16"))

        # Apêndice D: cronograma do learning rate e gradient clipping
        self.agenda_lr = agenda_lr
        self.max_norma_grad = max_norma_grad
        self.inicio_clipping = getattr(agenda_lr, "warmup", 0)
        self.lr_atual = optimizer.param_groups[0]["lr"]

        # MoE: loss de balanceamento e utilização dos especialistas
        self.usa_moe = getattr(model, "usa_moe", False)
        self.coef_balanceamento = coef_balanceamento
        self.moe_historico = []        # um registro por avaliação (ver `_registrar_moe`)
        self._zerar_acumuladores_moe()

        # BPB: bytes em UTF-8 de cada token (sem `n_vocab`/`eot_id` no tokenizador, fica desligado)
        self.bytes_por_token = (calcular_bytes_por_token(tokenizer)
                                if hasattr(tokenizer, "n_vocab") else None)
        self._tokens_bytes_avaliacao = None  # (tokens, bytes) dos lotes de validação avaliados
        self.val_bpb_final = None            # BPB na validação inteira, no fim do treino

        # Progresso do treino (é o que vai para o checkpoint)
        self.global_step = -1          # último passo concluído (-1 = nenhum)
        self.epoca = 0                 # época atual (começa em 0)
        self.lote_na_epoca = 0         # lotes já usados na época atual
        self.tokens_seen = 0
        self.train_losses, self.val_losses, self.track_tokens_seen = [], [], []
        self.val_bpbs = []             # BPB de cada avaliação (mesmos lotes da val loss)
        self.lrs = []                  # learning rate do último passo antes de cada avaliação
        self.tokens_por_s = []         # vazão de cada intervalo entre avaliações
        self.checkpoints = []          # registro de cada checkpoint salvo
        self.tempo_treino = 0.0        # segundos só de passos de treino (sem avaliação etc.)
        self.tempo_medido = 0.0        # idem, sem o 1º passo de cada época (aquecimento)
        self.tokens_medidos = 0        # tokens treinados dentro de `tempo_medido`
        self.memoria_pico = 0          # bytes (ver `_medir_memoria`)
        self._duracao_anterior = 0.0   # segundos de relógio antes da retomada
        self._inicio = None

        # Cronômetro da vazão: só conta enquanto o treino está rodando
        self._marca = None             # (tempo, tokens_seen) no início do trecho atual
        self._intervalo_tempo = 0.0    # acumulado desde a última avaliação (sem aquecimento)
        self._intervalo_tokens = 0

    # ----- loop de treino --------------------------------------------------

    def train(self, num_epochs, max_steps=None):
        """Treina até completar `num_epochs` épocas, ou até `max_steps` passos no total."""
        self._inicio = time.time()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            
        for epoca in range(self.epoca, num_epochs):
            self.epoca = epoca
            parou = self._train_epoch(max_steps)
            if not parou:
                self.epoca, self.lote_na_epoca = epoca + 1, 0  # a retomada começa na próxima
            self.save_checkpoint()
            self.generate_sample()
            if parou:
                break
        self.save_history()
        return self.history

    def _train_epoch(self, max_steps):
        """Uma época. Retorna True se parou antes do fim por causa de `max_steps`."""
        self.model.train()
        self._retomar_cronometro()
        aquecendo = True
        for input_batch, target_batch in self._lotes():
            self.train_step(input_batch, target_batch)

            if aquecendo:
                # O 1º passo da época inclui iniciar os workers do DataLoader e aquecer a GPU:
                # conta no tempo total, mas fica fora da vazão.
                self._pausar_cronometro(aquecimento=True)
                self._retomar_cronometro()
                aquecendo = False

            if self.global_step % self.eval_freq == 0:
                self._pausar_cronometro()
                self.evaluate(tokens_por_s=self._vazao_do_intervalo())
                self._retomar_cronometro()

            if self.checkpoint_every and (self.global_step + 1) % self.checkpoint_every == 0:
                self._pausar_cronometro()
                self.save_checkpoint()
                print(f"Checkpoint salvo (Step {self.global_step:06d}, "
                      f"{self.global_step + 1} passos feitos)", flush=True)
                self._retomar_cronometro()

            if max_steps is not None and self.global_step + 1 >= max_steps:
                self._pausar_cronometro()
                return True
        self._pausar_cronometro()
        return False

    def _lotes(self):
        if self.lotes_da_epoca is not None:
            return self.lotes_da_epoca(self.epoca, self.lote_na_epoca)
        if self.lote_na_epoca:
            raise ValueError("Para retomar no meio de uma época é preciso passar `lotes_da_epoca`.")
        return self.train_loader

    def train_step(self, input_batch, target_batch):
        """Um passo de otimização: forward, backward e atualização dos pesos."""
        passo = self.global_step + 1
        if self.agenda_lr is not None:
            # Apêndice D: warmup linear e depois cosine decay
            self.lr_atual = self.agenda_lr(passo)
            for grupo in self.optimizer.param_groups:
                grupo["lr"] = self.lr_atual
        self.optimizer.zero_grad()
        
        with self._autocast():
            if self.usa_moe:
                loss = self._loss_moe(input_batch, target_batch)
            else:
                loss = calc_loss_batch(input_batch, target_batch, self._modelo_forward, self.device)
        
        self._medir_memoria()   # depois do forward: ativações guardadas para o backward
        self.scaler.scale(loss).backward()   # sem fp16, scale(loss) é a própria loss
        self._medir_memoria()   # depois do backward: gradientes alocados
        if self.max_norma_grad is not None and passo >= self.inicio_clipping:
            # Com fp16 os gradientes estão multiplicados pela escala do GradScaler: desfaz antes
            # de medir a norma. O scaler.step sabe que já foi desfeito (sem fp16, não faz nada).
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_norma_grad)
        self.scaler.step(self.optimizer)     # sem fp16, é só optimizer.step()
        self.scaler.update()
        self.tokens_seen += input_batch.numel()
        self.global_step += 1
        self.lote_na_epoca += 1
        return loss

    # ----- MoE ---------------------------------------------------------------

    def _loss_moe(self, input_batch, target_batch):
        """Cross-entropy + α · (soma das losses de balanceamento dos blocos)."""
        input_batch, target_batch = input_batch.to(self.device), target_batch.to(self.device)
        logits, info = self._modelo_forward(input_batch, com_info=True)
        ce = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
        # Acumula no dispositivo (sem .item(), que forçaria uma sincronização a cada passo)
        self._moe_aux += info["aux"].detach().float()
        self._moe_contagem += info["contagem"].float()
        self._moe_descartados += info["descartados"].float()
        self._moe_passos += 1
        return ce + self.coef_balanceamento * info["aux"]

    def _zerar_acumuladores_moe(self):
        self._moe_aux = torch.zeros((), device=self.device)
        self._moe_contagem = 0
        self._moe_descartados = torch.zeros((), device=self.device)
        self._moe_passos = 0

    def _registrar_moe(self):
        """Resume a utilização dos especialistas desde a avaliação anterior.

        `uso[camada][i]` é a fração das escolhas (top_k por token) que foram para o especialista i.
        Com carga uniforme, todos valem 1/E; colapso é quando poucos ficam com quase tudo.
        """
        if not self.usa_moe or not self._moe_passos:
            return None
        contagem = self._moe_contagem
        escolhas = contagem.sum(dim=1, keepdim=True)
        uso = (contagem / escolhas).cpu()
        registro = {
            "passo": self.global_step,
            "tokens_seen": self.tokens_seen,
            "aux": (self._moe_aux / self._moe_passos).item() / len(uso),  # média por bloco
            "uso": uso.tolist(),
            "descartados": (self._moe_descartados / escolhas.sum()).item(),
        }
        self.moe_historico.append(registro)
        self._zerar_acumuladores_moe()
        return registro

    # ----- avaliação e amostra ---------------------------------------------

    def evaluate(self, tokens_por_s=None):
        """Estima as losses de treino e validação em `eval_iter` lotes e guarda no histórico."""
        self.model.eval()
        with torch.no_grad(), self._autocast():
            train_loss = calc_loss_loader(self.train_loader, self._modelo_forward, self.device,
                                          num_batches=self.eval_iter)
            val_loss = calc_loss_loader(self.val_loader, self._modelo_forward, self.device,
                                        num_batches=self.eval_iter)
        self.model.train()

        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        val_bpb = self._bpb_da_val_loss(val_loss)
        self.val_bpbs.append(val_bpb)
        self.lrs.append(self.lr_atual)
        self.track_tokens_seen.append(self.tokens_seen)
        self.tokens_por_s.append(tokens_por_s)
        vazao = f", {tokens_por_s:,.0f} tok/s" if tokens_por_s else ""
        moe = self._registrar_moe()
        if moe:
            maximo = max(max(camada) for camada in moe["uso"])
            vazao += (f" | MoE: aux {moe['aux']:.3f}, maior carga {maximo:.0%}, "
                      f"descartados {moe['descartados']:.1%}")
        print(f"Ep {self.epoca + 1} (Step {self.global_step:06d}): "
              f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}"
              f"{f', Val BPB {val_bpb:.4f}' if val_bpb is not None else ''}, "
              f"lr {self.lr_atual:.2e}{vazao}", flush=True)
        return train_loss, val_loss

    def _bpb_da_val_loss(self, val_loss):
        """BPB dos mesmos `eval_iter` lotes de validação usados na val loss.

        O val_loader não embaralha, então os lotes são sempre os mesmos: tokens e bytes são
        contados uma vez só e o BPB sai da val loss sem outro forward.
        """
        if self.bytes_por_token is None or len(self.val_loader) == 0:
            return None
        if self._tokens_bytes_avaliacao is None:
            tokens, n_bytes = 0, 0
            for i, (_, target_batch) in enumerate(self.val_loader):
                if i >= self.eval_iter:
                    break
                tokens += target_batch.numel()
                n_bytes += self.bytes_por_token[target_batch].sum().item()
            self._tokens_bytes_avaliacao = (tokens, n_bytes)
        return bpb_da_loss(val_loss, *self._tokens_bytes_avaliacao)

    def avaliar_bpb_final(self):
        """BPB na validação inteira (todos os lotes, fp32), guardado no histórico."""
        if self.bytes_por_token is None:
            return None
        self.val_bpb_final = bits_por_byte(self.model, self.val_loader, self.bytes_por_token,
                                           self.device)
        self.save_history()
        return self.val_bpb_final

    def _autocast(self):
        """Contexto de precisão mista (forward em fp16/bf16); com fp32 não faz nada."""
        dtype = self.PRECISOES[self.precisao]
        if dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def generate_sample(self, max_new_tokens=50):
        """Gera uma continuação de `start_context` (greedy) e imprime. Só para conferência."""
        self.model.eval()
        context_size = self.model.context_length
        encoded = text_to_token_ids(self.start_context, self.tokenizer).to(self.device)
        with torch.no_grad():
            token_ids = generate_text_simple(model=self.model, idx=encoded,
                                             max_new_tokens=max_new_tokens,
                                             context_size=context_size)
        texto = token_ids_to_text(token_ids, self.tokenizer).replace("\n", " ")
        print(texto)
        self.model.train()
        return texto

    # ----- vazão e memória -------------------------------------------------

    def _sincronizar(self):
        """Espera a GPU terminar o que foi enfileirado, para o relógio medir o trabalho real."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def _retomar_cronometro(self):
        self._sincronizar()
        self._marca = (time.perf_counter(), self.tokens_seen)

    def _pausar_cronometro(self, aquecimento=False):
        if self._marca is None:
            return
        self._sincronizar()
        inicio, tokens_inicio = self._marca
        decorrido = time.perf_counter() - inicio
        tokens = self.tokens_seen - tokens_inicio
        
        self.tempo_treino += decorrido
        
        if not aquecimento:
            self.tempo_medido += decorrido
            self.tokens_medidos += tokens
            self._intervalo_tempo += decorrido
            self._intervalo_tokens += tokens
        self._marca = None

    def _vazao_do_intervalo(self):
        """Tokens/s desde a avaliação anterior, contando só o tempo dos passos de treino."""
        vazao = (self._intervalo_tokens / self._intervalo_tempo) if self._intervalo_tempo else None
        self._intervalo_tempo, self._intervalo_tokens = 0.0, 0
        return vazao

    @property
    def tokens_por_s_medio(self):
        """Vazão média dos passos de treino, sem o passo de aquecimento de cada época."""
        return self.tokens_medidos / self.tempo_medido if self.tempo_medido else None

    def _medir_memoria(self):
        # No MPS não há contador de pico: amostra a memória alocada nos pontos mais cheios do passo
        if self.device.type == "mps":
            self.memoria_pico = max(self.memoria_pico, torch.mps.current_allocated_memory())

    def _pico_de_memoria(self):
        """Pico de memória em bytes e de onde ele vem."""
        if self.device.type == "cuda":
            pico = max(self.memoria_pico, torch.cuda.max_memory_allocated(self.device))
            return pico, "torch.cuda.max_memory_allocated"
        if self.device.type == "mps":
            return self.memoria_pico, "torch.mps.current_allocated_memory (amostrado após forward e backward)"
        # CPU: pico de memória residente do processo inteiro (macOS em bytes, Linux em KB)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss = rss if sys.platform == "darwin" else rss * 1024
        return max(self.memoria_pico, rss), "ru_maxrss do processo (CPU)"

    # ----- estado, checkpoint e saída --------------------------------------

    @property
    def history(self):
        pico, fonte = self._pico_de_memoria()
        moe = {"moe": self.moe_historico} if self.usa_moe else {}
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_bpbs": self.val_bpbs,
            "val_bpb_final": self.val_bpb_final,
            "lrs": self.lrs,
            "agenda_lr": (self.agenda_lr.como_dict()
                          if hasattr(self.agenda_lr, "como_dict") else None),
            "max_norma_grad": self.max_norma_grad,
            "tokens_seen": self.track_tokens_seen,
            "tokens_por_s": self.tokens_por_s,
            "tokens_por_s_medio": self.tokens_por_s_medio,
            "memoria_pico_gb": pico / 1024**3,
            "memoria_pico_fonte": fonte,
            "tempo_treino_s": self.tempo_treino,
            "duracao_s": self.duracao,
            "passos": self.global_step + 1,
            "checkpoints": self.checkpoints,
            **moe,
        }

    @property
    def duracao(self):
        """Segundos de relógio (com avaliações), somando as execuções anteriores à retomada."""
        atual = time.time() - self._inicio if self._inicio is not None else 0.0
        return self._duracao_anterior + atual

    def save_history(self, caminho=None):
        caminho = caminho or self.historico_path
        if caminho is None:
            return
        with open(caminho, "w") as f:
            json.dump({**self.historico_extra, **self.history}, f, indent=2)

    def save_checkpoint(self, caminho=None):
        caminho = caminho or self.checkpoint_path
        if caminho is None:
            return
        self.memoria_pico = self._pico_de_memoria()[0]
        self.checkpoints.append({
            "passo": self.global_step, "epoca": self.epoca, "lote_na_epoca": self.lote_na_epoca,
            "tokens_seen": self.tokens_seen, "duracao_s": self.duracao, "caminho": str(caminho),
        })
        extra = {
            "tokens_seen": self.tokens_seen,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "val_bpbs": self.val_bpbs,
            "lrs": self.lrs,
            "track_tokens_seen": self.track_tokens_seen,
            "tokens_por_s": self.tokens_por_s,
            "tempo_treino_s": self.tempo_treino,
            "tempo_medido_s": self.tempo_medido,
            "tokens_medidos": self.tokens_medidos,
            "memoria_pico": self.memoria_pico,
            "checkpoints": self.checkpoints,
            "duracao_s": self.duracao,
            "rng": self._estado_rng(),
            "scaler": self.scaler.state_dict(),
            "moe_historico": self.moe_historico,
            "metadados": self.metadados,
        }
        salvar_checkpoint(caminho, self.model, self.optimizer, self.global_step,
                          self.epoca, self.lote_na_epoca, extra)
        self.save_history()

    def load_checkpoint(self, caminho=None):
        """Carrega pesos, otimizador e progresso para continuar o treino de onde parou."""
        caminho = caminho or self.checkpoint_path
        passo, epoca, lote, extra = carregar_checkpoint(caminho, self.model, self.optimizer,
                                                        conferir=self._conferir_metadados)

        self.global_step, self.epoca, self.lote_na_epoca = passo, epoca, lote
        self.tokens_seen = extra["tokens_seen"]
        self.train_losses = list(extra["train_losses"])
        self.val_losses = list(extra["val_losses"])
        self.track_tokens_seen = list(extra["track_tokens_seen"])
        self.val_bpbs = list(extra.get("val_bpbs", [None] * len(self.val_losses)))
        self.lrs = list(extra.get("lrs", [None] * len(self.val_losses)))
        self.tokens_por_s = list(extra.get("tokens_por_s", [None] * len(self.val_losses)))
        self.checkpoints = list(extra.get("checkpoints", []))
        self.tempo_treino = extra.get("tempo_treino_s", 0.0)
        self.tempo_medido = extra.get("tempo_medido_s", 0.0)
        self.tokens_medidos = extra.get("tokens_medidos", 0)
        self.memoria_pico = extra.get("memoria_pico", 0)
        self._duracao_anterior = extra.get("duracao_s", 0.0)
        if "rng" in extra:
            self._restaurar_rng(extra["rng"])
        if extra.get("scaler"):
            self.scaler.load_state_dict(extra["scaler"])
        self.moe_historico = list(extra.get("moe_historico", []))
        print(f"Retomando de {caminho}: passo {passo} (época {epoca + 1}, "
              f"lote {lote} da época)", flush=True)

    def _conferir_metadados(self, extra):
        salvos = extra.get("metadados", {})
        diferentes = [k for k in self.metadados if k in salvos and salvos[k] != self.metadados[k]]
        if diferentes:
            raise ValueError(f"O checkpoint foi salvo com outros valores de {diferentes}: "
                             f"{ {k: salvos[k] for k in diferentes} }. Retome com os mesmos.")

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
