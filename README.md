# Atividade 1: GPT-2 do zero em português

Treino do `GPTModel` do livro *Build a Large Language Model (From Scratch)* no corpus de introduções da UFCG. Este projeto é a versão em Python do notebook [`Copy_of_atividade1_inicio.ipynb`](Copy_of_atividade1_inicio.ipynb): tokenizador, pré-tokenização, dataloaders, modelo base, treino simples do cap. 5, checkpoint e bits por byte. **Ainda sem otimizações.**

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

O corpus (`corpus_ufcg_introducoes_alunos.zip`) deve estar descompactado em `corpus/` na raiz do projeto:

```
corpus/
├── train.txt  val.txt  train.parquet  val.parquet
└── tokenizer_16k/tokenizer.json
```

## Uso

```bash
# 1. pré-tokeniza o corpus uma vez (salva artifacts/train_ids.npy e val_ids.npy)
atividade1-pretokenizar

# 2. confere tokenizador, dataset, dataloaders, modelo, checkpoint e BPB
atividade1-conferir

# 3. treina o modelo base (1 época, loop do cap. 5 do livro)
atividade1-treinar

# 4. gera texto com o modelo treinado (greedy)
atividade1-inferir                                   # treino mais recente, contexto padrão
atividade1-inferir --modelo model-01 --contexto "A educação no Brasil" --max-new-tokens 30
atividade1-inferir --modelo artifacts/model-01/checkpoint.pt  # também aceita um .pt (até um checkpoint de treino em andamento)
```

A geração é *greedy* (sempre o token mais provável), igual à amostra impressa no fim do treino: o mesmo modelo e o mesmo contexto dão sempre o mesmo texto, e é comum ela entrar em repetições. Uma amostra só não serve para comparar modelos; para isso use a loss de validação e o BPB.

Sem instalar, o mesmo funciona com `python -m atividade1.cli.<comando>` e `PYTHONPATH=src`.

Opções comuns: `--data-dir` (padrão `corpus`), `--work-dir` (padrão `artifacts`), `--device` (`auto`, `cuda`, `mps` ou `cpu`). No treino: `--epochs`, `--batch-size`, `--lr`, `--eval-freq`, `--eval-iter`, `--checkpoint-every`, `--retomar` e `--max-steps` (para testes rápidos). Na inferência: `--modelo`, `--contexto` e `--max-new-tokens`. Veja `--help` de cada comando.

Por padrão o treino avalia a cada 167 passos (`--eval-freq 167`), ~10% da época de 1.675 passos: o passo 0 e mais 10 avaliações, a última no passo 1670. No Mac, `caffeinate -i` impede que o computador durma durante o treino:

```bash
caffeinate -i atividade1-treinar
```

### Uma pasta por treino

Cada `atividade1-treinar` novo cria a próxima pasta numerada em `artifacts/`: `model-01`, `model-02`, ... Assim um treino nunca sobrescreve outro. Os ids pré-tokenizados (`train_ids.npy`, `val_ids.npy`) ficam em `artifacts/`, compartilhados por todos os treinos.

```
artifacts/
├── train_ids.npy, val_ids.npy
├── model-01/   checkpoint.pt, historico.json, modelo.pt
└── model-02/   ...
```

O treino salva `modelo.pt` (só os pesos) na pasta dele no fim, e `historico.json` junto com cada checkpoint e no fim (assim um treino interrompido também deixa o histórico). O histórico tem:

| Campo | Conteúdo |
|---|---|
| `train_losses`, `val_losses`, `tokens_seen` | losses e tokens vistos em cada avaliação |
| `tokens_por_s` | vazão (tokens/s) de cada intervalo entre avaliações, só com o tempo dos passos de treino |
| `tokens_por_s_medio` | vazão média do treino todo, sem o 1º passo de cada época (aquecimento: workers do DataLoader e GPU) |
| `memoria_pico_gb`, `memoria_pico_fonte` | pico de memória e como foi medido: `torch.cuda.max_memory_allocated` na CUDA; no MPS, a memória alocada amostrada depois do forward e do backward de cada passo; na CPU, o pico de memória do processo |
| `tempo_treino_s`, `duracao_s` | segundos só de passos de treino, e de relógio (com avaliações e checkpoints), somando retomadas |
| `passos`, `checkpoints` | passos feitos e um registro de cada checkpoint salvo (passo, época, lote, tokens, tempo) |
| `config`, `args`, `dispositivo`, `pasta` | configuração do modelo, argumentos do treino e pasta onde ele foi salvo |

### Checkpoints e retomada

Durante o treino, `checkpoint.pt` é salvo na pasta do treino **a cada 200 passos** (`--checkpoint-every N`; `0` desliga), ao fim de cada época e ao parar por `--max-steps`. Ele guarda tudo o que é preciso para continuar: pesos, estado do AdamW, passo, época, lote dentro da época, histórico de losses, tempo de treino e o estado dos geradores aleatórios. Cada checkpoint substitui o anterior, e a gravação é atômica (arquivo temporário + renomear), então uma interrupção no meio não corrompe o último checkpoint.

Para continuar um treino interrompido:

```bash
atividade1-treinar --retomar                       # o treino mais recente (maior model-NN)
atividade1-treinar --retomar model-01              # um treino específico
atividade1-treinar --retomar caminho/checkpoint.pt # ou um arquivo direto
```

A retomada continua gravando na pasta do próprio treino (não cria uma nova). Use os mesmos argumentos do treino original (`--batch-size` é conferido). Como cada época tem uma semente própria (`123 + época`), a retomada recria a ordem dos lotes e pula os que já foram usados; o resultado é o mesmo de um treino sem interrupção (conferido em `tests/test_retomada.py`).

## Resultados

Modelo base (`BasicModel`, 11,4M parâmetros), 1 época (1.675 passos, 27,4M tokens), batch 64, contexto 256, AdamW lr 4e-4, sem otimizações. É a referência para comparar as modificações.

| Treino | Dispositivo | Val loss | BPB (val inteira) | Tokens/s | Pico de memória | Tempo |
|---|---|---|---|---|---|---|
| `model-01` | Apple M4 (MPS) | 4,965 (passo 1512) | 1,387 | 9.340 | 4,07 GB | 51 min |

O BPB foi calculado depois do treino, com `bits_por_byte` sobre os 97 lotes de validação. Em uma T4 (Colab), o mesmo treino terminou com val loss 4,900 no passo 1670; a diferença vem da ordem das contas e do dropout em cada GPU, não do código.

Para comparar uma otimização com esta linha: tokens/s deve subir e memória de pico cair, com val loss e BPB praticamente iguais para o mesmo número de tokens. A explicação de cada otimização está em [`docs/OPTIMIZATIONS_EXPLAINED.md`](docs/OPTIMIZATIONS_EXPLAINED.md).

## Estrutura

| Arquivo | Conteúdo | Seção do notebook |
|---|---|---|
| `src/atividade1/config.py` | `GPT_CONFIG`, hiperparâmetros, escolha do dispositivo | 1, 6 |
| `src/atividade1/corpus.py` | localizar e conferir o corpus | 2 |
| `src/atividade1/tokenizer.py` | `TokenizadorUFCG` (interface do tiktoken), fertilidade | 3 |
| `src/atividade1/data.py` | pré-tokenização, `GPTDatasetV1`, `GPTDatasetTokens`, `criar_dataloader`, `lotes_da_epoca` | 4, 5, 6, 8 |
| `src/atividade1/models/base_model.py` | `BasicModel`: monta o modelo base (`TransformerBlock` + `BasicModel`), igual ao `GPTModel` do livro (caps. 3–4), sem otimizações | 7 |
| `src/atividade1/models/attention/` | módulos de atenção: `multi_head_attention.py` (`MultiHeadAttention` do livro, versão ingênua) | 7 |
| `src/atividade1/models/feed_forward/` | módulos feed-forward: `feed_forward.py` (`FeedForward` denso e `GELU` do livro) | 7 |
| `src/atividade1/models/normalization.py` | `LayerNorm` do livro | 7 |
| `src/atividade1/models/utils.py` | `generate_text_simple` e `contar_parametros` (servem para qualquer modelo) | 7 |
| `src/atividade1/training.py` | `ModelTrainer` (loop do cap. 5 + checkpoint e retomada) e funções de loss do livro | 7, 8 |
| `src/atividade1/checkpoint.py` | `salvar_checkpoint`, `carregar_checkpoint` | 8 |
| `src/atividade1/metrics.py` | bits por byte | 9 |
| `src/atividade1/runs.py` | pastas numeradas por treino (`model-01`, `model-02`, ...) | |
| `src/atividade1/cli/` | comandos `pretokenizar`, `conferir`, `treinar`, `inferir` | |
| `tests/` | testes do dataset, dataloader, modelo e checkpoint (`pytest`) | |
| `docs/OPTIMIZATIONS_EXPLAINED.md` | explicação das otimizações (QKV unificado, FlashAttention, precisão mista, AdamW fused, `torch.compile`) | |

O modelo e o loop de treino foram copiados do pacote `llms_from_scratch` (Apache 2.0, Sebastian Raschka) para dentro do projeto, para que as modificações da atividade possam ser feitas direto no código.

## Próximos passos (do enunciado)

- [ ] **Loop de treino** do cap. 5 com as melhorias do Apêndice D: warmup linear, cosine decay, gradient clipping e AdamW com weight decay só nas matrizes.
- [ ] Orçamento de **1 época** (`len(train_loader)` passos), avaliando a loss de validação a cada ~10% do treino.
- [x] **Checkpoint** a cada N passos e retomada (`--checkpoint-every`, `--retomar`).
- [x] Registrar loss, tokens/s e memória de pico (`historico.json` de cada treino).
- [x] Uma pasta por treino (`artifacts/model-NN`) e inferência (`atividade1-inferir`).
- [ ] Graduação: decodificação (temperatura, top-k, top-p) e a modificação do menu.
- [ ] Pós: precisão mista e FlashAttention no vanilla, depois os dois MoE e a modificação à escolha.
