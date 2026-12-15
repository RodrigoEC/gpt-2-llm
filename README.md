# Atividade 1: GPT-2 do zero em português

Treino do `GPTModel` do livro *Build a Large Language Model (From Scratch)* (Raschka) no corpus de introduções da UFCG, com as modificações da trilha da pós: otimizações de treino, dois Mixture of Experts e RoPE. A análise completa dos resultados está no artigo, em [`artigo/artigo.pdf`](artigo/artigo.pdf).

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"            # ".[dev,analise]" para o atividade1-analisar-moe (pandas, pyarrow)
```

O corpus (`corpus_ufcg_introducoes_alunos.zip`) deve estar descompactado em `corpus/`:

```
corpus/
├── train.txt  val.txt  train.parquet  val.parquet
└── tokenizer_16k/tokenizer.json
```

## Uso

```bash
atividade1-pretokenizar        # tokeniza o corpus uma vez (artifacts/train_ids.npy e val_ids.npy)
atividade1-conferir            # confere tokenizador, dataset, modelo, checkpoint e BPB
atividade1-treinar             # treina 1 época com as otimizações (artifacts/model-01, model-02, ...)
atividade1-inferir --modelo rope --contexto "A educação no Brasil" --max-new-tokens 30
```

Sem instalar, use `PYTHONPATH=src python -m atividade1.cli.<comando>`. Cada comando tem `--help`. Opções comuns: `--data-dir` (padrão `corpus`), `--work-dir` (padrão `artifacts`) e `--device` (`auto`, `cuda`, `mps` ou `cpu`). No Mac, `caffeinate -i` antes do comando impede que o computador durma durante o treino.

### Reproduzir os treinos

Os cinco treinos usam a mesma semente, 1 época (1.675 passos, batch 64, contexto 256) e a mesma curva de learning rate:

```bash
LR="--lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5"
caffeinate -i atividade1-treinar --nome vanilla-sem-opt --vanilla $LR   # livro, sem otimizações
caffeinate -i atividade1-treinar --nome vanilla-opt $LR                 # 1. vanilla com otimizações
caffeinate -i atividade1-treinar --nome moe_ativos  $LR --feed-forward moe-ativos   # 2.
caffeinate -i atividade1-treinar --nome moe_totais  $LR --feed-forward moe-totais   # 3.
caffeinate -i atividade1-treinar --nome rope        $LR --posicao rope              # 4.
```

Para um experimento de ponta a ponta (pré-tokeniza se faltar, treina com a mesma curva de lr, mede o BPB na validação inteira, roda `analisar-moe` ou `avaliar-contexto` quando faz sentido e gera as amostras), com tudo em `experimento-<nome>.log`:

```bash
caffeinate -i sh scripts/experimento.sh rope-2 --posicao rope      # aceita qualquer flag do atividade1-treinar
PASSOS=20 sh scripts/experimento.sh teste-rapido                   # só confere se tudo roda
TESTE=teste.parquet sh scripts/experimento.sh moe-2 --feed-forward moe-ativos   # também mede o BPB no teste
```

Cada treino grava em `artifacts/<nome>/`: `checkpoint.pt` (a cada 200 passos), `modelo.pt` (pesos finais), `historico.json` (losses, tokens/s, memória, tempo e config) e `treino.log`. Um treino interrompido continua com `atividade1-treinar --retomar <nome>`, com o mesmo resultado de um treino sem interrupção.

### Análises e entregáveis

```bash
caffeinate -i sh scripts/rodadas_curtas.sh                 # 6 rodadas de 200 passos, uma otimização de cada vez
atividade1-analisar-moe --modelo moe_ativos                # carga e especialização dos especialistas
atividade1-avaliar-contexto --modelo rope                  # RoPE com janelas de 256, 512 e 1024
atividade1-amostras --modelo vanilla-opt moe_ativos moe_totais rope --saida docs/AMOSTRAS.md
python evaluate.py teste.txt --modelo vanilla-opt rope     # BPB de um arquivo (.txt ou .parquet)
python scripts/figuras.py                                  # figuras do artigo
```

O `evaluate.py` recebe um arquivo no formato do corpus (documentos separados por `<|endoftext|>`), processa como a validação do treino (janelas de 256 tokens sem sobreposição) e devolve loss, BPB e perplexidade de cada modelo, com o SHA-256 do `modelo.pt` usado.

## O que foi aplicado

**Loop de treino (cap. 5 + Apêndice D):** warmup linear, cosine decay e gradient clipping (norma 1,0), com AdamW (weight decay 0,1). A curva padrão do livro (`--lr 4e-4`, 20% de warmup) deixa o lr médio baixo demais para 1 época, por isso os treinos usam pico de 1e-3 e 5% de warmup.

**Otimizações (treino 1)**, todas ligadas por padrão; `--vanilla` desliga todas. Explicação em [`docs/OPTIMIZATIONS_EXPLAINED.md`](docs/OPTIMIZATIONS_EXPLAINED.md).

| Flag | O que faz |
|---|---|
| `--atencao flash` | QKV numa camada só + `scaled_dot_product_attention` (SDPA) |
| `--precisao fp16` | precisão mista com `torch.autocast` e `GradScaler` |
| `--adamw-fused` | AdamW num kernel só |
| `--compile` | `torch.compile` no modelo |

**Mixture of Experts (treinos 2 e 3):** `--feed-forward` troca o FFN de cada bloco por 8 especialistas com roteamento top-2, loss de balanceamento do Switch Transformer (α = 0,01, `--coef-balanceamento`) e fator de capacidade 1,25 (`--fator-capacidade`). O código está em `models/feed_forward/moe.py`.

| FFN | Dimensão oculta | Parâmetros totais | Ativos por token |
|---|---|---|---|
| denso (vanilla) | 1024 | 11.414.016 | 11.414.016 |
| `moe-ativos` | 8 × 512 | 17.733.120 | 11.423.232 |
| `moe-totais` | 8 × 128 | 11.429.376 | 9.847.296 |

**RoPE (treino 4):** `--posicao rope` remove o embedding posicional aprendido e gira Q e K em cada camada de atenção (`models/rope.py`, do capítulo Llama do livro). Sem pesos novos, o modelo pode ser avaliado com janelas maiores que a de treino.

**Tamanho do modelo:** `--emb-dim`, `--camadas` e `--cabecas` mudam o tamanho (padrão 256 / 4 / 4). Treinos de outro tamanho não são comparáveis com os resultados abaixo.

## Resultados

Validação inteira (1,58M tokens), Apple M4 (MPS), uma rodada por configuração.

| Treino | BPB | vs. vanilla | Perplexidade | Tokens/s | Memória | Tempo |
|---|---|---|---|---|---|---|
| vanilla sem otimizações | 1,3412 | +0,15% | 104,7 | 9.758 | 4,07 GB | 49 min |
| 1. vanilla | 1,3392 | — | 104,0 | 14.676 | 2,74 GB | 33 min |
| 2. MoE, mesmos ativos | 1,3138 | −1,9% | 95,2 | 12.579 | 3,21 GB | 40 min |
| 3. MoE, mesmos totais | 1,3658 | +2,0% | 114,0 | 15.689 | 2,72 GB | 32 min |
| 4. RoPE | **1,2279** | **−8,3%** | **70,7** | 14.121 | 2,74 GB | 35 min* |

\* Reconstruído dos logs: o treino foi interrompido e retomado, e a pausa foi descontada.

**Otimizações, uma de cada vez** (rodadas curtas de 200 passos):

| Configuração | Tokens/s | vs. sem otimizações | Memória |
|---|---|---|---|
| sem otimizações | 9.846 | — | 4,07 GB |
| + SDPA | 9.512 | −3% | 4,07 GB |
| + SDPA + fp16 | 9.748 | −1% | 4,16 GB |
| + SDPA + fp16 + AdamW fused | 10.024 | +2% | 4,16 GB |
| só `torch.compile` | 14.158 | +44% | 2,93 GB |
| todas | **15.689** | **+59%** | **2,74 GB** |

**RoPE com janelas maiores** (treinado com 256):

| Janela | BPB | Loss nas posições 0–255 | Loss nas posições finais |
|---|---|---|---|
| 256 | 1,228 | 4,26 | — |
| 512 | 1,272 | 4,26 | 4,56 (256–511) |
| 1024 | 1,343 | 4,25 | 4,96 (768–1023) |

Os números completos estão nos `historico.json`, `analise_moe.json` e `avaliacao_contexto.json` de cada treino, e as amostras dos 3 prompts fixos em [`docs/AMOSTRAS.md`](docs/AMOSTRAS.md).

## Checkpoints finais (SHA-256)

Os `modelo.pt` ficam fora do git, pelo tamanho. Hashes registrados antes da liberação do teste (`shasum -a 256 artifacts/*/modelo.pt`):

| Treino | SHA-256 |
|---|---|
| `vanilla-sem-opt` | `4a01d7b400c41e44f87f1f991add56cd597638343c03cb226f89d01c9c7f0457` |
| `vanilla-opt` | `8d77a9a69dcc2152841325707f1ec44525d20cb65c11df8a11854a9ef02c8f9e` |
| `moe_ativos` | `1ffef12532b924c54d3587202122d175ce8d3b19c7bbd36f749893255acbbc8d` |
| `moe_totais` | `9b6c965097507bd3509a04a4dfd21971b78d950ea1006d5deb9ed8ba95622604` |
| `rope` (melhor modelo) | `36299d97f3aa1801fe2b2757362fcda6c58f7f8d710b517295ede1cc74b98ace` |

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/atividade1/models/` | modelo base, atenção (livro e SDPA), FFN (denso e MoE), RoPE |
| `src/atividade1/training.py`, `agenda.py` | loop de treino, checkpoint e retomada; curva do lr |
| `src/atividade1/data.py`, `tokenizer.py`, `metrics.py` | pré-tokenização e dataloaders; tokenizador; BPB |
| `src/atividade1/cli/` | os comandos `atividade1-*` |
| `evaluate.py` | BPB de um arquivo de texto (entregável) |
| `scripts/` | rodadas curtas das otimizações e figuras do artigo |
| `artigo/` | artigo no modelo SBC (`tectonic artigo/artigo.tex`) |
| `tests/` | testes (`pytest`) |

O modelo e o loop de treino foram copiados do pacote `llms_from_scratch` (Apache 2.0, Sebastian Raschka) para dentro do projeto, para que as modificações pudessem ser feitas direto no código.
