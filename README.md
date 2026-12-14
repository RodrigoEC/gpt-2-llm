# Atividade 1: GPT-2 do zero em português

Treino do `GPTModel` do livro *Build a Large Language Model (From Scratch)* no corpus de introduções da UFCG. Este projeto é a versão em Python do notebook [`Copy_of_atividade1_inicio.ipynb`](Copy_of_atividade1_inicio.ipynb): tokenizador, pré-tokenização, dataloaders, modelo base, treino simples do cap. 5, checkpoint e bits por byte, mais as otimizações de desempenho do material bônus do livro (`ch05/10_llm-training-speed`).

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

# 3. treina o modelo base (1 época, loop do cap. 5 + Apêndice D do livro, com as otimizações)
atividade1-treinar
atividade1-treinar --vanilla        # o mesmo treino sem nenhuma otimização

# 4. gera texto com o modelo treinado (greedy)
atividade1-inferir                                   # treino mais recente, contexto padrão
atividade1-inferir --modelo rope --contexto "A educação no Brasil" --max-new-tokens 30
atividade1-inferir --modelo artifacts/rope/checkpoint.pt  # também aceita um .pt (até um checkpoint de treino em andamento)
```

A geração é *greedy* (sempre o token mais provável), igual à amostra impressa no fim do treino: o mesmo modelo e o mesmo contexto dão sempre o mesmo texto, e é comum ela entrar em repetições. Uma amostra só não serve para comparar modelos; para isso use a loss de validação e o BPB.

Sem instalar, o mesmo funciona com `python -m atividade1.cli.<comando>` e `PYTHONPATH=src`.

Opções comuns: `--data-dir` (padrão `corpus`), `--work-dir` (padrão `artifacts`), `--device` (`auto`, `cuda`, `mps` ou `cpu`). No treino: `--epochs`, `--batch-size`, `--lr`, `--eval-freq`, `--eval-iter`, `--checkpoint-every`, `--retomar` e `--max-steps` (para testes rápidos). Na inferência: `--modelo`, `--contexto` e `--max-new-tokens`. Veja `--help` de cada comando.

Por padrão o treino avalia a cada 167 passos (`--eval-freq 167`), ~10% da época de 1.675 passos: o passo 0 e mais 10 avaliações, a última no passo 1670. No Mac, `caffeinate -i` impede que o computador durma durante o treino:

```bash
caffeinate -i atividade1-treinar
```

### Tamanho do modelo

`--emb-dim`, `--camadas` e `--cabecas` mudam o tamanho do modelo (padrão: a configuração base da atividade, 256 / 4 / 4, ~11M parâmetros). O tamanho fica registrado no checkpoint e no `historico.json`; a retomada, o `evaluate.py`, as amostras e as outras análises leem dali. Treinos de outro tamanho ou com mais épocas **não são comparáveis** com os da seção [Resultados](#resultados), que seguem o orçamento da atividade. Exemplo, por curiosidade (MoE mesmos ativos + RoPE, 512 dimensões, 2 épocas: ~54M parâmetros totais e ~29M ativos):

```bash
caffeinate -i atividade1-treinar --nome moe_ativos-rope-512 --feed-forward moe-ativos --posicao rope --emb-dim 512 --epochs 2 --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5
```

### Learning rate e gradient clipping (Apêndice D)

O loop de treino segue o `train_model` do Apêndice D do livro (`src/atividade1/agenda.py` e `ModelTrainer.train_step`):

- **Warmup linear** nos primeiros 20% dos passos: o lr sobe de `3e-5` até o pico (`--lr`, padrão `4e-4`).
- **Cosine decay** no resto: o lr desce em meia curva de cosseno até `1e-6` no último passo.
- **Gradient clipping** com norma máxima 1,0, a partir do fim do warmup. Com fp16, os gradientes são tirados da escala do `GradScaler` (`scaler.unscale_`) antes de medir a norma.

Com 1 época (1.675 passos), o warmup dura 335 passos e o lr chega ao pico no passo 335. A curva cobre `--epochs` épocas, ou `--max-steps` passos se for menor (assim uma rodada curta também faz a curva inteira). O weight decay continua em todos os parâmetros, como no livro (`AdamW(model.parameters(), weight_decay=0.1)`).

| Flag (padrão) | O que faz |
|---|---|
| `--agenda cosseno` | warmup + cosine decay; `constante` deixa o lr fixo em `--lr` (loop do cap. 5) |
| `--lr 4e-4` | lr de pico |
| `--fracao-warmup 0.2`, `--lr-inicial 3e-5`, `--lr-minimo 1e-6` | forma da curva |
| `--max-norma-grad 1.0` | limite do gradient clipping (`0` desliga) |

Os padrões são os do livro. Em 1 época eles deixam o lr médio baixo demais e pioram o resultado. Os treinos da seção [Resultados](#resultados) usam `--lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5`: com o warmup curto e o pico de 1e-3, o lr médio fica em ~5e-4, contra ~2e-4 da curva do livro, e o modelo aprende mais na única época.

`--agenda constante --max-norma-grad 0` reproduz os treinos feitos antes do Apêndice D. O lr de cada avaliação vai para o campo `lrs` do `historico.json` e aparece na linha impressa. Como o lr depende só do passo, a retomada continua no mesmo ponto da curva; a curva e o clipping são lidos do checkpoint (checkpoints de antes do Apêndice D retomam com lr constante e sem clipping).

### Uma pasta por treino

Cada `atividade1-treinar` novo cria a sua pasta em `artifacts/`: com `--nome moe_ativos`, a pasta `artifacts/moe_ativos`; sem `--nome`, a próxima numerada (`model-01`, `model-02`, ...). Um treino nunca sobrescreve outro (se o nome já existe, o comando para). Qualquer pasta com `checkpoint.pt`, `historico.json` ou `modelo.pt` conta como treino, então dá para renomear pastas; sem `--modelo`/`--retomar TREINO`, os comandos usam o treino modificado mais recentemente. Os ids pré-tokenizados (`train_ids.npy`, `val_ids.npy`) ficam em `artifacts/`, compartilhados por todos os treinos.

```
artifacts/
├── train_ids.npy, val_ids.npy
├── vanilla-sem-opt/  treino do livro sem otimizações: checkpoint.pt, modelo.pt, historico.json, treino.log
├── curta-1-vanilla/ ... curta-6-so-compile/   rodadas curtas das otimizações: historico.json, treino.log
├── vanilla-opt/   treino 1: checkpoint.pt, modelo.pt, historico.json, treino.log,
│                  avaliacao_contexto.json/.log
├── moe_ativos/    treino 2: ..., analise_moe.json/.log
├── moe_totais/    treino 3: ..., analise_moe.json/.log
└── rope/          treino 4: ..., avaliacao_contexto.json/.log
```

Os `.pt` e `.npy` ficam fora do git (`.gitignore`); os JSON e os `.log` de cada treino são versionados, e é deles que saem os números da seção [Resultados](#resultados). `treino.log` é a saída do `atividade1-treinar`; o do `rope` junta a execução interrompida e a retomada.

O treino salva `modelo.pt` (só os pesos) na pasta dele no fim, e `historico.json` junto com cada checkpoint e no fim (assim um treino interrompido também deixa o histórico). O histórico tem:

| Campo | Conteúdo |
|---|---|
| `train_losses`, `val_losses`, `tokens_seen` | losses e tokens vistos em cada avaliação |
| `lrs`, `agenda_lr`, `max_norma_grad` | lr do passo de cada avaliação, a curva do lr (Apêndice D) e o limite do gradient clipping |
| `tokens_por_s` | vazão (tokens/s) de cada intervalo entre avaliações, só com o tempo dos passos de treino |
| `tokens_por_s_medio` | vazão média do treino todo, sem o 1º passo de cada época (aquecimento: workers do DataLoader e GPU) |
| `memoria_pico_gb`, `memoria_pico_fonte` | pico de memória e como foi medido: `torch.cuda.max_memory_allocated` na CUDA; no MPS, a memória alocada amostrada depois do forward e do backward de cada passo; na CPU, o pico de memória do processo |
| `tempo_treino_s`, `duracao_s` | segundos só de passos de treino, e de relógio (com avaliações e checkpoints), somando retomadas |
| `passos`, `checkpoints` | passos feitos e um registro de cada checkpoint salvo (passo, época, lote, tokens, tempo) |
| `config`, `args`, `dispositivo`, `pasta`, `otimizacoes` | configuração do modelo, argumentos do treino, pasta onde ele foi salvo e otimizações usadas |

### Otimizações

Por padrão, o treino usa as quatro otimizações pedidas no enunciado (explicadas em [`docs/OPTIMIZATIONS_EXPLAINED.md`](docs/OPTIMIZATIONS_EXPLAINED.md)):

| Flag (padrão) | O que faz | Onde está |
|---|---|---|
| `--atencao flash` | QKV numa camada só + `scaled_dot_product_attention` (FlashAttention / memory-efficient), sem montar a matriz T × T | `models/attention/flash_attention.py` |
| `--precisao fp16` | forward e loss em float16 com `torch.autocast`, e `GradScaler` para os gradientes não virarem zero | `ModelTrainer.train_step` |
| `--adamw-fused` | AdamW num kernel só para todos os parâmetros | `cli/treinar.py` (`criar_adamw`) |
| `--compile` | `torch.compile` no modelo (os checkpoints continuam com os pesos do modelo original) | `ModelTrainer.__init__` |

`--vanilla` parte de tudo desligado (atenção ingênua do livro, fp32, AdamW comum, sem compile). As flags acima ainda ligam uma de cada vez, para medir cada ganho separadamente:

```bash
atividade1-treinar --vanilla                                  # antes
atividade1-treinar --vanilla --atencao flash                  # + SDPA
atividade1-treinar --vanilla --atencao flash --precisao fp16  # + precisão mista
atividade1-treinar                                            # todas (depois)
atividade1-treinar --no-compile                               # todas menos uma
```

Também há `--precisao bf16` (GPUs com bfloat16, sem GradScaler). As otimizações usadas vão para o campo `otimizacoes` do `historico.json`. Na retomada, a atenção e a precisão são lidas do checkpoint (mudar a atenção muda os nomes dos pesos); `--adamw-fused` e `--compile` podem mudar. O `atividade1-inferir` descobre a atenção pelos nomes dos pesos, então funciona com treinos de qualquer tipo.

### Mixture of Experts (treinos 2 e 3)

`--feed-forward` troca o FFN denso de cada bloco por uma camada MoE: 8 especialistas, roteamento top-2 e loss de balanceamento de carga do Switch Transformer. Cada especialista é o `FeedForward` do livro (Linear → GELU → Linear) com uma dimensão oculta menor, então o MoE é a única mudança em relação ao vanilla. As otimizações do treino 1 continuam ligadas.

```bash
# treino 2: MoE com os mesmos parâmetros ATIVOS por token que o vanilla (mesmo custo por token)
caffeinate -i atividade1-treinar --feed-forward moe-ativos

# treino 3: MoE com os mesmos parâmetros TOTAIS que o vanilla
caffeinate -i atividade1-treinar --feed-forward moe-totais

# utilização dos especialistas: ao longo do treino e por token, categoria e centro na validação
atividade1-analisar-moe --modelo moe_ativos
```

| FFN | Dimensão oculta | Parâmetros totais | Ativos por token |
|---|---|---|---|
| `denso` (vanilla) | 1024 | 11.414.016 | 11.414.016 |
| `moe-ativos` (treino 2) | 512 = 4d / top_k | 17.733.120 | 11.423.232 |
| `moe-totais` (treino 3) | 128 = 4d / E | 11.429.376 | 9.847.296 |

A pequena diferença em relação ao vanilla é o roteador (256 × 8 por bloco) e o viés de saída, que se repete em cada especialista.

Como a camada funciona (`models/feed_forward/moe.py`):

- **Roteador:** `softmax(x · W_r)` dá uma probabilidade por especialista. Os 2 maiores são escolhidos, seus pesos renormalizados para somar 1 (como no Mixtral e no Qwen3), e a saída é a soma ponderada dos 2 especialistas. O roteador roda em fp32 mesmo com fp16 ligado.
- **Loss de balanceamento:** `L_aux = E · Σ f_i · P_i` por bloco (`f_i` = fração das escolhas que foi para i, `P_i` = probabilidade média dada a i). Vale 1 com carga uniforme. O treino usa `CE + α · Σ_blocos L_aux`, com α = 0,01 (`--coef-balanceamento`; `0` desliga, para ver o colapso). As losses de treino e validação registradas são só a cross-entropy, comparáveis com o vanilla.
- **Capacidade:** no treino, cada especialista processa no máximo `1,25 × N · top_k / E` tokens por lote (`--fator-capacidade`). O excedente é descartado naquele especialista, e o residual do bloco carrega o token adiante. Com capacidade fixa, os especialistas rodam juntos num `bmm` de forma fixa e o `torch.compile` não recompila a cada lote. Na avaliação e na geração nenhum token é descartado.

A cada avaliação, o treino imprime a loss auxiliar média por bloco, a maior carga entre os especialistas e a fração de escolhas descartadas. O campo `moe` do `historico.json` guarda a carga de cada especialista em cada camada (`uso`). O `atividade1-analisar-moe` junta essa trajetória com uma passada pela validação e grava `analise_moe.json` na pasta do treino com:

- a fração das escolhas de cada especialista por categoria de token: palavras funcionais, números, citações no formato (AUTOR, ano) (detectadas por expressão regular), pontuação e demais;
- a mesma fração por centro (`sigla_centro` do `val.parquet`);
- os tokens mais roteados para cada especialista.

Ele precisa de `pandas` e `pyarrow` (`pip install -e ".[analise]"`).

Na retomada, o tipo de FFN e os argumentos do MoE vêm do checkpoint. O `atividade1-inferir` reconhece o MoE pelos pesos: o número de especialistas sai do roteador, o top-k de um buffer e a variação da dimensão oculta.

Os resultados dos treinos completos (`moe_ativos` e `moe_totais`) estão em [Resultados](#mixture-of-experts-treinos-2-e-3-apple-m4-mps).

### RoPE e extrapolação de contexto (treino 4)

`--posicao rope` tira o embedding posicional aprendido (a tabela de 256 posições somada na entrada) e gira Q e K em cada camada de atenção (`models/rope.py`, copiado do capítulo Llama do livro). O resto do modelo, as otimizações e o loop de treino ficam iguais ao vanilla.

```bash
# treino 4: RoPE no lugar do embedding posicional aprendido (contexto de treino 256)
caffeinate -i atividade1-treinar --posicao rope --nome rope

# extrapolação: loss, BPB e perplexidade na validação com janelas de 256, 512 e 1024
atividade1-avaliar-contexto --modelo rope
atividade1-avaliar-contexto --modelo vanilla-opt   # o embedding aprendido não roda além de 256
```

Como funciona:

- **Ponteiros:** cada cabeça tem 64 números, vistos como 32 pares. Cada par é um "ponteiro" que gira `posição × θ_i`, com `θ_i = 10000^(−2i/64)`: o par 0 dá uma volta a cada ~6 tokens e o último a cada ~47.000. No produto `Q·K`, as posições absolutas se cancelam e sobra só a distância entre os dois tokens.
- **Só Q e K:** a posição decide *quem olha para quem* (os scores). V é o conteúdo entregue e não é girado.
- **Sem pesos novos:** cos/sin são calculados, não aprendidos, e ficam fora do `state_dict`. O modelo tem 65.536 parâmetros a menos que o vanilla (a tabela de 256 × 256). Na retomada, a posição vem do checkpoint; o `atividade1-inferir`, o `atividade1-analisar-moe` e o `atividade1-avaliar-contexto` reconhecem o RoPE pela falta de `pos_emb.weight`.
- **Janelas maiores:** com RoPE, o modelo calcula cos/sin para qualquer tamanho de janela, e a atenção ingênua refaz a máscara causal quando a janela passa de 256. Com o embedding aprendido, uma janela maior que 256 dá erro.

O `atividade1-avaliar-contexto` corta a validação em janelas sem sobreposição de cada tamanho e grava `avaliacao_contexto.json` na pasta do treino, com a loss média por posição e por faixa de 256 posições. Os tokens nas posições 0–255 só usam distâncias vistas no treino; os das posições 256 em diante dependem de distâncias que o modelo nunca viu, e é ali que a extrapolação aparece.

### Checkpoints e retomada

Durante o treino, `checkpoint.pt` é salvo na pasta do treino **a cada 200 passos** (`--checkpoint-every N`; `0` desliga), ao fim de cada época e ao parar por `--max-steps`. Ele guarda tudo o que é preciso para continuar: pesos, estado do AdamW, passo, época, lote dentro da época, histórico de losses, tempo de treino e o estado dos geradores aleatórios. Cada checkpoint substitui o anterior, e a gravação é atômica (arquivo temporário + renomear), então uma interrupção no meio não corrompe o último checkpoint.

Para continuar um treino interrompido:

```bash
atividade1-treinar --retomar                       # o treino mais recente
atividade1-treinar --retomar rope                   # um treino específico
atividade1-treinar --retomar caminho/checkpoint.pt # ou um arquivo direto
```

A retomada continua gravando na pasta do próprio treino (não cria uma nova). Use os mesmos argumentos do treino original (`--batch-size` é conferido). Como cada época tem uma semente própria (`123 + época`), a retomada recria a ordem dos lotes e pula os que já foram usados; o resultado é o mesmo de um treino sem interrupção (conferido em `tests/test_retomada.py`).

## Entrega: checkpoints finais, `evaluate.py` e amostras

### Checkpoints finais (SHA-256)

Os pesos finais de cada treino ficam em `artifacts/<treino>/modelo.pt` (fora do git, pelo tamanho). Hashes registrados antes da liberação do teste:

| Treino | Arquivo | SHA-256 |
|---|---|---|
| vanilla sem otimizações | `artifacts/vanilla-sem-opt/modelo.pt` | `4a01d7b400c41e44f87f1f991add56cd597638343c03cb226f89d01c9c7f0457` |
| 1. vanilla (treino otimizado) | `artifacts/vanilla-opt/modelo.pt` | `8d77a9a69dcc2152841325707f1ec44525d20cb65c11df8a11854a9ef02c8f9e` |
| 2. MoE, mesmos ativos | `artifacts/moe_ativos/modelo.pt` | `1ffef12532b924c54d3587202122d175ce8d3b19c7bbd36f749893255acbbc8d` |
| 3. MoE, mesmos totais | `artifacts/moe_totais/modelo.pt` | `9b6c965097507bd3509a04a4dfd21971b78d950ea1006d5deb9ed8ba95622604` |
| 4. RoPE (melhor modelo) | `artifacts/rope/modelo.pt` | `36299d97f3aa1801fe2b2757362fcda6c58f7f8d710b517295ede1cc74b98ace` |

Para conferir:

```bash
shasum -a 256 artifacts/*/modelo.pt
```

### `evaluate.py`: BPB de um arquivo de texto

```bash
python evaluate.py corpus/val.txt --modelo vanilla-sem-opt vanilla-opt moe_ativos moe_totais rope
python evaluate.py teste.txt --modelo vanilla-opt rope     # quando o teste for liberado
```

Recebe um `.txt` no formato do corpus (documentos separados por uma linha com `<|endoftext|>`) ou um `.parquet` com a coluna `texto`, e devolve loss, BPB e perplexidade de cada modelo, com o SHA-256 do `modelo.pt` usado. O texto passa pelo mesmo caminho da validação no treino: cada documento é tokenizado com o `<|endoftext|>` no fim e os ids são cortados em janelas de 256 tokens sem sobreposição. O resultado vai para `artifacts/<treino>/avaliacao_<arquivo>.json`. Também existe como `atividade1-avaliar` e roda sem instalar o pacote.

Conferência na validação: o `evaluate.py` reproduz o BPB calculado no fim de cada treino nos 5 modelos (1,3412, 1,3392, 1,3138, 1,3658 e 1,2279).

| Treino | BPB (val) | Loss | Perplexidade |
|---|---|---|---|
| `vanilla-sem-opt` | 1,3412 | 4,651 | 104,7 |
| `vanilla-opt` | 1,3392 | 4,644 | 104,0 |
| `moe_ativos` | 1,3138 | 4,556 | 95,2 |
| `moe_totais` | 1,3658 | 4,736 | 114,0 |
| `rope` | **1,2279** | **4,258** | **70,7** |

### Amostras dos 3 prompts fixos

```bash
atividade1-amostras --modelo vanilla-sem-opt vanilla-opt moe_ativos moe_totais rope --saida docs/AMOSTRAS.md
```

Gera "Nos últimos anos,", "Este trabalho tem como objetivo" e "No contexto brasileiro," com cada modelo (decodificação greedy, 50 tokens novos), grava `artifacts/<treino>/amostras.json` e junta tudo em [`docs/AMOSTRAS.md`](docs/AMOSTRAS.md). Com greedy, todos os modelos entram em repetição ("a partir da pesquisa, a partir da pesquisa, ..."), o comportamento esperado de um modelo de 11M parâmetros treinado por 1 época. O RoPE é o que mais demora a repetir: produz frases completas e a estrutura típica de uma introdução ("1.1.1 Objetivo Geral", "No Capítulo 3, são apresentados os resultados obtidos") antes de entrar em laço.

## Resultados

Todos os treinos: Apple M4 (MPS), modelo base de 256 dimensões, 4 camadas e 4 cabeças, 1 época (1.675 passos, 27,4M tokens), batch 64, contexto 256, com as quatro otimizações e o loop do Apêndice D com a **curva ajustada**: `--lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5` (warmup de 83 passos, de 3e-5 a 1e-3, cosine decay até 4e-5 e clipping 1,0). A seção [Learning rate e gradient clipping](#learning-rate-e-gradient-clipping-apêndice-d) explica por que não usamos a curva padrão do livro. O BPB é calculado depois do treino, na validação inteira (97 lotes, 1,58M tokens). A val loss é a da última avaliação durante o treino (5 lotes, passo 1670).

```bash
caffeinate -i atividade1-treinar --nome vanilla-opt --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5
caffeinate -i atividade1-treinar --nome moe_ativos  --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5 --feed-forward moe-ativos
caffeinate -i atividade1-treinar --nome moe_totais  --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5 --feed-forward moe-totais
caffeinate -i atividade1-treinar --nome rope        --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5 --posicao rope
```

| Treino | Parâmetros (totais / ativos) | Val loss | BPB (val inteira) | vs. vanilla | Perplexidade (val inteira) | Tokens/s | Pico de memória | Tempo de passos | Tempo de parede |
|---|---|---|---|---|---|---|---|---|---|
| 1. `vanilla-opt` (denso) | 11.414.016 | 4,722 | 1,3392 | — | 104,0 | 14.676 | 2,74 GB | 31 min | 33 min |
| 2. `moe_ativos` (MoE, mesmos ativos) | 17.733.120 / 11.423.232 | 4,633 | 1,3138 | −1,9% | 95,2 | 12.579 (−14%) | 3,21 GB | 36 min | 40 min |
| 3. `moe_totais` (MoE, mesmos totais) | 11.429.376 / 9.847.296 | 4,814 | 1,3658 | +2,0% | 114,0 | 15.689 (+7%) | 2,72 GB | 29 min | 32 min |
| 4. `rope` (RoPE) | 11.348.480 | **4,340** | **1,2279** | **−8,3%** | **70,7** | 14.121 (−4%) | 2,74 GB | 33 min | 35 min* |

"Tempo de passos" soma só os passos de treino; "tempo de parede" inclui as avaliações, a gravação dos checkpoints e o BPB final (campo `duracao_s` do `historico.json`). \* **Reconstruído dos logs.** O treino de RoPE foi interrompido no passo 334 e retomado do checkpoint do passo 199. O `duracao_s` do `historico.json` (15.438 s) não serve: o relógio da 1ª execução já marcava 13.658 s no checkpoint do passo 199 (campo `checkpoints`), porque o Mac ficou parado durante ela, e a retomada continuou a contagem desse valor. O tempo de parede sem a pausa soma: (1) a 2ª execução inteira, medida pelo próprio relógio: 15.438 − 13.658 = **1.781 s** (passos 199 a 1675, avaliações, checkpoints e o BPB final); e (2) os passos 0 a 199 da 1ª execução: o `tempo_treino_s` (1.956 s, que soma cada passo uma vez só) menos os passos da 2ª execução, que saem da vazão de cada intervalo no `treino.log` (135 passos a 14.709 tok/s, 167 a 15.563, ..., 1.664 s no total): 1.956 − 1.664 = **293 s**. Total: 1.781 + 293 = 2.073 s ≈ **35 min**, sem os passos 199 a 334 refeitos. Confere com os outros treinos, que gastam ~2 min além do tempo de passos (RoPE: 33 min de passos). Pode ter ~1 min a mais do que um treino sem pausa, porque a 2ª execução compilou o modelo de novo.

Val loss ao longo do treino (a cada 167 passos):

| Passo | 167 | 334 | 501 | 668 | 835 | 1002 | 1169 | 1336 | 1503 | 1670 |
|---|---|---|---|---|---|---|---|---|---|---|
| vanilla | 6,408 | 5,779 | 5,418 | 5,174 | 4,990 | 4,881 | 4,808 | 4,759 | 4,737 | 4,722 |
| `moe_ativos` | 6,349 | 5,727 | 5,346 | 5,093 | 4,919 | 4,800 | 4,725 | 4,672 | 4,648 | 4,633 |
| `moe_totais` | 6,506 | 5,860 | 5,495 | 5,256 | 5,081 | 4,965 | 4,894 | 4,847 | 4,828 | 4,814 |
| RoPE | **5,950** | **5,290** | **4,885** | **4,689** | **4,554** | **4,465** | **4,413** | **4,370** | **4,352** | **4,340** |

Leitura (uma rodada por configuração):

- **A ordem é a mesma em todas as avaliações:** RoPE < MoE mesmos ativos < vanilla < MoE mesmos totais. Nenhuma curva cruza outra, então a diferença não é ruído do ponto final.
- **RoPE é a maior melhora**, com 0,38 a menos de val loss e −8,3% de BPB. A vantagem aparece cedo: −0,46 no passo 167 e −0,49 no passo 334. Saber só a distância entre os tokens ajuda o modelo desde o começo, porque o embedding aprendido precisa descobrir sozinho, posição por posição, o que significa estar em cada lugar. O custo é pequeno: −4% de vazão (girar Q e K em cada camada) e 65.536 parâmetros a menos.
- **Os MoE** estão analisados na seção [Mixture of Experts](#mixture-of-experts-treinos-2-e-3-apple-m4-mps).

### RoPE e extrapolação de contexto (treino 4)

`atividade1-avaliar-contexto` na validação inteira (1,58M tokens), com janelas sem sobreposição. Os dois modelos foram treinados com contexto 256:

| Janela | RoPE: loss / BPB / perplexidade | RoPE: loss por faixa de posição | Vanilla (embedding aprendido) |
|---|---|---|---|
| 256 | 4,258 / 1,228 / 70,7 | 0–255: 4,26 | 4,644 / 1,339 / 104,0 |
| 512 | 4,412 / 1,272 / 82,4 | 0–255: 4,26 · 256–511: 4,56 | não roda |
| 1024 | 4,658 / 1,343 / 105,4 | 0–255: 4,25 · 256–511: 4,57 · 512–767: 4,85 · 768–1023: 4,96 | não roda |

(JSON completo, com a loss de cada posição, em `artifacts/{rope,vanilla-opt}/avaliacao_contexto.json`.)

- **O RoPE roda além do contexto de treino, mas piora quanto mais longe vai.** As posições 0–255 ficam iguais em qualquer janela (4,25–4,26), e cada faixa de 256 posições depois disso é pior que a anterior: 4,56, 4,85, 4,96. O embedding aprendido não roda: só tem 256 posições.
- **Por que piora:** os pares rápidos já deram muitas voltas dentro de 256 tokens e não trazem nada novo. Os pares lentos (a partir do 16º) só viram ângulos pequenos no treino, e a distâncias maiores que 256 aparecem ângulos que o modelo nunca viu. As cabeças que usam esses pares para medir "longe" recebem sinais fora da distribuição.
- **Na prática, ver mais não ajudou:** um token na posição 600 seria previsto melhor olhando só os últimos 256 tokens (loss ~4,26) do que a janela inteira (~4,85). O RoPE puro não aproveita o contexto extra sem treino. As correções conhecidas mudam os ângulos para caberem no que o modelo viu: Position Interpolation (Chen et al., 2023), NTK-aware scaling e YaRN (Peng et al., 2023). Nenhuma delas foi implementada aqui.
- **Mesmo assim, a 1024 tokens o RoPE (BPB 1,343) empata com o vanilla na própria janela de 256 (1,339)**, porque ele parte de um modelo bem melhor.
- **Dentro da janela, a loss cai com a posição:** 5,40 no primeiro token (sem contexto nenhum), 4,69 no terceiro, ~4,35 a partir do 10º e ~4,22 no fim da janela. Mais contexto ajuda, desde que esteja dentro do que o modelo viu.

### Mixture of Experts: treinos 2 e 3 (Apple M4, MPS)

Mesmo orçamento (1 época, 27,4M tokens), mesma semente, mesmas otimizações e mesma curva de lr de `vanilla-opt`, que é a linha de comparação. MoE com 8 especialistas, top-2, α = 0,01 e capacidade 1,25. Os números estão na tabela principal.

- **Mesmos ativos (treino 2): melhor que o denso em todas as avaliações**, com a diferença crescendo de 0,06 para 0,09. Com o mesmo custo por token, 6,3M parâmetros a mais nos FFNs viram capacidade útil.
- **Mesmos totais (treino 3): pior que o denso em todas as avaliações**, por 0,08 a 0,10. Cada token usa só 1/4 do FFN, e especializar não compensa a perda de computação por token nesta escala. Em troca, é o mais rápido dos quatro (+7% de vazão).
- **Sem colapso nos dois:** em todas as camadas e avaliações, a carga de cada especialista ficou entre 8,5% e 17,8% (uniforme = 12,5%), e as escolhas descartadas pela capacidade ficaram abaixo de 0,11% depois dos primeiros 300 passos.
- **Limitação da escala:** os FFNs são só ~18% dos parâmetros do modelo denso (embeddings e cabeça de saída somam 8,2M de 11,4M), então o MoE mexe numa parte pequena do modelo.

**Vazão e memória** (tabela principal):

- **`moe_ativos` é 14% mais lento que o denso**, com o mesmo número de parâmetros ativos. A diferença é o custo do despacho: roteador, posição de cada escolha na fila do especialista (`cumsum` sobre um one-hot), `index_add` para montar a entrada de cada especialista, a folga de 25% da capacidade (cada especialista processa até 1,25× a carga média) e a coleta das saídas. A memória sobe 0,47 GB: os pesos e os estados do AdamW de 6,3M parâmetros a mais, mais os buffers do despacho.
- **`moe_totais` é 7% mais rápido que o denso.** Ele faz 1/4 das contas do FFN, mas o FFN é uma parte pequena do passo: a cabeça de saída (256 × 16.000) e a atenção dominam. A economia nas contas só um pouco supera o custo do despacho.
- A vazão no Mac varia ~10% entre execuções, então diferenças de poucos % não são conclusivas.

**Especialização** (`atividade1-analisar-moe` na validação inteira, 1,57M tokens; JSON completo em `artifacts/moe_{ativos,totais}/analise_moe.json`):

- **Por tipo de token, a especialização cresce com a profundidade.** Na camada 0 ela quase só aparece na pontuação (41% num especialista). Na última camada de `moe_ativos`:
  - um especialista recebe 46% dos números e 35% das citações; seus tokens típicos são `al`, `et`, dígitos e iniciais, ou seja, as citações "(SILVA et al., 2019)";
  - outro recebe 34% das palavras funcionais, com `de`, `a`, `o`, `da`, `do`, `em`;
  - outro recebe 36% da pontuação (`,`, `(`, `-`) e verbos curtos (`é`, `são`, `ser`);
  - outro recebe substantivos de conteúdo: `produção`, `uso`, `desenvolvimento`, `saúde`, `dados`, `análise`.

  `moe_totais` mostra o mesmo padrão: na última camada, um especialista fica com 45% dos números, outro com 35% das citações (`al`, `et`) e outro com 44% da pontuação.
- **Por área (`sigla_centro`), quase não há especialização:** a distribuição de cada centro se afasta no máximo 5 pontos percentuais da uniforme, em qualquer camada. Os especialistas se dividem por função sintática e tipo de token, não por assunto. É o mesmo padrão relatado nos estudos de roteamento de MoE, como ST-MoE (Zoph et al., 2022) e Mixtral (Jiang et al., 2024).

### Otimizações: antes e depois (Apple M4, MPS)

**Época inteira** (mesma curva de lr, semente e orçamento dos treinos finais). `vanilla-sem-opt` é o treino do livro sem as otimizações (`--vanilla`); `vanilla-opt` é o treino 1, com as quatro:

```bash
caffeinate -i atividade1-treinar --vanilla --nome vanilla-sem-opt --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5
```

| Treino | Val loss | BPB (val inteira) | Tokens/s | Pico de memória | Tempo de passos | Tempo de parede |
|---|---|---|---|---|---|---|
| `vanilla-sem-opt` | 4,730 | 1,3412 | 9.758 | 4,07 GB | 47 min | 49 min |
| `vanilla-opt` | 4,722 | 1,3392 | 14.676 | 2,74 GB | 31 min | 33 min |
| diferença | −0,008 | −0,15% | **+50%** | **−33%** | **−33%** | **−33%** |

As otimizações mudaram a velocidade e a memória, não o que o modelo aprendeu: as curvas de val loss são praticamente iguais em todas as avaliações (diferença de no máximo 0,013), e o BPB final difere em 0,15%. A diferença pequena que sobra vem do fp16 e da ordem das contas em cada kernel, não do código do modelo. A explicação de cada otimização está em [`docs/OPTIMIZATIONS_EXPLAINED.md`](docs/OPTIMIZATIONS_EXPLAINED.md).

**Rodadas curtas**, uma otimização de cada vez: 200 passos (3,3M tokens), mesma semente e mesma curva de lr dos treinos finais (`--max-steps 200 --checkpoint-every 0 --eval-freq 100 --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5`). As 6 rodam em sequência com um comando:

```bash
caffeinate -i sh scripts/rodadas_curtas.sh   # cria artifacts/curta-1-vanilla ... curta-6-so-compile
```

Tokens/s é a vazão média sem o 1º passo (onde ficam o início dos workers e a compilação); o tempo é só dos 200 passos de treino.

| Rodada | Configuração | Tokens/s | vs. vanilla | Pico de memória | Tempo (200 passos) | Val loss (passo 100) |
|---|---|---|---|---|---|---|
| `curta-1-vanilla` | `--vanilla` (tudo desligado) | 9.846 | — | 4,07 GB | 335 s | 6,776 |
| `curta-2-flash` | `--vanilla --atencao flash` | 9.512 | −3% | 4,07 GB | 346 s | 6,776 |
| `curta-3-flash-fp16` | `… --precisao fp16` | 9.748 | −1% | 4,16 GB | 338 s | 6,776 |
| `curta-4-flash-fp16-fused` | `… --adamw-fused` | 10.024 | +2% | 4,16 GB | 328 s | 6,776 |
| `curta-5-todas` | todas (padrão) | **15.689** | **+59%** | **2,74 GB** | **213 s** | 6,781 |
| `curta-6-so-compile` | `--vanilla --compile` (só compile) | 14.158 | +44% | 2,93 GB | 240 s | 6,780 |

Leitura (uma rodada por configuração, então diferenças de poucos % são ruído):

- **`torch.compile` é quase todo o ganho no Mac**, em vazão e em memória (sozinho dá +44% de vazão e −1,14 GB de memória; as outras três juntas, sem ele, +2%): ele junta operações em kernels maiores (LayerNorm, GELU, softmax, cross-entropy) e deixa de guardar os tensores intermediários entre elas.
- **SDPA sozinho não muda nada aqui**: no MPS não há o kernel FlashAttention da CUDA, e com contexto 256 a matriz T × T é pequena perto do resto. A conta é a mesma da atenção do livro (as losses batem; ver `tests/test_otimizacoes.py`).
- **fp16 quase não ajuda no MPS** (não há Tensor Cores como na T4), e o pico de memória até sobe um pouco: a maior coisa na memória são os logits (64 × 256 × 16.000 ≈ 1 GB em fp32), e a cross-entropy volta a calcular em fp32 dentro do autocast.
- **AdamW fused**: ganho pequeno; com 11M de parâmetros em poucas dezenas de tensores, o otimizador é uma parte pequena do passo.
- **As losses são iguais:** 6,776 no passo 100 nas quatro rodadas sem compile, e 6,780–6,781 com ele (o compile funde as operações e muda a ordem das contas em ponto flutuante). As otimizações mudam a velocidade, não o que o modelo aprende.
- **Os números batem com a época inteira** (`vanilla-sem-opt` 9.758 tok/s e `vanilla-opt` 14.676, +50%), dentro da variação de ~10% entre execuções no Mac.

Numa T4 os números serão outros (fp16 com Tensor Cores e o kernel memory-efficient do SDPA costumam pesar bem mais); vale repetir a tabela lá com os mesmos comandos.

## Estrutura

| Arquivo | Conteúdo | Seção do notebook |
|---|---|---|
| `src/atividade1/config.py` | `GPT_CONFIG`, hiperparâmetros, escolha do dispositivo | 1, 6 |
| `src/atividade1/corpus.py` | localizar e conferir o corpus | 2 |
| `src/atividade1/tokenizer.py` | `TokenizadorUFCG` (interface do tiktoken), fertilidade | 3 |
| `src/atividade1/data.py` | pré-tokenização, `GPTDatasetV1`, `GPTDatasetTokens`, `criar_dataloader`, `lotes_da_epoca` | 4, 5, 6, 8 |
| `src/atividade1/models/base_model.py` | `BasicModel`: monta o modelo base (`TransformerBlock` + `BasicModel`), igual ao `GPTModel` do livro (caps. 3–4), sem otimizações | 7 |
| `src/atividade1/models/attention/` | módulos de atenção: `multi_head_attention.py` (`MultiHeadAttention` do livro, versão ingênua) e `flash_attention.py` (`FlashMultiHeadAttention`: QKV unificado + SDPA); `ATENCOES` liga o nome de `--atencao` à classe | 7 |
| `src/atividade1/models/feed_forward/` | módulos feed-forward: `feed_forward.py` (`FeedForward` denso e `GELU` do livro), `moe.py` (`MoEFeedForward`: roteador top-k, loss de balanceamento, capacidade), `moe_ativos.py` (`MoEMesmosAtivos`, treino 2) e `moe_totais.py` (`MoEMesmosTotais`, treino 3); `FEED_FORWARDS` liga o nome de `--feed-forward` à classe | 7 |
| `src/atividade1/models/normalization.py` | `LayerNorm` do livro | 7 |
| `src/atividade1/models/rope.py` | `compute_rope_params` e `apply_rope` (RoPE, do capítulo Llama do livro); `BasicModel(posicao="rope")` usa no lugar do embedding posicional | |
| `src/atividade1/models/utils.py` | `generate_text_simple`, `contar_parametros`, `contar_parametros_ativos`, `detectar_atencao`, `detectar_feed_forward` e `detectar_posicao` (servem para qualquer modelo) | 7 |
| `src/atividade1/training.py` | `ModelTrainer` (loop do cap. 5 + Apêndice D, checkpoint e retomada) e funções de loss do livro | 7, 8 |
| `src/atividade1/agenda.py` | `AgendaLR`: warmup linear + cosine decay do learning rate (Apêndice D) | |
| `src/atividade1/checkpoint.py` | `salvar_checkpoint`, `carregar_checkpoint` | 8 |
| `src/atividade1/metrics.py` | bits por byte e loss por posição na janela (`perda_por_posicao`) | 9 |
| `src/atividade1/runs.py` | uma pasta por treino, com nome (`--nome`) ou numerada (`model-01`, ...) | |
| `src/atividade1/cli/` | comandos `pretokenizar`, `conferir`, `treinar`, `inferir`, `analisar-moe`, `avaliar-contexto`, `avaliar` (o `evaluate.py`) e `amostras` | |
| `evaluate.py` | BPB de um arquivo de texto (entregável), atalho para `atividade1.cli.avaliar` | |
| `scripts/rodadas_curtas.sh` | as 6 rodadas curtas de 200 passos das otimizações | |
| `docs/AMOSTRAS.md` | amostras dos 3 prompts fixos para cada modelo | |
| `tests/` | testes do dataset, dataloader, modelo, checkpoint, otimizações, Apêndice D, MoE, RoPE, `evaluate.py` e amostras (`pytest`) | |
| `docs/OPTIMIZATIONS_EXPLAINED.md` | explicação das otimizações (QKV unificado, FlashAttention, precisão mista, AdamW fused, `torch.compile`) | |

O modelo e o loop de treino foram copiados do pacote `llms_from_scratch` (Apache 2.0, Sebastian Raschka) para dentro do projeto, para que as modificações da atividade possam ser feitas direto no código.

## Próximos passos (do enunciado)

- [x] **Loop de treino** do cap. 5 com as melhorias do Apêndice D: warmup linear, cosine decay e gradient clipping (`--agenda`, `--max-norma-grad`). O weight decay fica em todos os parâmetros, como no livro.
- [x] Orçamento de **1 época** (`len(train_loader)` passos), avaliando a loss de validação a cada ~10% do treino.
- [x] **Checkpoint** a cada N passos e retomada (`--checkpoint-every`, `--retomar`).
- [x] Registrar loss, tokens/s e memória de pico (`historico.json` de cada treino).
- [x] Uma pasta por treino (`artifacts/<nome>`) e inferência (`atividade1-inferir`).
- [ ] Graduação: decodificação (temperatura, top-k, top-p) e a modificação do menu.
- [x] Pós, treino 1: precisão mista fp16 + GradScaler, FlashAttention (SDPA), AdamW fused e `torch.compile`, com tokens/s e memória antes e depois.
- [x] Pós, treinos 2 e 3: os dois MoE implementados e testados (`--feed-forward moe-ativos` / `moe-totais`) e a análise dos especialistas (`atividade1-analisar-moe`). Treinos completos em `moe_ativos` e `moe_totais` (ver Resultados).
- [x] Pós, treino 4: RoPE (`--posicao rope`), treino completo em `rope` e o teste de extrapolação (`atividade1-avaliar-contexto`, janelas de 256, 512 e 1024; ver Resultados).
- [x] Amostras para os 3 prompts fixos (`atividade1-amostras`, `docs/AMOSTRAS.md`).
- [x] `evaluate.py` (texto → BPB) e SHA-256 dos checkpoints finais (seção Entrega).
- [x] Logs versionados: `historico.json`, `treino.log` e as análises de cada treino em `artifacts/<treino>/`.
- [ ] BPB no teste, quando for liberado: `python evaluate.py teste.txt --modelo vanilla-sem-opt vanilla-opt moe_ativos moe_totais rope`.
