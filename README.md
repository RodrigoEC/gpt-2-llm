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
atividade1-inferir --modelo vanilla-sem-opt --contexto "A educação no Brasil" --max-new-tokens 30
atividade1-inferir --modelo artifacts/vanilla-sem-opt/checkpoint.pt  # também aceita um .pt (até um checkpoint de treino em andamento)
```

A geração é *greedy* (sempre o token mais provável), igual à amostra impressa no fim do treino: o mesmo modelo e o mesmo contexto dão sempre o mesmo texto, e é comum ela entrar em repetições. Uma amostra só não serve para comparar modelos; para isso use a loss de validação e o BPB.

Sem instalar, o mesmo funciona com `python -m atividade1.cli.<comando>` e `PYTHONPATH=src`.

Opções comuns: `--data-dir` (padrão `corpus`), `--work-dir` (padrão `artifacts`), `--device` (`auto`, `cuda`, `mps` ou `cpu`). No treino: `--epochs`, `--batch-size`, `--lr`, `--eval-freq`, `--eval-iter`, `--checkpoint-every`, `--retomar` e `--max-steps` (para testes rápidos). Na inferência: `--modelo`, `--contexto` e `--max-new-tokens`. Veja `--help` de cada comando.

Por padrão o treino avalia a cada 167 passos (`--eval-freq 167`), ~10% da época de 1.675 passos: o passo 0 e mais 10 avaliações, a última no passo 1670. No Mac, `caffeinate -i` impede que o computador durma durante o treino:

```bash
caffeinate -i atividade1-treinar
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

`--agenda constante --max-norma-grad 0` reproduz os treinos feitos antes do Apêndice D. O lr de cada avaliação vai para o campo `lrs` do `historico.json` e aparece na linha impressa. Como o lr depende só do passo, a retomada continua no mesmo ponto da curva; a curva e o clipping são lidos do checkpoint (checkpoints de antes do Apêndice D retomam com lr constante e sem clipping).

### Uma pasta por treino

Cada `atividade1-treinar` novo cria a sua pasta em `artifacts/`: com `--nome moe_ativos`, a pasta `artifacts/moe_ativos`; sem `--nome`, a próxima numerada (`model-01`, `model-02`, ...). Um treino nunca sobrescreve outro (se o nome já existe, o comando para). Qualquer pasta com `checkpoint.pt`, `historico.json` ou `modelo.pt` conta como treino, então dá para renomear pastas; sem `--modelo`/`--retomar TREINO`, os comandos usam o treino modificado mais recentemente. Os ids pré-tokenizados (`train_ids.npy`, `val_ids.npy`) ficam em `artifacts/`, compartilhados por todos os treinos.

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

`--vanilla` parte de tudo desligado (atenção ingênua do livro, fp32, AdamW comum, sem compile), que é o treino de `vanilla-sem-opt`. As flags acima ainda ligam uma de cada vez, para medir cada ganho separadamente:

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

### Checkpoints e retomada

Durante o treino, `checkpoint.pt` é salvo na pasta do treino **a cada 200 passos** (`--checkpoint-every N`; `0` desliga), ao fim de cada época e ao parar por `--max-steps`. Ele guarda tudo o que é preciso para continuar: pesos, estado do AdamW, passo, época, lote dentro da época, histórico de losses, tempo de treino e o estado dos geradores aleatórios. Cada checkpoint substitui o anterior, e a gravação é atômica (arquivo temporário + renomear), então uma interrupção no meio não corrompe o último checkpoint.

Para continuar um treino interrompido:

```bash
atividade1-treinar --retomar                       # o treino mais recente (maior model-NN)
atividade1-treinar --retomar vanilla-sem-opt              # um treino específico
atividade1-treinar --retomar caminho/checkpoint.pt # ou um arquivo direto
```

A retomada continua gravando na pasta do próprio treino (não cria uma nova). Use os mesmos argumentos do treino original (`--batch-size` é conferido). Como cada época tem uma semente própria (`123 + época`), a retomada recria a ordem dos lotes e pula os que já foram usados; o resultado é o mesmo de um treino sem interrupção (conferido em `tests/test_retomada.py`).

## Resultados

> **Treinos-piloto.** Os treinos desta seção foram feitos antes do Apêndice D, com lr constante (4e-4) e sem gradient clipping. A comparação final precisa refazer todos com o mesmo loop (warmup + cosine decay + clipping, o padrão atual).

Modelo base (`BasicModel`, 11,4M parâmetros), 1 época (1.675 passos, 27,4M tokens), batch 64, contexto 256, AdamW lr 4e-4 constante. `vanilla-sem-opt` é o treino do livro, sem otimizações (`--vanilla`); `vanilla-opt` é o mesmo treino com as quatro otimizações (o padrão atual). `vanilla-sem-opt` é a referência para comparar as modificações.

| Treino | Dispositivo | Val loss | BPB (val inteira) | Tokens/s | Pico de memória | Tempo |
|---|---|---|---|---|---|---|
| `vanilla-sem-opt` | Apple M4 (MPS) | 4,965 (passo 1512) | 1,387 | 9.340 | 4,07 GB | 51 min |
| `vanilla-opt` (otimizado) | Apple M4 (MPS) | 4,911 (passo 1670) | 1,387 | 15.088 | 2,74 GB | 32 min |
| `moe_ativos` (MoE, mesmos ativos) | Apple M4 (MPS) | **4,810** (passo 1670) | **1,358** | 8.616* | 3,21 GB | 56 min* |
| `moe_totais` (MoE, mesmos totais) | Apple M4 (MPS) | 5,000 (passo 1670) | 1,417 | 16.205 | 2,72 GB | 30 min |

\* Vazão de `moe_ativos` contaminada: oscilou entre 6.600 e 12.900 tok/s entre avaliações, enquanto as outras execuções ficaram estáveis. A vazão comparável do MoE está nas rodadas curtas da seção abaixo.

O BPB foi calculado depois do treino, com `bits_por_byte` sobre os 97 lotes de validação. No mesmo ponto do treino as duas execuções empatam: no passo 1503, `vanilla-opt` tinha val loss 4,973, contra 4,965 de `vanilla-sem-opt` no passo 1512 (`vanilla-sem-opt` avaliava a cada 168 passos, por isso não tem o passo 1670). Em uma T4 (Colab), o mesmo treino terminou com val loss 4,900 no passo 1670; a diferença vem da ordem das contas e do dropout em cada GPU, não do código.

As otimizações deram **+62% de tokens/s, −33% de memória de pico e −38% de tempo** (51 → 32 min) com o mesmo BPB (1,3866 vs. 1,3871): mudaram a velocidade, não o que o modelo aprendeu. Os números da época inteira confirmam os das rodadas curtas de 200 passos (tabela abaixo).

Para comparar uma otimização com esta linha: tokens/s deve subir e memória de pico cair, com val loss e BPB praticamente iguais para o mesmo número de tokens. A explicação de cada otimização está em [`docs/OPTIMIZATIONS_EXPLAINED.md`](docs/OPTIMIZATIONS_EXPLAINED.md).

### Mixture of Experts: treinos 2 e 3 (Apple M4, MPS)

Mesmo orçamento (1 época, 27,4M tokens), mesma semente, mesmas otimizações e mesmo lr de `vanilla-opt`, que é a linha de comparação. MoE com 8 especialistas, top-2, α = 0,01 e capacidade 1,25.

| Treino | Parâmetros totais | Ativos por token | Val loss final | BPB (val inteira) |
|---|---|---|---|---|
| `vanilla-opt` denso | 11.414.016 | 11.414.016 | 4,911 | 1,387 |
| `moe_ativos` MoE, mesmos ativos | 17.733.120 | 11.423.232 | **4,810** (−0,10) | **1,358** (−2,1%) |
| `moe_totais` MoE, mesmos totais | 11.429.376 | 9.847.296 | 5,000 (+0,09) | 1,417 (+2,2%) |

Val loss ao longo do treino (a cada 167 passos):

| Passo | 167 | 334 | 501 | 668 | 835 | 1002 | 1169 | 1336 | 1503 | 1670 |
|---|---|---|---|---|---|---|---|---|---|---|
| `vanilla-opt` denso | 6,625 | 6,146 | 5,858 | 5,665 | 5,493 | 5,335 | 5,189 | 5,073 | 4,973 | 4,911 |
| `moe_ativos` mesmos ativos | 6,581 | 6,092 | 5,802 | 5,596 | 5,414 | 5,244 | 5,100 | 4,979 | 4,876 | 4,810 |
| `moe_totais` mesmos totais | 6,724 | 6,254 | 5,958 | 5,756 | 5,587 | 5,437 | 5,308 | 5,183 | 5,082 | 5,000 |

Leitura (uma rodada por configuração):

- **Mesmos ativos (treino 2): melhor que o denso em todas as avaliações**, com a diferença crescendo de 0,04 para 0,10. Com o mesmo custo por token, 6,3M parâmetros a mais nos FFNs viram capacidade útil. A curva inteira apoia a diferença, não só o número final.
- **Mesmos totais (treino 3): pior que o denso em todas as avaliações**, por cerca de 0,1. Cada token usa só 1/4 do FFN, e especializar não compensa a perda de computação por token nesta escala. Em troca, tem praticamente a mesma vazão do denso (ver abaixo).
- **Sem colapso nos dois:** a maior carga ficou entre 14% e 18% e a menor entre 8,6% e 11% (uniforme = 12,5%), do início ao fim. As escolhas descartadas pela capacidade ficaram em 0–0,4% depois dos primeiros 300 passos.
- **Limitação da escala:** os FFNs são só ~18% dos parâmetros do modelo denso (embeddings e cabeça de saída somam 8,2M de 11,4M), então o MoE mexe numa parte pequena do modelo.

**Vazão e memória** (rodadas curtas de 200 passos, `--max-steps 200 --checkpoint-every 0 --eval-freq 100`, duas rodadas em sequência com a ordem invertida):

| FFN | Tokens/s, rodada 1 | Tokens/s, rodada 2 | vs. denso (mesma rodada) | Pico de memória | Val loss (passo 100) |
|---|---|---|---|---|---|
| denso | 15.641 | 13.973 | — | 2,74 GB | 7,011 |
| `moe-ativos` | 13.694 | 12.316 | −12% e −12% | 3,21 GB | 6,940 |
| `moe-totais` | 6.698† | 13.804 | −1% (rodada 2) | 2,72 GB | 7,094 |

A vazão absoluta varia ~10% entre rodadas no Mac (o mesmo denso deu 15.641 e 13.973), então a comparação vale dentro de cada rodada. † Na rodada 1, `moe-totais` foi a última e caiu de 8.955 para ~4.400 tok/s na segunda metade. Na rodada 2, rodando primeiro, deu 13.804, e no treino completo manteve 16.205 estáveis. O valor da rodada 1 foi descartado como interferência. As losses são idênticas entre as rodadas, então o treino é determinístico e só o tempo variou.

- **`moe-ativos` é ~12% mais lento que o denso**, com o mesmo número de parâmetros ativos, nas duas rodadas. A diferença é o custo do despacho: roteador, posição de cada escolha na fila do especialista (`cumsum` sobre um one-hot), `index_add` para montar a entrada de cada especialista, a folga de 25% da capacidade (cada especialista processa até 1,25× a carga média) e a coleta das saídas. A memória sobe 0,47 GB: os pesos e os estados do AdamW de 6,3M parâmetros a mais, mais os buffers do despacho.
- **`moe-totais` tem praticamente a vazão do denso** (−1% na rodada 2; +7% no treino completo). Ele faz 1/4 das contas do FFN, mas o FFN é uma parte pequena do passo: a cabeça de saída (256 × 16.000) e a atenção dominam. A economia nas contas quase empata com o custo do despacho.

**Especialização** (`atividade1-analisar-moe` na validação inteira, 1,57M tokens; JSON completo em `artifacts/moe_{ativos,totais}/analise_moe.json`):

- **Por tipo de token, a especialização cresce com a profundidade.** Na camada 0 ela quase só aparece na pontuação (40% num especialista). Na última camada de `moe_ativos`:
  - um especialista recebe 46% dos números e 36% das citações; seus tokens típicos são `al`, `et`, `.,`, dígitos e iniciais, ou seja, as citações "(SILVA et al., 2019)";
  - outro recebe 32% das palavras funcionais, com `de`, `a`, `o`, `da`, `do`, `em`;
  - outro recebe substantivos de conteúdo: `processo`, `desenvolvimento`, `produção`, `análise`.

  `moe_totais` mostra o mesmo padrão: na última camada, 48% dos números e 38% das citações vão para um especialista.
- **Por área (`sigla_centro`), quase não há especialização:** a distribuição de cada centro se afasta no máximo 5 pontos percentuais da uniforme, em qualquer camada. Os especialistas se dividem por função sintática e tipo de token, não por assunto. É o mesmo padrão relatado nos estudos de roteamento de MoE, como ST-MoE (Zoph et al., 2022) e Mixtral (Jiang et al., 2024).

### Otimizações: antes e depois (Apple M4, MPS)

Rodadas curtas de 200 passos (`--max-steps 200 --checkpoint-every 0 --eval-freq 100`), mesma semente, cada uma em uma pasta própria. Tokens/s é a vazão média sem o 1º passo (onde ficam o início dos workers e a compilação).

| Configuração | Tokens/s | vs. vanilla | Pico de memória | Val loss (passo 100) |
|---|---|---|---|---|
| `--vanilla` | 9.351 | — | 4,07 GB | 7,011 |
| `--vanilla --atencao flash` | 9.124 | −2% | 4,07 GB | 7,011 |
| `… --precisao fp16` | 9.436 | +1% | 4,16 GB | 7,011 |
| `… --adamw-fused` | 9.769 | +4% | 4,16 GB | 7,011 |
| todas (padrão) | **15.435** | **+65%** | **2,74 GB** | 7,011 |
| `--vanilla --compile` (só compile) | 13.416 | +43% | 2,93 GB | 7,011 |

Leitura (uma rodada por configuração, então diferenças de poucos % são ruído):

- **`torch.compile` é quase todo o ganho no Mac**, em vazão e em memória: ele junta operações em kernels maiores (LayerNorm, GELU, softmax, cross-entropy) e deixa de guardar os tensores intermediários entre elas.
- **SDPA sozinho não muda nada aqui**: no MPS não há o kernel FlashAttention da CUDA, e com contexto 256 a matriz T × T é pequena perto do resto. A conta é a mesma da atenção do livro (as losses batem; ver `tests/test_otimizacoes.py`).
- **fp16 quase não ajuda no MPS** (não há Tensor Cores como na T4), e o pico de memória até sobe um pouco: a maior coisa na memória são os logits (64 × 256 × 16.000 ≈ 1 GB em fp32), e a cross-entropy volta a calcular em fp32 dentro do autocast.
- **AdamW fused**: ganho pequeno; com 11M de parâmetros em poucas dezenas de tensores, o otimizador é uma parte pequena do passo.
- As losses são iguais em todas as configurações: as otimizações mudam a velocidade, não o que o modelo aprende.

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
| `src/atividade1/models/utils.py` | `generate_text_simple`, `contar_parametros`, `contar_parametros_ativos`, `detectar_atencao` e `detectar_feed_forward` (servem para qualquer modelo) | 7 |
| `src/atividade1/training.py` | `ModelTrainer` (loop do cap. 5 + Apêndice D, checkpoint e retomada) e funções de loss do livro | 7, 8 |
| `src/atividade1/agenda.py` | `AgendaLR`: warmup linear + cosine decay do learning rate (Apêndice D) | |
| `src/atividade1/checkpoint.py` | `salvar_checkpoint`, `carregar_checkpoint` | 8 |
| `src/atividade1/metrics.py` | bits por byte | 9 |
| `src/atividade1/runs.py` | uma pasta por treino, com nome (`--nome`) ou numerada (`model-01`, ...) | |
| `src/atividade1/cli/` | comandos `pretokenizar`, `conferir`, `treinar`, `inferir`, `analisar-moe` | |
| `tests/` | testes do dataset, dataloader, modelo, checkpoint, otimizações, Apêndice D e MoE (`pytest`) | |
| `docs/OPTIMIZATIONS_EXPLAINED.md` | explicação das otimizações (QKV unificado, FlashAttention, precisão mista, AdamW fused, `torch.compile`) | |

O modelo e o loop de treino foram copiados do pacote `llms_from_scratch` (Apache 2.0, Sebastian Raschka) para dentro do projeto, para que as modificações da atividade possam ser feitas direto no código.

## Próximos passos (do enunciado)

- [x] **Loop de treino** do cap. 5 com as melhorias do Apêndice D: warmup linear, cosine decay e gradient clipping (`--agenda`, `--max-norma-grad`). O weight decay fica em todos os parâmetros, como no livro.
- [x] Orçamento de **1 época** (`len(train_loader)` passos), avaliando a loss de validação a cada ~10% do treino.
- [ ] Refazer os treinos 1, 2 e 3 com o loop do Apêndice D (os atuais são pilotos com lr constante).
- [x] **Checkpoint** a cada N passos e retomada (`--checkpoint-every`, `--retomar`).
- [x] Registrar loss, tokens/s e memória de pico (`historico.json` de cada treino).
- [x] Uma pasta por treino (`artifacts/model-NN`) e inferência (`atividade1-inferir`).
- [ ] Graduação: decodificação (temperatura, top-k, top-p) e a modificação do menu.
- [x] Pós, treino 1: precisão mista fp16 + GradScaler, FlashAttention (SDPA), AdamW fused e `torch.compile`, com tokens/s e memória antes e depois.
- [x] Pós, treinos 2 e 3: os dois MoE implementados e testados (`--feed-forward moe-ativos` / `moe-totais`) e a análise dos especialistas (`atividade1-analisar-moe`). Treinos completos em `moe_ativos` e `moe_totais` (ver Resultados).
- [ ] Pós, treino 4: a modificação à escolha.
