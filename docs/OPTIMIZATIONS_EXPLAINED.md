# Otimizações de velocidade de treino, explicadas

Este guia cobre as principais mudanças entre [`00_orig.py`](../LLMs-from-scratch/ch05/10_llm-training-speed/00_orig.py) e [`01_opt_single_gpu.py`](../LLMs-from-scratch/ch05/10_llm-training-speed/01_opt_single_gpu.py):

1. [Projeção QKV unificada](#1-projeção-qkv-unificada)
2. [FlashAttention via `scaled_dot_product_attention`](#2-flashattention-via-scaled_dot_product_attention)
3. [Precisão mista em fp16 com GradScaler](#3-precisão-mista-em-fp16-com-gradscaler)
4. [AdamW fused](#4-adamw-fused)
5. [`torch.compile`](#5-torchcompile)

Cada seção começa com uma explicação **como se eu tivesse 5 anos** 🧸 e depois se aprofunda, com código.

> **Uma ideia por trás de quase todas:** GPUs são muito rápidas em *fazer contas* e relativamente lentas em *mover dados* entre a memória principal, grande (HBM), e a memória no chip, minúscula e muito rápida (SRAM e registradores). A maioria dessas otimizações são formas de **mover os dados menos vezes**.

---

## 1. Projeção QKV unificada

### 🧸 Como se eu tivesse 5 anos

Você precisa de três livros da biblioteca: um vermelho, um azul e um verde.

- **Jeito antigo:** vai até a biblioteca, pega o livro vermelho, volta. Faz de novo para o azul, e de novo para o verde. São três viagens. 🚶🚶🚶
- **Jeito novo:** leva uma mochila e traz os três livros **numa viagem só**. 🎒

Os mesmos livros, menos caminhada.

### 🔬 Mais a fundo

Toda camada de atenção transforma o embedding `x` de cada token em três vetores:

- **Q (query):** "o que eu estou procurando?"
- **K (key):** "o que eu contenho?"
- **V (value):** "a informação que eu passo adiante se alguém prestar atenção em mim"

O código original usa três multiplicações de matrizes separadas:

```python
# 00_orig.py
self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
self.W_key   = nn.Linear(d_in, d_out, bias=qkv_bias)
self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

queries = self.W_query(x)
keys    = self.W_key(x)
values  = self.W_value(x)
```

A versão otimizada faz **uma** multiplicação maior e depois divide o resultado:

```python
# 01_opt_single_gpu.py
self.qkv = nn.Linear(d_in, 3 * d_out, bias=qkv_bias)

qkv = self.qkv(x)                                          # (b, T, 3*d_out)
qkv = qkv.view(b, T, 3, self.num_heads, self.head_dim)     # (b, T, 3, heads, head_dim)
qkv = qkv.permute(2, 0, 3, 1, 4)                           # (3, b, heads, T, head_dim)
queries, keys, values = qkv
```

A matemática é idêntica. Um kernel grande mantém a GPU mais ocupada do que três pequenos e lê `x` uma vez só. É um ganho modesto.

---

## 2. FlashAttention via `scaled_dot_product_attention`

### 🧸 Como se eu tivesse 5 anos

Sua lição de casa é comparar **cada criança da turma com todas as outras**. Isso dá uma **tabela gigante**, grande demais para a sua mesinha. 🪑

- **Jeito antigo:** você escreve a tabela gigante num cartaz enorme, na biblioteca no fim do corredor 📚. Aí passa o dia indo e voltando: escreve um pouco, confere, apaga, corrige... Quase todo o seu tempo vai em **caminhar**, não em pensar. 😩
- **Jeito FlashAttention:** você leva só **as fichas de algumas crianças** para a mesa de cada vez 🃏. Compara ali mesmo, anota um resumo curto ("até agora, o total é...") e devolve as fichas. Depois pega as próximas.

Você **nunca faz o cartaz gigante**. Caminha muito menos, termina mais rápido, e a resposta é exatamente a mesma. 🏃💨

| História | GPU |
|---|---|
| 🪑 mesinha | memória rápida no chip (SRAM) |
| 📚 biblioteca | memória principal, grande e lenta (HBM) |
| 🗺️ cartaz gigante | a matriz de atenção T × T |
| 🚶 caminhar | tráfego de memória |

### 🔬 Mais a fundo

#### O que a atenção calcula

```
Atenção(Q, K, V) = softmax( Q · Kᵀ / √d ) · V
```

Exemplo com a frase **"O gato sentou"** (T = 3):

**Passo 1: scores = Q · Kᵀ.** Cada query é comparada com cada key por um produto escalar. Número maior significa combinação melhor. Tokens futuros são mascarados ("–"), porque o GPT prevê a próxima palavra.

|  | O | gato | sentou |
|---|---|---|---|
| **O** | 2.0 | – | – |
| **gato** | 0.5 | 3.0 | – |
| **sentou** | 0.3 | 2.5 | 1.0 |

**Passo 2: softmax em cada linha → pesos de atenção** (cada linha soma 100%):

|  | O | gato | sentou |
|---|---|---|---|
| **O** | 100% | – | – |
| **gato** | 8% | 92% | – |
| **sentou** | 8% | 73% | 19% |

"sentou" presta atenção principalmente em "gato": *quem* sentou? O gato.

**Passo 3: saída = pesos · V.** O novo vetor de cada token é uma mistura ponderada dos vetores V:

```
novo "sentou" = 0.08·V(O) + 0.73·V(gato) + 0.19·V(sentou)
```

A lista de pesos é só um passo intermediário. O que a atenção **retorna** é um vetor novo por token (formato `T × head_dim`).

#### Por que um número só descreve uma relação?

O score é um **produto escalar**, que mede o quanto dois vetores apontam na mesma direção. Q e K vêm de matrizes aprendidas (`q = x·W_query`, `k = x·W_key`). O treino ajusta essas matrizes para que a "pergunta" de um token (Q) se alinhe com as "respostas" (K) dos tokens que ajudam a prever a próxima palavra. Cada uma das 12 cabeças tem suas próprias matrizes, então cada uma pode aprender um tipo diferente de relação (verbo → sujeito, pronome → substantivo, token anterior, ...).

#### O problema: a matriz T × T

Cada query é comparada com cada key, então a matriz de scores é **T × T**. Com as configurações deste script:

- T = 1024 → cerca de 1 milhão de scores por cabeça
- × 12 cabeças × 32 sequências → **cerca de 400 milhões de scores por camada**
- em fp16 isso dá **cerca de 0,8 GB por camada para uma cópia**, e a versão ingênua faz várias cópias (scores, depois do softmax, depois do dropout) e as guarda para a retropropagação nas 12 camadas.

O código ingênuo escreve e lê essa matriz na memória principal várias vezes:

```python
# 00_orig.py: cada linha abaixo é um kernel separado que lê e escreve um tensor T × T
attn_scores = queries @ keys.transpose(2, 3)
attn_scores.masked_fill_(mask_bool, -torch.inf)
attn_weights = torch.softmax(attn_scores / keys.shape[-1]**0.5, dim=-1)
attn_weights = self.dropout(attn_weights)
context_vec = attn_weights @ values
```

O código otimizado substitui tudo isso por **uma chamada**:

```python
# 01_opt_single_gpu.py
context_vec = nn.functional.scaled_dot_product_attention(
    queries, keys, values, attn_mask=None, dropout_p=use_dropout, is_causal=True)
```

`is_causal=True` também substitui o buffer `mask` armazenado.

#### Como o FlashAttention evita a matriz T × T

1. Divide Q, K e V em **blocos** (tiles) de linhas, com cerca de 64–128 tokens cada.
2. Para um bloco de queries, percorre os blocos de keys e values. Calcula os scores, a máscara, o softmax e o `· V` daquele bloco **dentro da memória rápida do chip**.
3. Soma o resultado em **valores acumulados** e **descarta** os scores do bloco.
4. No final, divide uma vez só.

Isso funciona porque softmax seguido de multiplicação por V é feito de **somas**, e uma soma pode ser montada um pedaço de cada vez:

```
saída = Σⱼ exp(sⱼ) · Vⱼ  /  Σⱼ exp(sⱼ)
```

Para cada query, ele guarda três valores acumulados:

- **m**: o maior score visto até agora (evita que o `exp` estoure)
- **ℓ**: a soma acumulada de `exp(score − m)` (o denominador do softmax)
- **O**: a soma acumulada de `exp(score − m) · V` (a saída antes da divisão)

Quando um bloco traz um máximo maior, os ℓ e O antigos são reescalados por `exp(m_antigo − m_novo)`, para tudo ficar na mesma escala. Todo score *é* calculado, mas só existe um bloco deles de cada vez.

Aqui está uma versão pequena e executável desse "softmax online", conferida contra a atenção normal:

```python
import torch

torch.manual_seed(0)
T, d, bloco = 8, 4, 2
q = torch.randn(d)        # uma query
K = torch.randn(T, d)     # todas as keys
V = torch.randn(T, d)     # todos os values

# Referência: monta todos os T scores de uma vez
scores = K @ q / d**0.5
referencia = torch.softmax(scores, dim=0) @ V

# Estilo FlashAttention: um bloco de keys por vez
m = torch.tensor(float("-inf"))   # máximo acumulado
l = torch.tensor(0.0)             # soma acumulada dos exp
O = torch.zeros(d)                # soma ponderada acumulada de V

for inicio in range(0, T, bloco):
    Kb, Vb = K[inicio:inicio + bloco], V[inicio:inicio + bloco]
    s = Kb @ q / d**0.5                 # scores SÓ deste bloco
    m_novo = torch.maximum(m, s.max())
    escala = torch.exp(m - m_novo)      # reescala os totais antigos se o máximo mudou
    p = torch.exp(s - m_novo)
    l = l * escala + p.sum()
    O = O * escala + p @ Vb
    m = m_novo                          # s e p são descartados aqui

flash = O / l
print(torch.allclose(referencia, flash, atol=1e-6))  # True
```

**Retropropagação:** o FlashAttention também não guarda a matriz para o backward. Ele salva só `m` e `ℓ` de cada linha e **recalcula** os scores bloco a bloco. São mais contas, mas GPUs são rápidas em contas e lentas em mover dados, então recalcular acaba sendo mais rápido.

**Resultado:** exatamente a mesma saída (não é uma aproximação), memória que cresce com **T em vez de T²**, e muito mais velocidade.

#### Observações

- `scaled_dot_product_attention` escolhe o backend automaticamente. O kernel **FlashAttention** de verdade precisa de uma GPU Ampere ou mais nova (sm_80+). Numa **T4** (sm_75), ele usa o backend **memory-efficient**, que também é fundido e também não guarda a matriz T × T.
- Esses backends fundidos precisam de entradas em fp16 ou bf16. Com entradas em fp32, o PyTorch cai num caminho mais lento.
- Como os pesos nunca são retornados, ferramentas de visualização de atenção precisam do caminho ingênuo para obter a matriz completa.

---

## 3. Precisão mista em fp16 com GradScaler

> ⚠️ O `01_opt_single_gpu.py` converte o modelo inteiro para **bfloat16** (`model.to(device).to(torch.bfloat16)`), o que pressupõe uma GPU Ampere ou mais nova. A **T4 não tem suporte nativo a bf16**, então numa T4 use **autocast em fp16 com GradScaler**, como descrito aqui.

### 🧸 Como se eu tivesse 5 anos

Você está fazendo a lição de matemática. ✏️

- Escrever cada número com **um monte de casas decimais** é lento. Usar **números curtos** é muito mais rápido! 🏎️
- Mas números curtos têm um problema: **números muito, muito pequenos viram zero.** 0,00000003 vira só "0", e essa informação se perde. 😢

Então usamos dois truques:

1. **Caderno a caneta, rascunho a lápis.** 📓✏️ Os números importantes (os pesos do modelo) ficam no caderno caprichado, com muitas casas decimais. As contas rápidas de rascunho são feitas com números curtos.
2. **Uma lupa.** 🔍 Antes de fazer o rascunho, multiplica tudo por um **número enorme**, para que os números pequenininhos fiquem grandes o bastante para aparecer. Quando terminar, divide pelo mesmo número para voltar ao tamanho certo. Se alguma coisa ficar *grande demais* e estourar, você joga aquela folha fora, usa uma lupa mais fraca e tenta de novo.

A lupa é o **GradScaler**.

### 🔬 Mais a fundo

#### Os formatos de número

| Formato | Bits | Faixa | Precisão | Observações |
|---|---|---|---|---|
| fp32 | 32 | ~1e-38 … 3e38 | ~7 dígitos | o padrão; lento nos tensor cores |
| fp16 | 16 | ~6e-5 … 65504 (normais) | ~3 dígitos | rápido nos tensor cores da T4; **faixa estreita** |
| bf16 | 16 | igual ao fp32 | ~2 dígitos | faixa larga, dispensa o scaler; **Ampere+** |

Metade dos bits significa **metade da memória e da banda** e multiplicações de matrizes muito mais rápidas nos tensor cores. A faixa estreita do fp16 causa dois problemas:

- **Underflow:** gradientes pequenos (por exemplo 1e-8) viram **0**, e esses pesos param de aprender.
- **Overflow:** valores acima de 65504 viram **inf**.

#### Precisão "mista": autocast

Com `torch.autocast`:

- Os **pesos continuam em fp32**. Eles são a "cópia mestre", o caderno.
- Dentro do bloco de autocast, as operações que se beneficiam do fp16 (multiplicações de matrizes, atenção) rodam em **fp16**.
- As operações que precisam de precisão (softmax, LayerNorm, a loss, somas) ficam automaticamente em **fp32**.

#### GradScaler

1. **Escala:** multiplica a loss por um fator grande S (começando em 2¹⁶ = 65536) antes do `backward()`. Pela regra da cadeia, **todo gradiente também é multiplicado por S**, o que tira os gradientes pequenos da zona de underflow.
2. **Desescala:** antes do passo do otimizador, divide os gradientes por S, de volta ao tamanho real.
3. **Confere:** se algum gradiente for `inf` ou `NaN`, **pula esse passo** e divide S por 2.
4. **Aumenta:** depois de uma sequência longa de passos (2000 por padrão) sem overflow, dobra S.

A escala acaba ficando perto do maior valor que não estoura.

#### Código: um passo de treino numa T4

```python
scaler = torch.amp.GradScaler("cuda")

model = GPTModel(cfg).to(device)          # pesos continuam em fp32: sem .to(torch.float16)
model = torch.compile(model)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.1, fused=True)

for inp, tgt in train_loader:
    inp, tgt = inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(inp)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), tgt.flatten())

    scaler.scale(loss).backward()   # 1. backward com a loss escalada
    scaler.step(optimizer)          # 2–3. desescala e pula o passo se houver inf/NaN
    scaler.update()                 # 3–4. ajusta a escala
```

Se você fizer clipping de gradientes, desescale antes:

```python
scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)
scaler.update()
```

#### Conversão para bf16 (o script) vs fp16 AMP (T4)

| | `01_opt_single_gpu.py` (conversão para bf16) | fp16 AMP + GradScaler |
|---|---|---|
| Pesos | bf16 | cópia mestre em fp32 |
| Cálculo | bf16 | fp16 nas multiplicações, fp32 nas operações sensíveis |
| Escala da loss | não precisa (faixa larga) | **obrigatória** |
| Memória | a menor | maior (pesos e estado do otimizador em fp32) |
| Segurança numérica | as atualizações perdem precisão em bf16 | mais segura: as atualizações são feitas em fp32 |
| GPUs | Ampere+ | Volta, **Turing (T4)** e mais novas |

Numa T4 (16 GB), batch size 32 com contexto 1024 pode não caber com os pesos em fp32. Se faltar memória, use 8–16.

---

## 4. AdamW fused

### 🧸 Como se eu tivesse 5 anos

Você está **de olhos vendados num parque cheio de morrinhos**, procurando o **ponto mais baixo**, onde está o tesouro. 🏞️💎 Tudo o que dá para fazer é sentir o chão e dar um passo.

- **Jeito simples:** sente para que lado é a descida e dá um passo. Mas as pedrinhas te enganam e você fica cambaleando de um lado para o outro. 😵‍💫
- **Truque 1: um trenó** 🛷. Um trenó continua indo para o lado que já estava indo, então uma pedrinha não o faz mudar de ideia. Acabou o cambaleio!
- **Truque 2: passos espertos** 👣. Onde o chão é muito íngreme, passos pequenos e cuidadosos. Onde é quase plano, passos grandes.
- **Truque 3: um elástico** 🎈. Um elástico macio amarrado no meio do parque sempre te puxa de volta um pouquinho, para você não ir parar num lugar bobo. Ele puxa **todo mundo na mesma medida**. Esse é o **"W"**.

**Fused:** milhões de amigos estão jogando ao mesmo tempo. Em vez de a professora gritar quatro instruções separadas 📢📢📢📢, ela grita **uma vez só**, "façam tudo e deem o passo!", e todo mundo faz tudo junto 📢. Os mesmos passos, muito mais rápido.

### 🔬 Mais a fundo

#### O que um otimizador faz

A retropropagação calcula um **gradiente** para cada peso ("para que lado a loss diminui?"). O otimizador **não muda os gradientes**. Ele decide **como transformá-los em atualizações dos pesos**:

```
backprop → gradientes → [ otimizador ] → atualização dos pesos
           ("para que lado?")  ("quanto, e como?")
```

#### Do SGD ao AdamW

**Gradiente descendente simples (SGD):** `w = w − lr · g`. É ruidoso, e todos os pesos usam a mesma taxa de aprendizado.

**Momentum, m (o trenó 🛷):** uma média móvel dos gradientes suaviza o ruído.

```
m = β₁·m + (1−β₁)·g          # β₁ = 0.9
```

| Passo | g | m |
|---|---|---|
| 1 | +1.0 | 0.10 |
| 2 | +1.2 | 0.21 |
| 3 | −0.5 (ruído) | 0.14 ← quase não cai |
| 4 | +1.1 | 0.24 |

**Escala adaptativa, v (passos espertos 👣):** uma média móvel dos gradientes *ao quadrado* mede o tamanho típico dos gradientes de cada peso.

```
v = β₂·v + (1−β₂)·g²         # β₂ = 0.999
passo = m / √v
```

Pesos com gradientes grandes dão passos menores, e pesos com gradientes pequenos dão passos maiores, então cada peso tem, na prática, **sua própria taxa de aprendizado**.

**Correção de viés:** m e v começam em 0 e ficam pequenos demais no início. Dividir por `(1 − β₁ᵗ)` e `(1 − β₂ᵗ)` corrige isso. Depois de algumas centenas de passos a correção fica perto de 1.

**Weight decay desacoplado, o "W" (elástico 🎈):** puxa todos os pesos em direção a 0 para desencorajar overfitting.

- O antigo **Adam + L2** somava o decay ao gradiente, então ele também era dividido por √v. Pesos com gradientes grandes quase não sofriam decay.
- O **AdamW** aplica o decay **separadamente**, direto nos pesos, então todos os pesos encolhem na mesma proporção.

#### A atualização completa

```
m = 0.9   · m + 0.1   · g
v = 0.999 · v + 0.001 · g²
m̂ = m / (1 − 0.9ᵗ)      v̂ = v / (1 − 0.999ᵗ)
w = w − lr · ( m̂ / (√v̂ + ε)  +  weight_decay · w )
```

**Custo de memória:** dois números fp32 extras por peso. Para o GPT-2 124M, são cerca de 0,5 GB de pesos, mais 0,5 GB para m, mais 0,5 GB para v.

#### O que `fused=True` muda

```python
optimizer = torch.optim.AdamW(
    model.parameters(), lr=settings["learning_rate"],
    weight_decay=settings["weight_decay"], fused=True)
```

Os pesos do modelo estão espalhados em cerca de 150 tensores separados.

- **Sem fused:** um conjunto separado de kernels para cada passo da conta (atualizar m, atualizar v, raiz, divisão, decay, atualizar w), cada um lendo e escrevendo w, g, m e v na memória principal. São centenas de lançamentos pequenos por passo.
- **Fused:** poucos kernels leem w, g, m e v **uma vez**, fazem todas as contas nos registradores e escrevem os resultados **uma vez**.

A matemática é idêntica. Só o tráfego de memória e o custo de lançar kernels diminuem. Com GradScaler, o `scaler.step()` passa o fator de escala e a flag de overflow para dentro do kernel fundido, então a desescala e o pulo do passo acontecem lá dentro.

#### Dois tipos de "eficiente"

- **O AdamW em si → passos melhores:** a loss cai em **menos passos**, o treino fica mais estável e o modelo generaliza melhor. 🧠
- **`fused=True` → os mesmos passos, cada um mais rápido na GPU.** ⚡

---

## 5. `torch.compile`

### 🧸 Como se eu tivesse 5 anos

Você está fazendo um sanduíche 🥪, e seu ajudante só entende **uma instrução de cada vez**:

- **Jeito normal:** "Pega o pão." 🏃 (vai até a cozinha e volta) "Agora o queijo." 🏃 "Agora o presunto." 🏃 "Agora a alface." 🏃 Quanta caminhada!
- **torch.compile:** na primeira vez, o ajudante **lê a receita inteira** 📜 e pensa: *"Dá para pegar o pão, o queijo, o presunto E a alface numa viagem só!"* Ele faz um plano melhor uma vez, e daí em diante cada sanduíche leva **uma viagem**. 🎒

Ler a receita da primeira vez demora um pouquinho ⏳, mas depois disso cada sanduíche sai muito mais rápido. ⚡

### 🔬 Mais a fundo

#### O problema: modo eager

Por padrão o PyTorch roda em modo **eager**: cada linha de Python manda **um kernel** para a GPU. Veja o GELU personalizado do `00_orig.py`:

```python
0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2.0 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))
```

São cerca de **8 kernels** (`x³`, `×0.044715`, `+x`, `×√(2/π)`, `tanh`, `+1`, `×x`, `×0.5`). Cada um lê o tensor inteiro da memória principal, faz uma operação minúscula e escreve de volta. Na camada feed-forward esse tensor tem 32 × 1024 × 3072 ≈ **100 milhões de números**, lidos e escritos 8 vezes.

(O `01_opt_single_gpu.py` também troca para o `nn.GELU(approximate="tanh")` nativo, que já é um kernel só. O `torch.compile` vai além e o funde com a soma do bias, o dropout e outras operações vizinhas.)

#### O que o `torch.compile` faz

```python
model = torch.compile(model)
```

1. O **TorchDynamo** observa a primeira execução do `forward` e registra todas as operações num **grafo**, para o PyTorch enxergar a receita inteira em vez de uma linha por vez.
2. O **TorchInductor** otimiza esse grafo. Acima de tudo, ele **funde** cadeias de operações em kernels únicos:
   ```
   eager:     lê → x³ → escreve → lê → ×0.044 → escreve → ...   (×8)
   compilado: lê x uma vez → os 8 passos nos registradores → escreve uma vez
   ```
3. Ele gera kernels **Triton** especializados para os seus formatos, tipos de dados e GPU, compilados em código de máquina da GPU.
4. As chamadas seguintes pulam o despacho operação por operação do Python e rodam direto os kernels já prontos.

```
Eager:     linha Python → kernel → linha Python → kernel → ...   (muitos trabalhos pequenos)
Compilado: código Python → grafo → código GPU fundido → poucos trabalhos grandes
```

Ganho típico: treino **cerca de 1,3–2× mais rápido**, com a mesma matemática.

#### Os custos

- **Aquecimento:** o(s) primeiro(s) passo(s) podem levar **de dezenas de segundos a minutos** enquanto compila. É por isso que o script deixa o primeiro intervalo de medição fora da média de tokens/s.
- **Recompilações:** um formato de entrada novo (por exemplo um último batch menor) pode disparar outra compilação. `drop_last=True` ajuda a evitar isso.
- **Graph breaks:** código que ele não consegue rastrear (`print` dentro do `forward`, alguns truques de Python) quebra o grafo em pedaços e reduz os ganhos.
- **Wrapper:** o módulo original fica guardado em `model._orig_mod`, então salve assim:
  ```python
  torch.save(model._orig_mod.state_dict(), "model.pth")
  ```
- **Hardware:** o Triton precisa de sm_70+, então funciona na T4.

---

## Resumo

| Otimização | 🧸 Em uma linha | 🔬 O que acontece de fato |
|---|---|---|
| QKV unificada | uma viagem para três livros | 3 multiplicações de matrizes → 1 |
| FlashAttention | comparar poucas fichas na mesa, nunca fazer o cartaz gigante | atenção em blocos com máximo, soma e saída acumulados; sem matriz T × T na memória |
| fp16 + GradScaler | números curtos, um caderno caprichado e uma lupa | cálculo em fp16, pesos mestres em fp32, escala da loss contra underflow |
| AdamW fused | trenó + passos espertos + elástico, tudo de uma vez | momentum + passo por peso + decay desacoplado em poucos kernels |
| `torch.compile` | ler a receita inteira e planejar menos viagens | captura do grafo + fusão de operações em kernels Triton |

**O fio condutor:** GPUs são rápidas em contas e lentas em mover dados, então a maioria desses truques **move os dados menos vezes**, calculando o mesmo resultado.

### Especificamente numa T4

| | No `01_opt_single_gpu.py` | Numa T4 |
|---|---|---|
| Precisão | conversão total para bf16 | `autocast` em fp16 + `GradScaler`, pesos em fp32 |
| Atenção | SDPA → FlashAttention (sm_80+) | SDPA → backend memory-efficient |
| Otimizador | AdamW `fused=True` | o mesmo (funciona com o scaler) |
| Compile | `torch.compile` | o mesmo (Triton sm_70+) |
| TF32 | ativado em sm_80+ | indisponível (o script já pula) |
| Batch size | 32 | 8–16 se faltar memória |
