"""Camada Mixture of Experts (MoE) com roteamento top-k e loss de balanceamento de carga.

É a peça comum às duas variações da atividade, que só mudam o tamanho de cada especialista:

- `moe_ativos.py` (treino 2): mesmos parâmetros **ativos** por token que o FFN denso.
- `moe_totais.py` (treino 3): mesmos parâmetros **totais** que o FFN denso.

Como funciona, para cada token x (dimensão d):

1. Roteador: `p = softmax(x · W_r)`, uma probabilidade para cada um dos E especialistas.
2. Escolhe os `top_k` especialistas de maior p e renormaliza os seus pesos para somarem 1
   (como no Mixtral e no Qwen3 com `norm_topk_prob`).
3. Saída: `y = Σ g_i · E_i(x)` sobre os escolhidos. Os outros especialistas não rodam.

Cada especialista é o `FeedForward` do livro (Linear → GELU → Linear), só que com dimensão
oculta menor. Assim a única mudança em relação ao vanilla é a troca do FFN pelo MoE.

**Loss de balanceamento** (Switch Transformer, Fedus et al., 2021, eq. 4):
`L_aux = E · Σ_i f_i · P_i`, onde `f_i` é a fração das escolhas que foram para o especialista i
(contagem, sem gradiente) e `P_i` é a probabilidade média que o roteador deu a i (com gradiente).
Vale 1 quando a carga é uniforme e cresce quando poucos especialistas recebem quase tudo.
O treinador soma `coef · L_aux` (coef ≈ 0,01) à cross-entropy.

**Capacidade** (Switch Transformer / GShard): no treino, cada especialista processa no máximo
`C = ceil(fator_capacidade · N · top_k / E)` tokens de um lote de N tokens. Os excedentes são
descartados nesse especialista (a conexão residual do bloco os passa adiante sem mudança).
Com C fixo, todos os tensores têm forma fixa: os especialistas rodam juntos num `bmm` e o
`torch.compile` não precisa recompilar a cada lote. Na avaliação e na geração nenhum token é
descartado (C = N).

O roteador roda em fp32 mesmo dentro do autocast ("selective precision" do Switch Transformer):
em fp16, os logits do softmax podem estourar e desestabilizar o roteamento.

Referências: Shazeer et al. (2017), "Outrageously Large Neural Networks"; Fedus et al. (2021),
"Switch Transformers"; `ch04/07_moe` e `ch05/11_qwen3` de rasbt/LLMs-from-scratch.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .feed_forward import GELU


class MoEFeedForward(nn.Module):
    """MoE genérico: `num_experts` especialistas GELU de dimensão oculta `dim_oculta`.

    `forward(x)` devolve `(y, info)`. `info` traz o que o treino e a análise precisam:
    `aux` (a L_aux deste bloco), `contagem` (escolhas por especialista neste lote, antes do
    descarte), `descartados` (escolhas que passaram da capacidade) e `escolhas` (os índices
    dos especialistas escolhidos por token, forma (b, T, top_k)).
    """

    moe = True

    def __init__(self, cfg, num_experts=8, top_k=2, dim_oculta=None, fator_capacidade=1.25):
        super().__init__()
        d = cfg["emb_dim"]
        h = dim_oculta or 4 * d
        if not 1 <= top_k <= num_experts:
            raise ValueError(f"top_k ({top_k}) precisa estar entre 1 e num_experts ({num_experts})")
        self.emb_dim, self.dim_oculta = d, h
        self.num_experts, self.top_k = num_experts, top_k
        self.fator_capacidade = fator_capacidade
        # top_k vai no state_dict para que um modelo.pt diga sozinho como foi treinado
        self.register_buffer("k", torch.tensor(top_k), persistent=True)

        self.router = nn.Linear(d, num_experts, bias=False)
        # Pesos dos E especialistas empilhados: (E, d, h) e (E, h, d), para rodar todos num bmm
        self.w1 = nn.Parameter(torch.empty(num_experts, d, h))
        self.b1 = nn.Parameter(torch.empty(num_experts, h))
        self.w2 = nn.Parameter(torch.empty(num_experts, h, d))
        self.b2 = nn.Parameter(torch.empty(num_experts, d))
        self.gelu = GELU()
        self._inicializar()

    def _inicializar(self):
        """Mesma inicialização de um nn.Linear, especialista por especialista."""
        for peso, vies, fan_in in ((self.w1, self.b1, self.emb_dim), (self.w2, self.b2, self.dim_oculta)):
            limite = 1 / math.sqrt(fan_in)
            nn.init.uniform_(peso, -limite, limite)
            nn.init.uniform_(vies, -limite, limite)

    def params_por_especialista(self):
        d, h = self.emb_dim, self.dim_oculta
        return d * h + h + h * d + d

    def capacidade(self, n_tokens):
        if not self.training or self.fator_capacidade is None or self.fator_capacidade <= 0:
            return n_tokens  # sem descarte: um especialista pode receber todos os tokens
        return min(n_tokens, math.ceil(self.fator_capacidade * n_tokens * self.top_k / self.num_experts))

    def forward(self, x):
        """Uma passada pela camada: rotear, medir o balanceamento, enfileirar, cozinhar e combinar."""
        b, t, d = x.shape
        x_flat = x.reshape(b * t, d)    # as frases viram uma fila única de n = b·t tokens

        probs, pesos, escolhas = self._rotear(x_flat)
        aux, contagem = self._loss_balanceamento(probs, escolhas)
        slot, mantida, cap = self._enfileirar(escolhas)
        saida = self._processar_especialistas(x_flat, slot, cap)
        y = self._combinar(saida, slot, pesos, mantida)

        info = {"aux": aux, "contagem": contagem.detach(),
                "descartados": (~mantida).sum().detach(),
                "escolhas": escolhas.view(b, t, self.top_k).detach()}
        return y.view(b, t, d), info

    # ----- etapas do forward ---------------------------------------------------

    def _rotear(self, x_flat):
        """1. O roteador dá uma probabilidade por especialista e escolhe os top_k.

        Roda em fp32 mesmo dentro do autocast. Devolve `probs` (n, E), e os `pesos` (n, k)
        renormalizados para somar 1 e os índices `escolhas` (n, k) dos especialistas escolhidos.
        """
        with torch.autocast(device_type=x_flat.device.type, enabled=False):
            logits = F.linear(x_flat.float(), self.router.weight.float())
            probs = torch.softmax(logits, dim=-1)
        pesos, escolhas = torch.topk(probs, self.top_k, dim=-1)
        pesos = pesos / pesos.sum(dim=-1, keepdim=True)
        return probs, pesos, escolhas

    def _loss_balanceamento(self, probs, escolhas):
        """2. L_aux = E · Σ_i f_i · P_i (Switch Transformer). Vale 1 com carga uniforme.

        `f` é a fração das escolhas que foi para cada especialista (contagem, sem gradiente) e
        `P` a probabilidade média que o roteador deu a cada um (com gradiente).
        """
        n, k = escolhas.shape
        e = self.num_experts
        contagem = F.one_hot(escolhas, e).to(probs.dtype).sum(dim=(0, 1))   # (E,)
        f = contagem / (n * k)
        P = probs.mean(dim=0)
        return e * torch.sum(f * P), contagem

    def _enfileirar(self, escolhas):
        """3. Dá a cada escolha um lugar (`slot`) na bancada do seu especialista.

        A ordem é "1ª escolha de todos os tokens, depois a 2ª ...", então os descartes caem
        primeiro nas escolhas secundárias. Quem passa da capacidade vai para uma linha extra
        (a "lixeira", índice E · cap), que é ignorada na combinação.
        Devolve `slot` (k·n,), `mantida` (k·n,) e a capacidade `cap`.
        """
        n, k = escolhas.shape
        e = self.num_experts
        cap = self.capacidade(n)
        especialista = escolhas.transpose(0, 1).reshape(k * n)               # (k·n,)
        mascara = F.one_hot(especialista, e)                                 # (k·n, E)
        # Senha da padaria: o cumsum conta, por especialista, quantos já chegaram antes
        posicao = ((torch.cumsum(mascara, dim=0) - 1) * mascara).sum(dim=-1)
        mantida = posicao < cap
        lixo = e * cap
        slot = torch.where(mantida, especialista * cap + posicao, torch.full_like(posicao, lixo))
        return slot, mantida, cap

    def _processar_especialistas(self, x_flat, slot, cap):
        """4. Coloca cada token na bancada do seu especialista e roda os E de uma vez (bmm).

        Devolve as saídas de todas as linhas da bancada, mais uma linha de zeros no fim para a
        lixeira: forma (E · cap + 1, d).
        """
        e, d = self.num_experts, x_flat.shape[1]
        lixo = e * cap
        x_rep = x_flat.repeat(self.top_k, 1)                    # (k·n, d), na ordem de `slot`
        bancada = x_flat.new_zeros(lixo + 1, d).index_add(0, slot, x_rep)
        entrada = bancada[:lixo].view(e, cap, d)
        
        oculta = self.gelu(torch.bmm(entrada, self.w1) + self.b1.unsqueeze(1))   # (E, cap, h)
        saida = torch.bmm(oculta, self.w2) + self.b2.unsqueeze(1)          
        # (E, cap, d)
        
        return torch.cat([saida.reshape(lixo, d), saida.new_zeros(1, d)])

    def _combinar(self, saida, slot, pesos, mantida):
        """5. Busca a saída de cada escolha no seu `slot` e soma as k, ponderadas pelo roteador.

        Escolhas descartadas têm peso 0. Devolve `y` com forma (n, d).
        """
        n, k = pesos.shape
        peso_k = (pesos.transpose(0, 1).reshape(k * n) * mantida).to(saida.dtype)
        return (saida[slot] * peso_k.unsqueeze(-1)).view(k, n, -1).sum(dim=0)
