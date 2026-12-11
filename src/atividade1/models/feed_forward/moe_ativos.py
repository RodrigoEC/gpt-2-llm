"""MoE com os mesmos parâmetros **ativos** por token que o FFN denso (treino 2).

O FFN denso tem dimensão oculta 4d. Cada token passa por `top_k` especialistas, então cada um
tem dimensão oculta 4d / top_k: a soma das partes ativas é igual ao FFN denso (mesmo custo por
token), mas o total de parâmetros da camada cresce E / top_k vezes.

Com a configuração base (d = 256, 8 especialistas, top-2): especialistas de 512, ~526 mil
parâmetros ativos e ~2,1 milhões no total, por bloco.
"""

from .moe import MoEFeedForward


class MoEMesmosAtivos(MoEFeedForward):
    @staticmethod
    def dim_oculta_para(cfg, num_experts, top_k):
        return 4 * cfg["emb_dim"] // top_k

    def __init__(self, cfg, num_experts=8, top_k=2, fator_capacidade=1.25):
        super().__init__(cfg, num_experts, top_k,
                         dim_oculta=self.dim_oculta_para(cfg, num_experts, top_k),
                         fator_capacidade=fator_capacidade)
