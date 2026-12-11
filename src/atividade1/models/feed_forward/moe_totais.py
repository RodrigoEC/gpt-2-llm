"""MoE com os mesmos parâmetros **totais** que o FFN denso (treino 3).

A dimensão oculta 4d do FFN denso é dividida entre os E especialistas: cada um tem 4d / E. O
total de parâmetros da camada fica igual ao do denso (mais o roteador), mas cada token só usa
`top_k` deles, ou seja, top_k / E do FFN.

Com a configuração base (d = 256, 8 especialistas, top-2): especialistas de 128, ~527 mil
parâmetros no total e ~132 mil ativos, por bloco.
"""

from .moe import MoEFeedForward


class MoEMesmosTotais(MoEFeedForward):
    @staticmethod
    def dim_oculta_para(cfg, num_experts, top_k):
        return 4 * cfg["emb_dim"] // num_experts

    def __init__(self, cfg, num_experts=8, top_k=2, fator_capacidade=1.25):
        super().__init__(cfg, num_experts, top_k,
                         dim_oculta=self.dim_oculta_para(cfg, num_experts, top_k),
                         fator_capacidade=fator_capacidade)
