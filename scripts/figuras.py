"""Figuras do artigo, geradas a partir dos logs versionados em artifacts/.

Uso, na raiz do projeto: .venv/bin/python scripts/figuras.py
Saída: artigo/figuras/*.pdf (vetorial, para o LaTeX).
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARTIFACTS = "artifacts"
SAIDA = os.path.join("artigo", "figuras")

# Paleta categórica validada (ordem fixa; cada modelo mantém a sua cor em todas as figuras).
# Estilos de linha e marcadores diferentes garantem a leitura em escala de cinza.
MODELOS = [
    ("vanilla-opt", "Vanilla (denso)", "#257de0", "-", "o"),
    ("moe_ativos", "MoE-ativos", "#f47230", "--", "s"),
    ("moe_totais", "MoE-totais", "#00b894", "-.", "^"),
    ("rope", "RoPE", "#f2a600", ":", "D"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.labelcolor": "#222222",
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "pdf.fonttype": 42,  # fontes embutidas como TrueType
})


def historico(nome):
    with open(os.path.join(ARTIFACTS, nome, "historico.json"), encoding="utf-8") as f:
        return json.load(f)


def curvas_val():
    """Loss de validação ao longo do treino (avaliações a cada 10%, sem o passo 0)."""
    fig, ax = plt.subplots(figsize=(6.0, 2.0))
    for nome, rotulo, cor, estilo, marcador in MODELOS:
        h = historico(nome)
        # tokens_seen conta os tokens já treinados; cada passo treina batch × contexto tokens
        por_passo = h["args"]["batch_size"] * h["config"]["context_length"]
        passos = [round(t / por_passo) - 1 for t in h["tokens_seen"][1:]]
        perdas = h["val_losses"][1:]
        ax.plot(passos, perdas, color=cor, linestyle=estilo, linewidth=2, marker=marcador,
                markersize=4.5, label=rotulo)
    ax.set_xlabel("Passo de treino")
    ax.set_ylabel("Loss de validação")
    ax.legend(loc="upper right")
    fig.tight_layout()
    caminho = os.path.join(SAIDA, "curvas_val.pdf")
    fig.savefig(caminho)
    plt.close(fig)
    print("Figura salva em", caminho)


def analise_moe(nome):
    with open(os.path.join(ARTIFACTS, nome, "analise_moe.json"), encoding="utf-8") as f:
        return json.load(f)


def especialistas_moe():
    """(a) Maior e menor carga entre especialistas ao longo do treino; (b) especialização na
    última camada: fração dos tokens de cada categoria (e de cada centro) que vai para o
    especialista preferido dela. Com carga uniforme, as duas medidas ficariam em 1/8 = 12,5%."""
    moes = [m for m in MODELOS if m[0].startswith("moe")]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.4, 2.2),
                                     gridspec_kw={"width_ratios": [1, 1.25]})

    # (a) carga: para cada avaliação, o maior e o menor uso entre todos os especialistas e camadas
    for nome, rotulo, cor, estilo, marcador in moes:
        traj = analise_moe(nome)["trajetoria"][1:]  # sem o passo 0 (pesos aleatórios)
        passos = [t["passo"] for t in traj]
        maior = [100 * max(t["maior_carga"]) for t in traj]
        menor = [100 * min(t["menor_carga"]) for t in traj]
        ax_a.plot(passos, maior, color=cor, linestyle=estilo, linewidth=2, marker=marcador,
                  markersize=4, label=rotulo)
        ax_a.plot(passos, menor, color=cor, linestyle=estilo, linewidth=2, marker=marcador,
                  markersize=4)
    ax_a.axhline(12.5, color="#888888", linewidth=1, linestyle=":")
    ax_a.text(170, 12.9, "uniforme (12,5%)", va="bottom", ha="left", fontsize=8, color="#555555")
    ax_a.text(900, 17.4, "maior carga", ha="center", fontsize=8, color="#555555")
    ax_a.text(900, 7.0, "menor carga", ha="center", fontsize=8, color="#555555")
    ax_a.set_ylim(6, 20)
    ax_a.set_xlabel("Passo de treino")
    ax_a.set_ylabel("Carga do especialista (%)")
    ax_a.set_title("(a) Carga ao longo do treino", fontsize=10)

    # (b) especialização: categorias de token e, por último, o centro (área) mais concentrado
    rotulos = ["Funcional", "Número", "Citação", "Pontuação", "Outros", "Centro"]
    largura = 0.38
    for j, (nome, rotulo, cor, _estilo, _m) in enumerate(moes):
        a = analise_moe(nome)
        ultima = a["camadas"][-1]
        valores = [100 * max(linha) for linha in ultima["por_categoria"]]
        valores.append(100 * max(max(linha) for linha in ultima["por_centro"]))
        xs = [i + (j - 0.5) * largura for i in range(len(rotulos))]
        ax_b.bar(xs, valores, width=largura, color=cor, edgecolor="white", linewidth=1,
                 label=rotulo)
    ax_b.axhline(12.5, color="#888888", linewidth=1, linestyle=":")
    ax_b.set_xticks(range(len(rotulos)))
    ax_b.set_xticklabels(rotulos, rotation=30, ha="right", fontsize=8)
    ax_b.set_ylabel("Vai ao especialista preferido (%)")
    ax_b.set_title("(b) Especialização na última camada", fontsize=10)
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(loc="upper right", fontsize=8)  # vale para os dois painéis (mesmas cores)

    fig.tight_layout()
    caminho = os.path.join(SAIDA, "especialistas_moe.pdf")
    fig.savefig(caminho)
    plt.close(fig)
    print("Figura salva em", caminho)


if __name__ == "__main__":
    os.makedirs(SAIDA, exist_ok=True)
    curvas_val()
    especialistas_moe()
