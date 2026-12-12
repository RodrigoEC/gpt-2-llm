"""Uma pasta por treino em {work_dir}: com nome (`--nome moe_ativos`) ou numerada (model-01, ...).

Cada treino novo ganha a sua pasta, com o seu checkpoint.pt, historico.json e modelo.pt. Sem
`--nome`, a pasta é a próxima `model-NN` livre. Os ids pré-tokenizados (*.npy) continuam em
{work_dir}, compartilhados por todos. Qualquer subpasta com um desses arquivos conta como treino,
então dá para renomear as pastas à vontade.
"""

import os
import re

PREFIXO = "model-"
_PADRAO = re.compile(rf"^{PREFIXO}(\d+)$")
_ARQUIVOS_DE_TREINO = ("checkpoint.pt", "historico.json", "modelo.pt")


def _ultima_modificacao(pasta):
    tempos = [os.path.getmtime(os.path.join(pasta, a))
              for a in _ARQUIVOS_DE_TREINO if os.path.exists(os.path.join(pasta, a))]
    return max(tempos, default=os.path.getmtime(pasta))


def listar_execucoes(work_dir):
    """Nomes das pastas de treino existentes, da mais antiga para a mais recente."""
    if not os.path.isdir(work_dir):
        return []
    pastas = []
    for nome in os.listdir(work_dir):
        pasta = os.path.join(work_dir, nome)
        if os.path.isdir(pasta) and (_PADRAO.match(nome) or any(
                os.path.exists(os.path.join(pasta, a)) for a in _ARQUIVOS_DE_TREINO)):
            pastas.append((_ultima_modificacao(pasta), nome))
    return [nome for _, nome in sorted(pastas)]


def nova_execucao(work_dir, nome=None):
    """Cria e devolve a pasta de um treino novo: `nome`, ou a próxima `model-NN` livre."""
    if nome is None:
        numeros = [int(m.group(1)) for n in os.listdir(work_dir) if (m := _PADRAO.match(n))] \
            if os.path.isdir(work_dir) else []
        nome = f"{PREFIXO}{max(numeros, default=0) + 1:02d}"
    elif not nome or os.sep in nome or nome in (".", ".."):
        raise ValueError(f"nome de treino inválido: {nome!r}")
    pasta = os.path.join(work_dir, nome)
    if os.path.exists(pasta):
        raise FileExistsError(f"{pasta} já existe (use --retomar {nome} para continuar esse treino)")
    os.makedirs(pasta)
    return pasta


def ultima_execucao(work_dir, com_arquivo=None):
    """A pasta de treino mais recente (opcionalmente, a mais recente que tenha `com_arquivo`)."""
    for nome in reversed(listar_execucoes(work_dir)):
        pasta = os.path.join(work_dir, nome)
        if com_arquivo is None or os.path.exists(os.path.join(pasta, com_arquivo)):
            return pasta
    return None


def resolver(work_dir, alvo, arquivo):
    """Transforma o que o usuário passou em (pasta, caminho do arquivo).

    `alvo` pode ser: None/"auto" (treino mais recente que tenha `arquivo`), o nome de um
    treino ("moe_ativos", "model-01"), uma pasta, ou o caminho direto de um arquivo.
    """
    if alvo in (None, "auto"):
        pasta = ultima_execucao(work_dir, com_arquivo=arquivo)
        if pasta is None:
            raise FileNotFoundError(f"nenhum treino em {work_dir}/ tem {arquivo}")
        return pasta, os.path.join(pasta, arquivo)
    if os.path.isfile(alvo):
        return os.path.dirname(alvo) or ".", alvo
    pasta = alvo if os.path.isdir(alvo) else os.path.join(work_dir, alvo)
    caminho = os.path.join(pasta, arquivo)
    if not os.path.exists(caminho):
        disponiveis = ", ".join(listar_execucoes(work_dir)) or "nenhum"
        raise FileNotFoundError(f"{caminho} não existe (treinos em {work_dir}/: {disponiveis})")
    return pasta, caminho
