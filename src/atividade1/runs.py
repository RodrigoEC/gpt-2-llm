"""Pastas numeradas por treino: {work_dir}/model-01, model-02, ...

Cada treino novo ganha a próxima pasta livre, com o seu checkpoint.pt, historico.json e
modelo.pt. Os ids pré-tokenizados (*.npy) continuam em {work_dir}, compartilhados por todos.
"""

import os
import re

PREFIXO = "model-"
_PADRAO = re.compile(rf"^{PREFIXO}(\d+)$")


def listar_execucoes(work_dir):
    """Nomes das pastas de treino existentes, em ordem numérica."""
    if not os.path.isdir(work_dir):
        return []
    numeradas = []
    for nome in os.listdir(work_dir):
        m = _PADRAO.match(nome)
        if m and os.path.isdir(os.path.join(work_dir, nome)):
            numeradas.append((int(m.group(1)), nome))
    return [nome for _, nome in sorted(numeradas)]


def nova_execucao(work_dir):
    """Cria e devolve a próxima pasta livre (model-01 se ainda não houver nenhuma)."""
    existentes = listar_execucoes(work_dir)
    numero = int(_PADRAO.match(existentes[-1]).group(1)) + 1 if existentes else 1
    pasta = os.path.join(work_dir, f"{PREFIXO}{numero:02d}")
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
    treino ("model-01"), uma pasta, ou o caminho direto de um arquivo.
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
