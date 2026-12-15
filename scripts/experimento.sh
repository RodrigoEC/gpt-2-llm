#!/bin/sh
# Um experimento de ponta a ponta: pré-tokeniza (se faltar), treina, mede o BPB na validação
# inteira, roda as análises que fazem sentido para o modelo e gera as amostras.
#
# Uso, na raiz do projeto:
#   caffeinate -i sh scripts/experimento.sh NOME [flags do atividade1-treinar...]
# Exemplos:
#   caffeinate -i sh scripts/experimento.sh rope-2 --posicao rope
#   caffeinate -i sh scripts/experimento.sh moe-2 --feed-forward moe-ativos
#   PASSOS=20 sh scripts/experimento.sh teste-rapido        # só confere se tudo roda
#
# Variáveis opcionais:
#   PASSOS=N      para o treino em N passos e encurta as análises (teste rápido)
#   TESTE=arq     também mede o BPB nesse arquivo (ex.: o conjunto de teste, quando sair)
#   BIN_DIR=dir   onde estão os comandos (padrão .venv/bin)
#
# Tudo vai para experimento-NOME.log; acompanhe com: tail -F experimento-NOME.log
# O resultado fica em artifacts/NOME/ (historico.json, modelo.pt, avaliacao_val.json, ...).
set -e
export PYTHONUNBUFFERED=1   # saída aparece no log na hora

[ $# -ge 1 ] || { sed -n '2,18p' "$0"; exit 1; }
NOME=$1; shift
FLAGS="$*"
BIN_DIR=${BIN_DIR:-.venv/bin}
PY=$BIN_DIR/python
LOG=experimento-$NOME.log
PASTA=artifacts/$NOME
LR="--lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5"   # a mesma curva dos treinos do artigo

# Não sobrescreve um treino que já existe (os modelo.pt finais têm hash registrado).
if [ -e "$PASTA" ]; then
    echo "$PASTA já existe; escolha outro NOME (ou use atividade1-treinar --retomar $NOME)." >&2
    exit 1
fi

RAPIDO_TREINO=""; RAPIDO_MOE=""; RAPIDO_CTX=""
if [ -n "$PASSOS" ]; then
    RAPIDO_TREINO="--max-steps $PASSOS --eval-freq $PASSOS --checkpoint-every 0"
    RAPIDO_MOE="--max-docs 50"
    RAPIDO_CTX="--max-lotes 5"
fi

etapa() { echo; echo "===== [$(date +%H:%M:%S)] $* ====="; }

{
    etapa "experimento $NOME: flags '$FLAGS' ${PASSOS:+(teste rápido, $PASSOS passos)}"

    if [ ! -f artifacts/train_ids.npy ] || [ ! -f artifacts/val_ids.npy ]; then
        etapa "1/6 pré-tokenização"
        "$BIN_DIR/atividade1-pretokenizar"
    else
        etapa "1/6 pré-tokenização: já feita, pulando"
    fi

    etapa "2/6 treino"
    # shellcheck disable=SC2086
    "$BIN_DIR/atividade1-treinar" --nome "$NOME" $LR $RAPIDO_TREINO $FLAGS

    etapa "3/6 BPB na validação inteira"
    "$PY" -u evaluate.py corpus/val.txt --modelo "$NOME"
    if [ -n "$TESTE" ]; then
        etapa "3b BPB em $TESTE"
        "$PY" -u evaluate.py "$TESTE" --modelo "$NOME"
    fi

    case " $FLAGS " in
        *" --feed-forward moe"*)
            etapa "4/6 análise dos especialistas (MoE)"
            # shellcheck disable=SC2086
            "$BIN_DIR/atividade1-analisar-moe" --modelo "$NOME" $RAPIDO_MOE ;;
        *) etapa "4/6 análise dos especialistas: não é MoE, pulando" ;;
    esac

    case " $FLAGS " in
        *" --posicao rope "*)
            etapa "5/6 janelas maiores que a do treino (RoPE)"
            # shellcheck disable=SC2086
            "$BIN_DIR/atividade1-avaliar-contexto" --modelo "$NOME" $RAPIDO_CTX ;;
        *) etapa "5/6 janelas maiores: não é RoPE, pulando" ;;
    esac

    etapa "6/6 amostras dos 3 prompts fixos"
    "$BIN_DIR/atividade1-amostras" --modelo "$NOME"

    etapa "fim: resultados em $PASTA/"
    ls -lh "$PASTA"
} 2>&1 | tee "$LOG"
[ -d "$PASTA" ] && cp "$LOG" "$PASTA/experimento.log"
