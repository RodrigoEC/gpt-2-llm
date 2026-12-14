#!/bin/sh
# Rodadas curtas de 200 passos para medir tokens/s e memória de cada otimização separadamente
# (treino 1 da pós). Mesma semente e mesma curva de lr dos treinos finais.
# Cada rodada vira artifacts/curta-N-<config>/ (historico.json + treino.log);
# a saída de todas também vai para rodadas-curtas.log, para acompanhar com tail -F.
# Uso, na raiz do projeto: caffeinate -i sh scripts/rodadas_curtas.sh
set -e
BIN=${BIN:-.venv/bin/atividade1-treinar}
COMUM="--max-steps 200 --checkpoint-every 0 --eval-freq 100 --lr 1e-3 --fracao-warmup 0.05 --lr-minimo 4e-5"

rodar() {
    nome=$1; shift
    echo "===== $nome: $* =====" >> rodadas-curtas.log
    $BIN --nome "$nome" $COMUM "$@" 2>&1 | tee -a "artifacts/$nome.log" rodadas-curtas.log
    mv "artifacts/$nome.log" "artifacts/$nome/treino.log"
}

rodar curta-1-vanilla         --vanilla
rodar curta-2-flash           --vanilla --atencao flash
rodar curta-3-flash-fp16      --vanilla --atencao flash --precisao fp16
rodar curta-4-flash-fp16-fused --vanilla --atencao flash --precisao fp16 --adamw-fused
rodar curta-5-todas
rodar curta-6-so-compile      --vanilla --compile
echo "===== fim =====" >> rodadas-curtas.log
