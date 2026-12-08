#!/bin/sh
# Lanza y reanuda las tareas DW mensual de una isla hasta que no quede nada pendiente o en curso.
# Uso: scripts/dw_mensual_correr.sh san_cristobal   (registro en data/interim/dw_mensual_lanzador.log)
ISLA="${1:-san_cristobal}"
export EE_PROJECT="${EE_PROJECT:-ee-davidcastro417}" PYTHONPATH=src
PY=/home/carlos/conda-hitraffic/envs/sumo_1_27/bin/python
M="$PY -m galapagos_fewshot.manifiesto_dw"
cd "$(dirname "$0")/.." || exit 1
mkdir -p data/interim
while :; do
  echo "$(date '+%F %T') lanzar $ISLA"
  $M lanzar --isla "$ISLA" || echo "$(date '+%F %T') aviso: lanzar terminó con error (se reintenta)"
  RESUMEN=$($M estado --isla "$ISLA" | tail -1)
  echo "$(date '+%F %T') $RESUMEN"
  echo "$RESUMEN" | grep -qE "pendiente|en_curso" || break
  sleep 120
done
echo "$(date '+%F %T') FIN $ISLA"
