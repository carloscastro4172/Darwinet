#!/bin/sh
# Segunda cola para Isabela, en orden inverso al de dw_descarga_local_cola.sh (2015 → 2018), para no solapar. Reanudable.
export EE_PROJECT="${EE_PROJECT:-ee-davidcastro417}" PYTHONPATH=src
PY=/home/carlos/conda-hitraffic/envs/sumo_1_27/bin/python
cd "$(dirname "$0")/.." || exit 1
for anio in 2015 2016 2017 2018; do
  echo "$(date '+%F %T') INICIO isabela $anio"
  until $PY -W ignore -m galapagos_fewshot.dw_descarga_local descargar --isla isabela --anios "$anio" --workers "${WORKERS:-4}"; do
    echo "$(date '+%F %T') error en isabela $anio, reintento en 120 s"; sleep 120
  done
  echo "$(date '+%F %T') FIN isabela $anio"
done
echo "$(date '+%F %T') COLA INVERSA COMPLETA"
