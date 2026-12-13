#!/bin/sh
# Segunda cola, en paralelo a dw_descarga_local_cola.sh: islas pequeñas (San Cristóbal y Fernandina), sin tocar Isabela.
# Reanudable. Registro: data/interim/dw_descarga_local_paralela.log
export EE_PROJECT="${EE_PROJECT:-ee-davidcastro417}" PYTHONPATH=src
PY=/home/carlos/conda-hitraffic/envs/sumo_1_27/bin/python
cd "$(dirname "$0")/.." || exit 1
W="${WORKERS:-3}"
for par in "san_cristobal 2016,2017,2019,2020" "san_cristobal 2025,2015" "fernandina 2018,2019,2020,2021,2025,2026" "fernandina 2015,2016,2017"; do
  set -- $par
  echo "$(date '+%F %T') INICIO $1 $2"
  until $PY -W ignore -m galapagos_fewshot.dw_descarga_local descargar --isla "$1" --anios "$2" --workers "$W"; do
    echo "$(date '+%F %T') error en $1 $2, reintento en 120 s"; sleep 120
  done
  echo "$(date '+%F %T') FIN $1 $2"
done
echo "$(date '+%F %T') COLA PARALELA COMPLETA"
