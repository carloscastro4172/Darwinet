#!/bin/sh
# Cola de descarga local en orden de prioridad; reanudable (solo baja lo que falta). Registro: data/interim/dw_descarga_local.log
export EE_PROJECT="${EE_PROJECT:-ee-davidcastro417}" PYTHONPATH=src
PY=/home/carlos/conda-hitraffic/envs/sumo_1_27/bin/python
cd "$(dirname "$0")/.." || exit 1
W="${WORKERS:-6}"
for par in "san_cristobal 2023" "san_cristobal 2022" "fernandina 2023" "fernandina 2022" "fernandina 2024" \
           "isabela 2023" "isabela 2022" "isabela 2024" "san_cristobal 2019,2020,2025" "san_cristobal 2015,2016,2017" \
           "fernandina 2018,2019,2020,2021,2025,2026" "isabela 2021" "isabela 2025" "isabela 2019" "isabela 2020" "isabela 2018" "isabela 2026" "isabela 2017" "isabela 2016" "isabela 2015" "fernandina 2015,2016,2017"; do
  set -- $par
  echo "$(date '+%F %T') INICIO $1 $2"
  until $PY -W ignore -m galapagos_fewshot.dw_descarga_local descargar --isla "$1" --anios "$2" --workers "$W"; do
    echo "$(date '+%F %T') error en $1 $2, reintento en 120 s"; sleep 120
  done
  echo "$(date '+%F %T') FIN $1 $2"
done
echo "$(date '+%F %T') COLA COMPLETA"
