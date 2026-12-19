#!/bin/sh
# Experimento de resolución temporal, desatendido y reanudable: descarga de compuestos (E1) y
# entrenamiento + concordancia con Dynamic World (E2, capa 1). Si se corta, se vuelve a lanzar igual
# y solo hace lo que falta. Guía: scripts/servidor/README.md
set -u
: "${EE_PROJECT:?Define EE_PROJECT (proyecto de Google Cloud registrado en Earth Engine)}"
export EE_PROJECT PYTHONPATH=src
PY="${PY:-python}"
WORKERS="${WORKERS:-4}"
SEMILLAS="${SEMILLAS:-0 1 2 3 4}"
INTENTOS="${INTENTOS:-30}"
cd "$(dirname "$0")/../.." || exit 1
mkdir -p data/interim/servidor results/metrics/resolucion_temporal
registro() { echo "$(date '+%F %T') $*" | tee -a data/interim/servidor/resolucion_temporal.log; }

descargar_isla() {  # $1 isla, $2 años en orden de prioridad (prueba y validación primero)
  intento=1  # un error determinista no debe reintentarse para siempre
  until $PY -W ignore -m galapagos_fewshot.resolucion_compuestos descargar --isla "$1" --anios $2 --workers "$WORKERS" \
      >> "data/interim/servidor/descarga_$1.log" 2>&1; do
    if [ "$intento" -ge "$INTENTOS" ]; then
      registro "descarga $1: $INTENTOS intentos fallidos, se abandona (ver descarga_$1.log)"
      return
    fi
    intento=$((intento + 1))
    registro "descarga $1: error, reintento $intento/$INTENTOS en 60 s"
    sleep 60
  done
  registro "descarga $1: completa"
}

faltan_compuestos() {  # número de ventanas aún sin descargar en las tres islas
  total=0
  for par in "san_cristobal:2018 2019 2020 2022 2023 2024" "fernandina:2024" "isabela:2024"; do
    n=$($PY -W ignore -m galapagos_fewshot.resolucion_compuestos plan --isla "${par%%:*}" --anios ${par#*:} | wc -l)
    total=$((total + n))
  done
  echo "$total"
}

registro "INICIO"
descargar_isla san_cristobal "2024 2023 2020 2019 2018 2022" &
descargar_isla fernandina 2024 &
descargar_isla isabela 2024 &
wait

pendientes=$(faltan_compuestos)
if [ "$pendientes" -ne 0 ]; then
  registro "ABORTA: faltan $pendientes teselas de compuestos; no se entrena con datos incompletos"
  exit 1
fi

for cfg in anual14 anual8 mensual8 trimestral8 movil12; do
  for semilla in $SEMILLAS; do
    [ -f "results/metrics/resolucion_temporal/piloto_capa1_${cfg}_s${semilla}.json" ] && continue
    registro "entrenando $cfg semilla $semilla"
    $PY -W ignore -m galapagos_fewshot.resolucion_piloto --configuracion "$cfg" --semilla "$semilla" \
      >> "data/interim/servidor/piloto_$cfg.log" 2>&1 || registro "FALLO $cfg semilla $semilla (ver data/interim/servidor/piloto_$cfg.log)"
  done
done
registro "FIN"
