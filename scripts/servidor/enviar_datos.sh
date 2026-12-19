#!/bin/sh
# Envía al servidor las entradas que no están en git (~2,6 GB) y los compuestos Landsat ya descargados.
# Uso: scripts/servidor/enviar_datos.sh USUARIO@SERVIDOR:~/Darwinet     (DRY=1 simula sin copiar)
# Reanudable: si se corta, se vuelve a lanzar igual. Guía: scripts/servidor/README.md
set -eu
DESTINO="${1:?Uso: $0 USUARIO@SERVIDOR:~/Darwinet}"
cd "$(dirname "$0")/../.."
RSYNC="rsync -avh --partial --progress ${DRY:+-n}"

case "$DESTINO" in
  *:*) [ -n "${DRY:-}" ] || ssh "${DESTINO%%:*}" "cd ${DESTINO#*:} && mkdir -p data/interim/1b data/processed data/reference DARWINET_DATASET/landsat_ventanas" ;;
  *) mkdir -p "$DESTINO/data/interim/1b" "$DESTINO/data/processed" "$DESTINO/data/reference" "$DESTINO/DARWINET_DATASET/landsat_ventanas" ;;
esac

$RSYNC data/interim/dem30 "$DESTINO/data/interim/"
$RSYNC data/processed/dw_cubo data/processed/dw_limpio "$DESTINO/data/processed/"
$RSYNC --include='referencias_*_30m.tif' --exclude='*' data/reference/ "$DESTINO/data/reference/"
# cargar_isla exige los compuestos anuales de todos los años del protocolo (configs/dw_destilacion.yaml)
$RSYNC --include='san_cristobal_201[6-9]_*.tif' --include='san_cristobal_2020_*.tif' --include='san_cristobal_202[234]_*.tif' \
  --include='fernandina_202[234]_*.tif' --include='isabela_202[234]_*.tif' --exclude='*' data/interim/1b/ "$DESTINO/data/interim/1b/"
$RSYNC --include='dw_mensual_san_cristobal_201[89].tif' --include='dw_mensual_san_cristobal_2020.tif' \
  --include='dw_mensual_san_cristobal_202[234].tif' --include='dw_mensual_fernandina_2024.tif' \
  --include='dw_mensual_isabela_2024-*.tif' --exclude='*' DARWINET_DATASET/ "$DESTINO/DARWINET_DATASET/"
# lo ya descargado: el servidor solo baja las ventanas que falten
$RSYNC --exclude='*.parte' DARWINET_DATASET/landsat_ventanas/ "$DESTINO/DARWINET_DATASET/landsat_ventanas/"
