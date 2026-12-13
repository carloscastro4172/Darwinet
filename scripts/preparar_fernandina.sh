#!/bin/sh
# Compuestos Landsat de Fernandina (EE, descarga local) y referencias WorldCover/Esri de Fernandina y San Cristóbal (Planetary Computer).
export EE_PROJECT="${EE_PROJECT:-ee-davidcastro417}" PYTHONPATH=src
PY=/home/carlos/conda-hitraffic/envs/sumo_1_27/bin/python
cd "$(dirname "$0")/.." || exit 1
$PY -W ignore - <<'P'
from darwinet.composicion_1b import exportar_todo, cargar, ROOT
cfg = cargar(ROOT / 'configs/stage1b.yaml')
exportar_todo(cfg, {'fernandina': cfg['islas']['crs']['fernandina']}, [2022, 2023, 2024], cfg['composicion']['temporadas'], ROOT)
P
$PY -W ignore -c "from darwinet.referencias import generar_referencias as g; print(g('fernandina')); print(g('san_cristobal'))"
