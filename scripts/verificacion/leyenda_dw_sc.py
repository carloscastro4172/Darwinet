"""Frecuencia de las 9 clases de Dynamic World en San Cristóbal, por año y temporada.

Solo sirve para decidir la leyenda (árboles frente a otra vegetación; construido).
No entra en el entrenamiento ni en ninguna métrica. Excluye 2024 a propósito.
Uso: PYTHONPATH=src python scripts/verificacion/leyenda_dw_sc.py
"""

import json
import os
from pathlib import Path

import ee
from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / 'results' / 'leyenda' / 'dw_clases_sc.json'
ANIOS = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
TEMPORADAS = {'calida': ('02-01', '05-31'), 'garua': ('06-01', '12-31')}
CLASES = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops',
          'shrub_and_scrub', 'built', 'bare', 'snow_and_ice']
BANDAS = CLASES
MIN_OBS = 3


def mascara_etiqueta(dw):
    """Mismo criterio que el entrenamiento: clase máxima con probabilidad ≥ 0,5."""
    return dw.select('label').updateMask(dw.select(BANDAS).reduce(ee.Reducer.max()).gte(0.5))


def conteos(aoi, anio, inicio, fin):
    dw = (ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
          .filterBounds(aoi)
          .filterDate(f'{anio}-{inicio}', f'{anio}-{fin}'))
    validas = dw.map(mascara_etiqueta)
    modo = validas.mode().updateMask(validas.count().gte(MIN_OBS))
    histograma = modo.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(),
        geometry=aoi, scale=10, maxPixels=1e10, bestEffort=False,
    ).get('label').getInfo()
    return {CLASES[int(float(k))]: int(v) for k, v in (histograma or {}).items()}


def main():
    load_dotenv(RAIZ / '.env')
    ee.Initialize(project=os.environ['EE_PROJECT'])
    aoi = ee.Geometry(json.loads((RAIZ / 'data/reference/aoi_san_cristobal.geojson').read_text())['geometry'])
    resultado = {}
    for anio in ANIOS:
        for temporada, (inicio, fin) in TEMPORADAS.items():
            clave = f'{anio}_{temporada}'
            resultado[clave] = conteos(aoi, anio, inicio, fin)
            print(clave, resultado[clave], flush=True)
    SALIDA.parent.mkdir(parents=True, exist_ok=True)
    SALIDA.write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
    print('guardado', SALIDA)


if __name__ == '__main__':
    main()
