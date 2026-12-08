"""Clases de Dynamic World (9) en San Cristóbal, antes y después de la regla de acuerdo entre temporadas.

Solo sirve para decidir la leyenda. No entra en el entrenamiento ni en ninguna métrica.
Años: 2016–2023. 2024 queda fuera a propósito (prueba única).
Isabela: solo para comprobar si el agua es océano (máscara DEM), usando 2023.

Uso: PYTHONPATH=src python scripts/verificacion/leyenda_dw_pareada.py
"""

import json
import os
from pathlib import Path

import ee
from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = RAIZ / 'results' / 'leyenda'
ANIOS = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
TEMPORADAS = {'calida': ('02-01', '05-31'), 'garua': ('06-01', '12-31')}
CLASES = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops',
          'shrub_and_scrub', 'built', 'bare', 'snow_and_ice']
MIN_OBS = 3
ESCALA = 10


def mascara_etiqueta(dw):
    """Mismo criterio que el entrenamiento: clase máxima con probabilidad ≥ 0,5."""
    return dw.select('label').updateMask(dw.select(CLASES).reduce(ee.Reducer.max()).gte(0.5))


def modo_temporada(aoi, anio, inicio, fin):
    dw = (ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
          .filterBounds(aoi)
          .filterDate(f'{anio}-{inicio}', f'{anio}-{fin}'))
    validas = dw.map(mascara_etiqueta)
    return validas.mode().updateMask(validas.count().gte(MIN_OBS))


def histograma(imagen, aoi):
    datos = imagen.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(), geometry=aoi,
        scale=ESCALA, maxPixels=1e10, bestEffort=False,
    ).get('label').getInfo()
    return {CLASES[int(float(k))]: int(v) for k, v in (datos or {}).items()}


def analizar_sc(aoi):
    resultado = {}
    for anio in ANIOS:
        cal = modo_temporada(aoi, anio, *TEMPORADAS['calida'])
        gar = modo_temporada(aoi, anio, *TEMPORADAS['garua'])
        ambas = cal.mask().And(gar.mask())
        iguales = cal.eq(gar).updateMask(ambas)
        resultado[str(anio)] = {
            'calida_valida': histograma(cal, aoi),
            'garua_valida': histograma(gar, aoi),
            'ambas_validas': histograma(cal.updateMask(ambas), aoi),
            'acuerdo_conservado': histograma(cal.updateMask(iguales), aoi),
        }
        print(anio, resultado[str(anio)], flush=True)
    return resultado


def analizar_isabela_agua(aoi):
    """Agua de Dynamic World en 2023 (calida) dividida por DEM: océano (DEM ≤ 0 o sin dato) y tierra."""
    cal = modo_temporada(aoi, 2023, *TEMPORADAS['calida'])
    agua = cal.eq(0).selfMask()
    dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic()
    oceano = dem.unmask(0).lte(0)
    sobre_agua = agua.updateMask(oceano)
    sobre_tierra = agua.updateMask(oceano.Not())
    total = agua.reduceRegion(ee.Reducer.count(), aoi, ESCALA, maxPixels=1e10).get('label').getInfo()
    en_oceano = sobre_agua.reduceRegion(ee.Reducer.count(), aoi, ESCALA, maxPixels=1e10).get('label').getInfo()
    en_tierra = sobre_tierra.reduceRegion(ee.Reducer.count(), aoi, ESCALA, maxPixels=1e10).get('label').getInfo()
    return {'anio': 2023, 'agua_total_px': int(total or 0),
            'agua_sobre_oceano_dem_le_0_px': int(en_oceano or 0),
            'agua_sobre_tierra_px': int(en_tierra or 0)}


def main():
    load_dotenv(RAIZ / '.env')
    ee.Initialize(project=os.environ['EE_PROJECT'])
    SALIDA.mkdir(parents=True, exist_ok=True)
    sc = ee.Geometry(json.loads((RAIZ / 'data/reference/aoi_san_cristobal.geojson').read_text())['geometry'])
    isabela = ee.Geometry(json.loads((RAIZ / 'data/reference/aoi_isabela.geojson').read_text())['geometry'])
    datos_sc = analizar_sc(sc)
    (SALIDA / 'leyenda_pareada_sc.json').write_text(json.dumps(datos_sc, indent=2, ensure_ascii=False))
    datos_is = analizar_isabela_agua(isabela)
    (SALIDA / 'agua_isabela_dem.json').write_text(json.dumps(datos_is, indent=2, ensure_ascii=False))
    print('guardado', SALIDA, flush=True)


if __name__ == '__main__':
    main()
