"""Medición G9 (etapa 1b, DV3): cobertura de Dynamic World sobre tierra, 2024 y 2025, ambas islas.

Regla registrada (configs/stage1b.yaml, referencia_dynamic_world, DV3): por píxel y año, clase más
frecuente entre las etiquetas de las escenas válidas (moda); sin umbral de probabilidad. Los píxeles
enmascarados por nube no cuentan. Medido sobre tierra (DEM > 0) a 30 m, con muestreo por vecino más
cercano de reduceRegion. Para no agotar la memoria de GEE, cada AOI se parte en teselas que se suman
en local. Salida: results/stage1b_mediciones/G9_dynamic_world_cobertura.csv
"""
import csv
import os

import ee
from dotenv import load_dotenv
from shapely.geometry import box, mapping

from darwinet.aoi import ROOT, leer_aoi
from galapagos_fewshot.stage1b_config import cargar

ANIOS = [2024, 2025]
ESCALA_M = 30
TESELAS = 4
SALIDA = ROOT / 'results/stage1b_mediciones/G9_dynamic_world_cobertura.csv'


def _imagen(anio, cfg):
    dw = cfg['referencia_dynamic_world']
    clases = list(dw['macroclases'])
    coleccion = (ee.ImageCollection(dw['coleccion'])
                 .filterDate(f'{anio}-01-01', f'{anio + 1}-01-01'))
    clase = coleccion.select('label').mode().rename('clase')
    escenas = coleccion.select('label').count().rename('escenas')
    tierra = (ee.ImageCollection(cfg['composicion']['tierra']['dem_gee']).select('DEM').mosaic()
              .unmask(0).gt(cfg['composicion']['tierra']['umbral_elevacion_m']))
    base = ee.Image.cat([clase, escenas]).updateMask(tierra)
    return clases, base, tierra


def _teselas(poligono):
    xmin, ymin, xmax, ymax = poligono.bounds
    pasos_x = [xmin + (xmax - xmin) * i / TESELAS for i in range(TESELAS + 1)]
    pasos_y = [ymin + (ymax - ymin) * i / TESELAS for i in range(TESELAS + 1)]
    for x0, x1 in zip(pasos_x, pasos_x[1:]):
        for y0, y1 in zip(pasos_y, pasos_y[1:]):
            recorte = poligono.intersection(box(x0, y0, x1, y1))
            if not recorte.is_empty:
                yield ee.Geometry(mapping(recorte))


def medir(isla, anio, poligono, cfg):
    clases, base, tierra = _imagen(anio, cfg)
    sumas = ee.Image.cat([
        ee.Image(1).updateMask(tierra).rename('tierra'),
        base.select('escenas').gte(1).rename('con_etiqueta'),
        base.select('escenas').rename('escenas'),
        base.select('escenas').lt(1).rename('sin_escenas'),
    ])
    totales = {'tierra': 0.0, 'con_etiqueta': 0.0, 'escenas': 0.0, 'sin_escenas': 0.0}
    histograma = {}
    for geom in _teselas(poligono):
        suma = sumas.reduceRegion(reducer=ee.Reducer.sum(), geometry=geom, scale=ESCALA_M,
                                  maxPixels=1e10, tileScale=16).getInfo()
        for nombre in totales:
            totales[nombre] += suma[nombre] or 0.0
        hist = (base.select('clase')
                .reduceRegion(reducer=ee.Reducer.frequencyHistogram(), geometry=geom, scale=ESCALA_M,
                              maxPixels=1e10, tileScale=16).getInfo())['clase'] or {}
        for clave, cantidad in hist.items():
            indice = int(float(clave))
            histograma[indice] = histograma.get(indice, 0) + cantidad
        print(f'  {isla} {anio}: tesela lista', flush=True)
    pixeles = totales['tierra']
    total_etiquetados = sum(histograma.values())
    fila = {
        'isla': isla, 'anio': anio, 'escala_m': ESCALA_M, 'pixeles_tierra': int(pixeles),
        'fraccion_con_etiqueta': totales['con_etiqueta'] / pixeles,
        'escenas_media': totales['escenas'] / pixeles,
        'fraccion_sin_escenas': 1 - totales['con_etiqueta'] / pixeles,
    }
    for indice, nombre in enumerate(clases):
        cantidad = histograma.get(indice, 0)
        fila[f'fraccion_clase_{nombre}'] = cantidad / total_etiquetados if total_etiquetados else None
    return fila


def main():
    load_dotenv(ROOT / '.env')
    cfg = cargar(ROOT / 'configs/stage1b.yaml')
    ee.Initialize(project=os.environ['EE_PROJECT'])
    filas = []
    for isla in ('san_cristobal', 'isabela'):
        poligono = leer_aoi(ROOT / cfg['islas']['aoi'][isla])
        for anio in ANIOS:
            fila = medir(isla, anio, poligono, cfg)
            print(fila, flush=True)
            filas.append(fila)
    columnas = list(filas[0])
    with open(SALIDA, 'w', newline='', encoding='utf-8') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)
    print(f'Escrito: {SALIDA}', flush=True)


if __name__ == '__main__':
    main()
