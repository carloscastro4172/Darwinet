"""Exporta la composición Landsat de GEE en teselas alineadas de 30 m.

QA_PIXEL usa los cinco bits inferiores, a diferencia de escena.py que también
excluye nieve. WorldCover y DEM siguen configs/base.yaml, no el paper base.
"""
import math
import os
from pathlib import Path

import ee
import numpy as np
import rasterio
import requests
import yaml
from rasterio.features import geometry_mask
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import mapping

from darwinet.aoi import ROOT, leer_aoi
from darwinet.referencias import mapear_clases
from galapagos_fewshot import NODATA

BANDAS = ('blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'n_obs', 'land', 'f_soil', 'f_veg', 'f_water')
UMBRAL_B2 = 0.2


def crs_aoi(poligono):
    centro = poligono.centroid
    zona = int((centro.x + 180) // 6) + 1
    return f'EPSG:{32700 + zona if centro.y < 0 else 32600 + zona}'


def mascara_qa(qa, radsat):
    if hasattr(qa, 'bitwiseAnd'):
        return qa.bitwiseAnd(31).eq(0).And(radsat.eq(0))
    return ((qa & 31) == 0) & (radsat == 0)


def mascara_qa_confianza(qa, radsat):
    if hasattr(qa, 'bitwiseAnd'):
        return (mascara_qa(qa, radsat).And(qa.bitwiseAnd(3 << 8).lt(2 << 8))
                .And(qa.bitwiseAnd(3 << 10).lt(2 << 10)))
    return mascara_qa(qa, radsat) & ((qa & (3 << 8)) < (2 << 8)) & ((qa & (3 << 10)) < (2 << 10))


def compuerta_b2(imagen):
    return imagen.updateMask(imagen.select('SR_B2').lte(UMBRAL_B2))


def preparar_landsat(img, bandas):
    """Reflectancia de superficie enmascarada por QA; la comparten todos los compuestos Landsat."""
    mascara = mascara_qa(img.select('QA_PIXEL'), img.select('QA_RADSAT'))
    return img.select(bandas, list(BANDAS[:6])).multiply(0.0000275).add(-0.2).updateMask(mascara)


def construir_imagen(geom, config, crs, transformacion):
    bandas = config['bandas']['landsat']
    coleccion = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                 .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
                 .filterBounds(geom).filterDate('2023-02-01', '2023-06-01')
                 .map(lambda img: preparar_landsat(img, bandas)))
    tierra = (ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic()
              .unmask(0).gt(config['referencias']['dem']['elevacion_mar_m']).rename('land'))
    wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').unmask(0)
    valores = np.array(sorted(config['referencias']['worldcover']['mapeo']), dtype=int)
    clases = mapear_clases(valores, config['referencias']['worldcover']['mapeo'])
    wc = wc.remap(valores.tolist(), clases.tolist(), 0)
    fracciones = ee.Image.cat([wc.eq(i) for i in (1, 2, 3)]).rename(list(BANDAS[8:]))
    # Se fuerza una rejilla de 10 m alineada antes de promediar los nueve píxeles.
    tr10 = [transformacion.a / 3, 0, transformacion.c, 0, transformacion.e / 3, transformacion.f]
    fracciones = (fracciones.reproject(crs=crs, crsTransform=tr10)
                  .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
                  .reproject(crs=crs, crsTransform=list(transformacion)[:6]))
    reflectancia = coleccion.median().multiply(10000).round()
    n_obs = coleccion.select('red').count().unmask(0).rename('n_obs')
    imagen = ee.Image.cat([reflectancia, n_obs, tierra, fracciones.multiply(100).round()])
    return imagen.unmask(NODATA).toInt16().rename(list(BANDAS)), coleccion


def exportar_escena(isla='san_cristobal', raiz=ROOT):
    raiz = Path(raiz)
    config = yaml.safe_load((raiz / 'configs/base.yaml').read_text())
    poligono = leer_aoi(raiz / f'data/reference/aoi_{isla}.geojson')
    crs = crs_aoi(poligono)
    xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', crs, *poligono.bounds, densify_pts=21)
    paso = config['referencias']['resolucion_m'] * config['referencias']['factor_remuestreo']
    izquierda, arriba = math.floor(xmin / paso) * paso, math.ceil(ymax / paso) * paso
    ancho, alto = math.ceil((xmax - izquierda) / paso), math.ceil((arriba - ymin) / paso)
    transformacion = from_origin(izquierda, arriba, paso, paso)
    ee.Initialize(project=os.environ['EE_PROJECT'])
    geom = ee.Geometry(mapping(poligono))
    imagen, coleccion = construir_imagen(geom, config, crs, transformacion)
    numero = coleccion.size().getInfo()
    if not numero:
        raise ValueError('No se encontraron escenas Landsat para el AOI.')
    print(f'Escenas Landsat: {numero}', flush=True)
    ruta = raiz / f'data/interim/{isla}_landsat30.tif'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    if ruta.exists():
        raise FileExistsError(f'La escena ya existe: {ruta}')
    temporal = ruta.with_suffix('.part.tif')
    if temporal.exists():
        raise FileExistsError(f'Existe una exportación parcial: {temporal}')
    geom_crs = transform_geom('EPSG:4326', crs, mapping(poligono))
    tierra = interior = 0
    with rasterio.open(temporal, 'w', driver='GTiff', height=alto, width=ancho, count=11,
                       dtype='int16', crs=crs, transform=transformacion, nodata=NODATA, compress='lzw') as dst:
        dst.descriptions = BANDAS
        for fila in range(0, alto, 512):
            for columna in range(0, ancho, 512):
                ventana = Window(columna, fila, min(512, ancho - columna), min(512, alto - fila))
                tr = window_transform(ventana, transformacion)
                url = imagen.getDownloadURL({'crs': crs, 'crs_transform': list(tr)[:6],
                                              'dimensions': [int(ventana.width), int(ventana.height)],
                                              'format': 'GEO_TIFF'})
                respuesta = requests.get(url, timeout=300)
                respuesta.raise_for_status()
                with MemoryFile(respuesta.content) as memoria, memoria.open() as src:
                    datos = src.read()
                dentro = geometry_mask([geom_crs], out_shape=datos.shape[1:], transform=tr, invert=True)
                datos[:, ~dentro] = NODATA
                datos[6][~dentro] = 0  # n_obs y land fuera del AOI valen 0, según el plan 14
                datos[7][~dentro] = 0
                tierra += int(((datos[7] == 1) & dentro).sum())
                interior += int(dentro.sum())
                dst.write(datos, window=ventana)
    temporal.rename(ruta)
    print(f'Área AOI (km²): {interior * paso**2 / 1e6:.3f}; fracción tierra: {tierra / interior:.6f}', flush=True)
    return ruta


if __name__ == '__main__':
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    print(exportar_escena())
