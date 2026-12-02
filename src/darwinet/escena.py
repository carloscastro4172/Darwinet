"""Exportación de una composición Landsat compatible con el flujo few-shot."""
import math
import warnings
from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
import yaml
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from rasterio.windows import Window, transform as window_transform
from shapely.geometry import mapping

from darwinet.aoi import ROOT, leer_aoi
from darwinet.referencias import _leer_capa, _teselas, mapear_clases
from galapagos_fewshot import NODATA

ASSETS = ('blue', 'green', 'red', 'nir08', 'swir16', 'swir22')


def buscar_escenas(poligono, anio, nube_max, stac_url):
    busqueda = Client.open(stac_url).search(
        collections=['landsat-c2-l2'], intersects=mapping(poligono),
        datetime=f'{anio}-02-01/{anio}-05-31',
        query={'eo:cloud_cover': {'lte': nube_max}},
    )
    return [item for item in busqueda.items()
            if item.properties.get('platform') in ('landsat-8', 'landsat-9')
            and item.datetime is not None and item.datetime.year == anio
            and 2 <= item.datetime.month <= 5
            and item.properties.get('eo:cloud_cover') is not None
            and item.properties['eo:cloud_cover'] <= nube_max]


def _leer_escena(item, crs, transformacion, dimensiones):
    capas = []
    for banda in (*ASSETS, 'qa_pixel', 'qa_radsat'):
        url = planetary_computer.sign(item.assets[banda].href)
        with rasterio.open(url) as fuente:
            with WarpedVRT(fuente, crs=crs, transform=transformacion,
                           height=dimensiones[0], width=dimensiones[1],
                           resampling=Resampling.nearest) as vrt:
                capas.append(vrt.read(1, masked=True).astype('float32').filled(np.nan))
    return np.stack(capas[:6]), capas[6], capas[7]


def exportar_escena(isla='san_cristobal', raiz=ROOT):
    raiz = Path(raiz)
    config = yaml.safe_load((raiz / 'configs/base.yaml').read_text())
    ref = config['referencias']
    poligono = leer_aoi(raiz / f'data/reference/aoi_{isla}.geojson')
    escenas = buscar_escenas(poligono, config['inventario']['anio'],
                             config['inventario']['nube_max'], ref['stac_url'])
    if not escenas:
        raise ValueError('No se encontraron escenas Landsat para el AOI.')
    urls_wc, urls_dem = _teselas(ref, poligono.bounds, nombres=('worldcover', 'dem'))
    crs = 'EPSG:32715'
    xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', crs, *poligono.bounds, densify_pts=21)
    resolucion = ref['resolucion_m']
    factor = ref['factor_remuestreo']
    paso = resolucion * factor
    izquierda, arriba = math.floor(xmin / paso) * paso, math.ceil(ymax / paso) * paso
    ancho, alto = math.ceil((xmax - izquierda) / paso), math.ceil((arriba - ymin) / paso)
    transformacion = from_origin(izquierda, arriba, paso, paso)
    geom = transform_geom('EPSG:4326', crs, mapping(poligono))
    ruta = raiz / f'data/interim/{isla}_landsat30.tif'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(ruta, 'w', driver='GTiff', height=alto, width=ancho, count=11,
                       dtype='int16', crs=crs, transform=transformacion,
                       nodata=NODATA, compress='lzw') as destino:
        destino.descriptions = (*ASSETS, 'n_obs', 'land', 'f_soil', 'f_veg', 'f_water')
        for fila in range(0, alto, 256):
            filas = min(256, alto - fila)
            ventana = Window(0, fila, ancho, filas)
            tr = window_transform(ventana, transformacion)
            dimensiones = (filas, ancho)
            dentro = geometry_mask([geom], out_shape=dimensiones, transform=tr, invert=True)
            pila = []
            for item in escenas:
                datos, qa, radsat = _leer_escena(item, crs, tr, dimensiones)
                valido = dentro & np.isfinite(qa) & np.isfinite(datos).all(axis=0) & (datos != 0).all(axis=0)
                valido &= (np.nan_to_num(qa).astype('uint16') & 63) == 0
                valido &= np.nan_to_num(radsat) == 0
                pila.append(np.where(valido[None], datos * 0.0000275 - 0.2, np.nan))
            pila = np.stack(pila)
            n_obs = np.isfinite(pila[:, 0]).sum(axis=0)
            valido = n_obs > 0
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
                mediana = np.nanmedian(pila, axis=0)
            salida = np.full((11, filas, ancho), NODATA, dtype='int16')
            salida[:6, valido] = np.rint(mediana[:, valido] * 10000).astype('int16')
            salida[6] = n_obs
            dem = _leer_capa(urls_dem, crs, tr, dimensiones)
            salida[7] = valido & (dem > ref['dem']['elevacion_mar_m'])
            tr10 = tr * rasterio.Affine.scale(1 / factor, 1 / factor)
            wc = mapear_clases(_leer_capa(urls_wc, crs, tr10, (filas * factor, ancho * factor)),
                               ref['worldcover']['mapeo'])
            bloques = wc.reshape(filas, factor, ancho, factor)
            for indice, clase in enumerate((1, 2, 3), 8):
                fraccion = np.rint((bloques == clase).sum(axis=(1, 3)) * 100 / factor**2)
                salida[indice, valido] = fraccion[valido].astype('int16')
            destino.write(salida, window=ventana)
    return ruta
