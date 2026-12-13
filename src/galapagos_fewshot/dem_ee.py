"""Caché local de Copernicus GLO-30, obtenida por Earth Engine."""
import argparse
import os
from pathlib import Path
import time

import ee
import numpy as np
import rasterio
import requests
import yaml
from rasterio.io import MemoryFile
from rasterio.windows import Window, transform as transform_ventana

from .dw_cubo import RAIZ
from .dw_limpieza import pendiente_dem


def descargar_trozo(imagen, parametros, reintentos=5, espera=2):
    for intento in range(reintentos):
        try:
            respuesta = requests.get(imagen.getDownloadURL(parametros), timeout=180)
            respuesta.raise_for_status()
            return respuesta.content
        except (requests.HTTPError, ee.EEException) as error:
            codigo = getattr(getattr(error, 'response', None), 'status_code', None)
            if (codigo != 429 and '429' not in str(error)) or intento + 1 == reintentos:
                raise
            time.sleep(espera * (2 ** intento))
    raise RuntimeError('Se agotaron los reintentos de descarga del DEM')


def preparar_dem_ee(isla):
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())['dem_ee']
    compuestos = sorted((RAIZ / 'data/interim/1b').glob(f'{isla}_*_calida.tif'))
    if not compuestos:
        raise FileNotFoundError(f'No hay compuesto Landsat para {isla}')
    ee.Initialize(project=os.environ['EE_PROJECT'])
    imagen = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().unmask(-9999).toFloat()
    carpeta = RAIZ / 'data/interim/dem30'
    carpeta.mkdir(parents=True, exist_ok=True)
    with rasterio.open(compuestos[0]) as fuente:
        elevacion = np.full(fuente.shape, np.nan, dtype='float32')
        paso = cfg['lado_trozo']
        for fila in range(0, fuente.height, paso):
            for columna in range(0, fuente.width, paso):
                ventana = Window(columna, fila, min(paso, fuente.width-columna), min(paso, fuente.height-fila))
                transformada = transform_ventana(ventana, fuente.transform)
                parametros = {'format': 'GEO_TIFF', 'crs': str(fuente.crs),
                              'crs_transform': list(transformada)[:6],
                              'dimensions': [int(ventana.width), int(ventana.height)]}
                contenido = descargar_trozo(imagen, parametros, cfg['reintentos'], cfg['espera_s'])
                with MemoryFile(contenido) as memoria, memoria.open() as trozo:
                    if trozo.shape != (ventana.height, ventana.width) or trozo.transform != transformada or trozo.crs != fuente.crs:
                        raise ValueError('El trozo DEM no coincide con la rejilla Landsat')
                    datos = trozo.read(1).astype('float32')
                    datos[datos == -9999] = np.nan
                    elevacion[fila:fila+int(ventana.height), columna:columna+int(ventana.width)] = datos
        perfil = fuente.profile.copy()
        perfil.update(count=1, dtype='float32', nodata=np.nan, compress='deflate')
        pendiente = pendiente_dem(elevacion, abs(fuente.transform.a))
        for nombre, datos in (('elevacion', elevacion), ('pendiente', pendiente)):
            with rasterio.open(carpeta / f'{isla}_{nombre}.tif', 'w', **perfil) as destino:
                destino.write(datos, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', required=True, choices=('san_cristobal', 'isabela', 'fernandina'))
    args = parser.parse_args()
    preparar_dem_ee(args.isla)


if __name__ == '__main__':
    main()
