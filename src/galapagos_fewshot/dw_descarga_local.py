"""Descarga reanudable de conteos mensuales a la rejilla de exportación."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import os
from pathlib import Path
import time
import tempfile

import ee
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window, transform as transformar_ventana
import requests
import yaml

from galapagos_fewshot.dw_mensual import RAIZ, imagen_conteos, nombres_bandas, region_isla
from galapagos_fewshot.manifiesto_dw import _anios

# Límites medidos en las exportaciones originales de Earth Engine.
REJILLAS = {'san_cristobal': (4318, 3007, 207410, 9924250),
            'isabela': (9055, 13465, 656440, 10018250),
            'fernandina': (3175, 2728, 648910, 9971240)}  # regla validada en las dos islas anteriores
LADO_TESELA = 6400
LADO_TROZO = 450  # EE cuenta 2 bytes por valor: 450² × 108 × 2 = 43.7 MB < 48 MB de límite


@dataclass(frozen=True)
class Tesela:
    nombre: str
    ventana: Window
    transformada: object
    crs: str


def _config():
    with (RAIZ / 'configs/stage1b.yaml').open(encoding='utf-8') as archivo:
        return yaml.safe_load(archivo)


def plan_teselas(isla, anio):
    ancho, alto, x, y = REJILLAS[isla]
    cfg = _config()
    escala = cfg['dw_mensual']['escala_m']
    origen = from_origin(x, y, escala, escala)
    crs = cfg['islas']['crs'][isla]
    teselas = []
    for fila in range(0, alto, LADO_TESELA):
        for columna in range(0, ancho, LADO_TESELA):
            ventana = Window(columna, fila, min(LADO_TESELA, ancho - columna),
                             min(LADO_TESELA, alto - fila))
            sufijo = f'-{fila:010d}-{columna:010d}' if isla == 'isabela' else ''
            teselas.append(Tesela(f'dw_mensual_{isla}_{anio}{sufijo}.tif', ventana,
                                  transformar_ventana(ventana, origen), crs))
    return teselas


def teselas_ok(carpeta, tesela):
    try:
        with rasterio.open(Path(carpeta) / tesela.nombre) as raster:
            if (raster.width, raster.height, raster.count) != (tesela.ventana.width, tesela.ventana.height, 108):
                return False
            if any(dtype != 'uint8' for dtype in raster.dtypes):
                return False
            if len(set(raster.block_shapes)) == 1:
                for _, ventana in raster.block_windows(1):
                    raster.read(window=ventana)
            else:
                for banda in range(1, raster.count + 1):
                    for _, ventana in raster.block_windows(banda):
                        raster.read(banda, window=ventana)
        return True
    except (OSError, rasterio.errors.RasterioError, ValueError):
        return False


def faltantes(carpeta, isla, anios):
    return [tesela for anio in anios for tesela in plan_teselas(isla, anio)
            if not teselas_ok(carpeta, tesela)]


def _descargar_trozo(imagen, tesela, ventana):
    transformada = transformar_ventana(ventana, tesela.transformada)
    ancho, alto = int(ventana.width), int(ventana.height)
    # EE no admite región, escala y dimensiones a la vez: la rejilla queda fijada por transformada y dimensiones.
    parametros = {'format': 'GEO_TIFF', 'crs': tesela.crs,
                  'crs_transform': list(transformada)[:6], 'dimensions': [ancho, alto]}
    for intento in range(4):
        try:
            respuesta = requests.get(imagen.getDownloadURL(parametros), timeout=180)
            respuesta.raise_for_status()
            return respuesta.content
        except (requests.RequestException, ee.EEException):
            if intento == 3:
                raise
            time.sleep(2 ** intento)


def descargar_tesela(coleccion, anio, tesela, carpeta, workers=4):
    if workers < 1:
        raise ValueError('workers debe ser positivo')
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    if teselas_ok(carpeta, tesela):
        return
    destino = carpeta / tesela.nombre
    descriptor, nombre_temporal = tempfile.mkstemp(prefix=tesela.nombre + '.', suffix='.parte', dir=carpeta)
    os.close(descriptor)
    temporal = Path(nombre_temporal)
    try:
        imagen = imagen_conteos(coleccion, anio, _config()['dw_mensual']['clases'])
        ventanas = [Window(col, fila, min(LADO_TROZO, int(tesela.ventana.width) - col),
                           min(LADO_TROZO, int(tesela.ventana.height) - fila))
                    for fila in range(0, int(tesela.ventana.height), LADO_TROZO)
                    for col in range(0, int(tesela.ventana.width), LADO_TROZO)]
        with rasterio.open(temporal, 'w', driver='GTiff', width=int(tesela.ventana.width),
                           height=int(tesela.ventana.height), count=108, dtype='uint8',
                           crs=tesela.crs, transform=tesela.transformada, tiled=True,
                           blockxsize=256, blockysize=256, compress='LZW') as salida:
            salida.descriptions = tuple(nombres_bandas())
            with ThreadPoolExecutor(max_workers=workers) as ejecutor:
                for inicio in range(0, len(ventanas), workers):
                    lote = ventanas[inicio:inicio + workers]
                    futuros = [ejecutor.submit(_descargar_trozo, imagen, tesela, v) for v in lote]
                    for ventana, futuro in zip(lote, futuros):
                        with MemoryFile(futuro.result()) as memoria, memoria.open() as trozo:
                            esperada = transformar_ventana(ventana, tesela.transformada)
                            if (trozo.width, trozo.height, trozo.count) != (ventana.width, ventana.height, 108) or trozo.transform != esperada or trozo.crs != rasterio.crs.CRS.from_string(tesela.crs) or any(d != 'uint8' for d in trozo.dtypes):
                                raise ValueError('El trozo recibido no coincide con la rejilla esperada')
                            salida.write(trozo.read(), window=ventana)
        provisional = Tesela(temporal.name, tesela.ventana, tesela.transformada, tesela.crs)
        if not teselas_ok(carpeta, provisional):
            raise ValueError(f'Tesela ensamblada ilegible: {temporal}')
        if destino.exists():
            respaldo = carpeta / (tesela.nombre + '.corrupto')
            n = 1
            while respaldo.exists():
                respaldo = carpeta / (tesela.nombre + f'.corrupto.{n}')
                n += 1
            destino.rename(respaldo)
        temporal.rename(destino)
    finally:
        temporal.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('accion', choices=['plan', 'descargar'])
    parser.add_argument('--isla', required=True, choices=list(REJILLAS))
    parser.add_argument('--anios', required=True, type=_anios)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--carpeta', type=Path, default=RAIZ / 'DARWINET_DATASET')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers debe ser positivo')
    pendientes = faltantes(args.carpeta, args.isla, args.anios)
    for tesela in pendientes:
        print(tesela.nombre, flush=True)
    if args.accion == 'descargar' and pendientes:
        ee.Initialize(project=os.environ['EE_PROJECT'])
        cfg = _config()
        region = region_isla(args.isla, cfg)
        coleccion = ee.ImageCollection(cfg['dw_mensual']['coleccion']).filterBounds(region)
        for anio in args.anios:
            for tesela in plan_teselas(args.isla, anio):
                if tesela in pendientes:
                    descargar_tesela(coleccion, anio, tesela, args.carpeta, args.workers)


if __name__ == '__main__':
    main()
