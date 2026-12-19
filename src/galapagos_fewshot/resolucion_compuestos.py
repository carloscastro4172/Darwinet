"""Compuestos Landsat 8/9 por ventana en la rejilla de 30 m: plan, imagen de Earth Engine y descarga reanudable."""
import argparse
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

import ee
import numpy as np
import rasterio
import requests
import yaml
from rasterio.io import MemoryFile
from rasterio.windows import Window
from rasterio.windows import transform as transformar_ventana

from darwinet.exportar_gee import BANDAS, preparar_landsat
from galapagos_fewshot import NODATA
from galapagos_fewshot import dw_descarga_local as dw
from galapagos_fewshot.dw_cubo import mascara_terrestre
from galapagos_fewshot.dw_mensual import region_isla
from galapagos_fewshot.resolucion_disponibilidad import RAIZ, Ventana, cargar_config, ventanas_del_anio

BANDAS_LANDSAT = ['SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B6', 'SR_B7']
BANDAS_SALIDA = (*BANDAS[:6], 'n_obs')
# Límite de Earth Engine: 48 MB por descarga; este lado deja 14,7 MB con 7 bandas de 2 bytes.
LADO_TROZO = 1024
LIMITE_BYTES = 48_000_000
INTENTOS_TROZO = 6
ESPERA_BASE_S = 30


class Tarea(NamedTuple):
    anio: int
    ventana: Ventana
    tesela: dw.Tesela


def ventanas_admitidas(anio):
    """Excluye las móviles que terminan antes de diciembre en 2018 y 2022: cruzan años fuera del piloto."""
    return [v for v in ventanas_del_anio(anio)
            if not (v.tipo == 'movil12' and anio in (2018, 2022) and v.fin[1] < 12)]


def descripciones(ventana):
    return tuple(f'{ventana.tipo}{ventana.indice:02d}_{banda}' for banda in BANDAS_SALIDA)


def rejilla_30m(isla):
    """Rejilla de 30 m del proyecto (la del DEM y de los compuestos anuales); los votos de DW vienen a 10 m."""
    with rasterio.open(RAIZ / f'data/interim/dem30/{isla}_elevacion.tif') as raster:
        return dw.Tesela('', Window(0, 0, raster.width, raster.height), raster.transform, str(raster.crs))


def plan_teselas(isla, anio):
    base = rejilla_30m(isla)
    return [Tarea(anio, ventana, replace(base, nombre=f'landsat_{ventana.tipo}{ventana.indice:02d}_{isla}_{anio}.tif'))
            for ventana in ventanas_admitidas(anio)]


def contrato_cumplido(datos):
    """Sin observación = NODATA en las 6 bandas y n_obs 0; con observación nunca NODATA."""
    sin_dato = (datos[:6] == NODATA).all(axis=0)
    con_algun_dato = (datos[:6] == NODATA).any(axis=0)
    return bool(((datos[6] == 0) == sin_dato).all() and (sin_dato == con_algun_dato).all())


def tesela_valida(carpeta, tarea):
    tesela = tarea.tesela
    try:
        with rasterio.open(Path(carpeta) / tesela.nombre) as raster:
            forma = (raster.width, raster.height, raster.count)
            if forma != (tesela.ventana.width, tesela.ventana.height, 7) or set(raster.dtypes) != {'int16'}:
                return False
            return contrato_cumplido(raster.read())
    except (OSError, rasterio.errors.RasterioError, ValueError):
        return False


def faltantes(carpeta, isla, anios):
    return [tarea for anio in anios for tarea in plan_teselas(isla, anio) if not tesela_valida(carpeta, tarea)]


def observacion_completa(img):
    """Landsat enmascara bandas sueltas; el diseño exige las 6 bandas finitas, así que se descarta el píxel entero."""
    return img.updateMask(img.mask().reduce(ee.Reducer.min()))


def imagen_ventana(ventana, region, colecciones):
    """Mediana de las observaciones completas de la ventana (reflectancia ×10000) y su número."""
    (anio_i, mes_i), (anio_f, mes_f) = ventana.inicio, ventana.fin
    fin = f'{anio_f + 1}-01-01' if mes_f == 12 else f'{anio_f}-{mes_f + 1:02d}-01'
    coleccion = (ee.ImageCollection(colecciones[0]).merge(ee.ImageCollection(colecciones[1]))
                 .filterBounds(region).filterDate(f'{anio_i}-{mes_i:02d}-01', fin)
                 .map(lambda img: observacion_completa(preparar_landsat(img, BANDAS_LANDSAT))))
    # Sin escenas la mediana no tiene bandas y unmask falla: un relleno enmascarado las fija sin aportar observaciones.
    relleno = ee.Image.constant([0] * 6).rename(list(BANDAS[:6])).updateMask(ee.Image.constant(0))
    coleccion = coleccion.merge(ee.ImageCollection([relleno]))
    mediana = coleccion.median().multiply(10000).round().unmask(NODATA)
    n_obs = coleccion.select('red').count().unmask(0).rename('n_obs')
    return mediana.addBands(n_obs).toInt16()


def respaldar(destino):
    respaldo = destino.with_name(destino.name + '.corrupto')
    numero = 1
    while respaldo.exists():
        respaldo = destino.with_name(f'{destino.name}.corrupto.{numero}')
        numero += 1
    destino.rename(respaldo)


def trozos(tesela):
    return [Window(x, y, min(LADO_TROZO, int(tesela.ventana.width) - x), min(LADO_TROZO, int(tesela.ventana.height) - y))
            for y in range(0, int(tesela.ventana.height), LADO_TROZO)
            for x in range(0, int(tesela.ventana.width), LADO_TROZO)]


def leer_trozo(contenido, trozo, tesela):
    with MemoryFile(contenido) as memoria, memoria.open() as raster:
        esperado = transformar_ventana(trozo, tesela.transformada)
        if (raster.count, raster.width, raster.height, raster.transform) != (7, trozo.width, trozo.height, esperado):
            raise ValueError('El trozo recibido no coincide con la rejilla esperada')
        datos = raster.read()
    if datos.dtype != np.int16 or not contrato_cumplido(datos):
        raise ValueError('El trozo recibido incumple el contrato de nodata o de tipo')
    return datos


def tierra_de_isla(isla):
    """Máscara de tierra en la rejilla de 30 m (AOI rasterizado)."""
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    rejilla = rejilla_30m(isla)
    return mascara_terrestre(RAIZ / cfg['islas']['aoi'][isla], (int(rejilla.ventana.height), int(rejilla.ventana.width)),
                             rejilla.transformada, rejilla.crs)


def hay_tierra(tierra, tesela, trozo):
    fila, columna = int(tesela.ventana.row_off + trozo.row_off), int(tesela.ventana.col_off + trozo.col_off)
    return bool(tierra[fila:fila + int(trozo.height), columna:columna + int(trozo.width)].any())


def trozo_sin_tierra(trozo):
    datos = np.full((7, int(trozo.height), int(trozo.width)), NODATA, dtype=np.int16)
    datos[6] = 0
    return datos


def descargar_trozo_con_espera(imagen, tesela, trozo, dormir=time.sleep):
    """Reintenta los errores de Earth Engine (429 incluido) con espera creciente en vez de perder la tesela."""
    for intento in range(INTENTOS_TROZO):
        try:
            return dw._descargar_trozo(imagen, tesela, trozo)
        except (requests.RequestException, ee.EEException):
            if intento == INTENTOS_TROZO - 1:
                raise
            dormir(ESPERA_BASE_S * 2 ** intento)


def descargar_tesela(imagen, tarea, carpeta, workers=4, tierra=None):
    if workers < 1:
        raise ValueError('workers debe ser positivo')
    carpeta, tesela = Path(carpeta), tarea.tesela
    carpeta.mkdir(parents=True, exist_ok=True)
    destino = carpeta / tesela.nombre
    if tesela_valida(carpeta, tarea):
        return False
    descriptor, nombre_temporal = tempfile.mkstemp(prefix=tesela.nombre + '.', suffix='.parte', dir=carpeta)
    os.close(descriptor)
    temporal = Path(nombre_temporal)
    try:
        with rasterio.open(temporal, 'w', driver='GTiff', width=int(tesela.ventana.width), height=int(tesela.ventana.height),
                           count=7, dtype='int16', nodata=NODATA, crs=tesela.crs, transform=tesela.transformada,
                           tiled=True, blockxsize=256, blockysize=256, compress='LZW') as salida:
            salida.descriptions = descripciones(tarea.ventana)
            lista = trozos(tesela)
            con_tierra = [t for t in lista if tierra is None or hay_tierra(tierra, tesela, t)]
            for trozo in set(lista) - set(con_tierra):
                salida.write(trozo_sin_tierra(trozo), window=trozo)
            with ThreadPoolExecutor(max_workers=workers) as ejecutor:
                for inicio in range(0, len(con_tierra), workers):
                    lote = con_tierra[inicio:inicio + workers]
                    contenidos = ejecutor.map(lambda t: descargar_trozo_con_espera(imagen, tesela, t), lote)
                    for contenido, trozo in zip(contenidos, lote):
                        salida.write(leer_trozo(contenido, trozo, tesela), window=trozo)
        if destino.exists():
            respaldar(destino)
        temporal.rename(destino)
        return True
    finally:
        temporal.unlink(missing_ok=True)


def descargar(isla, anios, carpeta, workers, colecciones):
    ee.Initialize(project=os.environ['EE_PROJECT'])
    region = region_isla(isla, yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text()))
    tierra = tierra_de_isla(isla)
    for (anio, ventana), grupo in groupby(faltantes(carpeta, isla, anios), key=lambda t: (t.anio, t.ventana)):
        imagen = imagen_ventana(ventana, region, colecciones)
        for tarea in grupo:
            descargar_tesela(imagen, tarea, carpeta, workers, tierra)
        print(f'{isla} {anio} {ventana.tipo}{ventana.indice:02d} listo', flush=True)


def main():
    cfg = cargar_config()['compuestos']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('accion', choices=('plan', 'descargar'))
    parser.add_argument('--isla', required=True, choices=dw.REJILLAS)
    parser.add_argument('--anios', nargs='+', type=int)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--carpeta', type=Path, default=RAIZ / cfg['carpeta'])
    args = parser.parse_args()
    anios = args.anios or cfg['anios'][args.isla]
    if args.accion == 'plan':
        for tarea in faltantes(args.carpeta, args.isla, anios):
            print(tarea.tesela.nombre)
    else:
        descargar(args.isla, anios, args.carpeta, args.workers, cfg['colecciones'])


if __name__ == '__main__':
    main()
