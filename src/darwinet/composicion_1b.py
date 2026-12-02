"""Planifica y exporta los compuestos Landsat de la etapa 1b."""
import argparse
import csv
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from itertools import islice, product
from pathlib import Path

import ee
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
from darwinet.exportar_gee import mascara_qa
from galapagos_fewshot import NODATA
from galapagos_fewshot.stage1b_config import cargar

BANDAS = ('blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'n_obs', 'land')


def ventana(anio, temporada, cfg):
    if temporada not in ('calida', 'garua'):
        raise ValueError(f'temporada desconocida: {temporada}')
    fechas = cfg['composicion']['temporadas'][temporada]
    inicio = date.fromisoformat(f"{anio}-{fechas['inicio']}")
    fin = date.fromisoformat(f"{anio}-{fechas['fin']}") + timedelta(days=1)
    return inicio.isoformat(), fin.isoformat()


def plan(cfg):
    return list(product(cfg['islas']['crs'], cfg['composicion']['anios_exportados'],
                        cfg['composicion']['temporadas']))


def rejilla(limites, paso):
    xmin, ymin, xmax, ymax = limites
    izquierda, arriba = math.floor(xmin / paso) * paso, math.ceil(ymax / paso) * paso
    return (from_origin(izquierda, arriba, paso, paso),
            math.ceil((xmax - izquierda) / paso), math.ceil((arriba - ymin) / paso))


def construir_imagen(geom, anio, temporada, cfg):
    comp = cfg['composicion']

    def preparar(img):
        mascara = mascara_qa(img.select('QA_PIXEL'), img.select('QA_RADSAT'))
        escala = comp['escala']
        return (img.select(comp['bandas'], list(BANDAS[:6]))
                .multiply(escala['multiplicador']).add(escala['desplazamiento'])
                .updateMask(mascara))

    sensores = iter(comp['sensores'])
    coleccion = ee.ImageCollection(next(sensores))
    for sensor in sensores:
        coleccion = coleccion.merge(ee.ImageCollection(sensor))
    coleccion = coleccion.filterBounds(geom).filterDate(*ventana(anio, temporada, cfg)).map(preparar)
    tierra = (ee.ImageCollection(comp['tierra']['dem_gee']).select('DEM').mosaic()
              .unmask(0).gt(comp['tierra']['umbral_elevacion_m']).rename('land'))
    reflectancia = coleccion.median().multiply(10000).round()
    n_obs = coleccion.select('red').count().unmask(0).rename('n_obs')
    return ee.Image.cat([reflectancia, n_obs, tierra]).unmask(NODATA).toInt16().rename(list(BANDAS)), coleccion


def _descargar(imagen, crs, transformacion, ventana_tesela):
    tr = window_transform(ventana_tesela, transformacion)
    url = imagen.getDownloadURL({'crs': crs, 'crs_transform': list(tr)[:6],
                                 'dimensions': [int(ventana_tesela.width), int(ventana_tesela.height)],
                                 'format': 'GEO_TIFF'})
    for intento in range(3):
        try:
            respuesta = requests.get(url, timeout=300)
            respuesta.raise_for_status()
            break
        except requests.RequestException:
            if intento == 2:
                raise
            time.sleep(2 ** intento)
    with MemoryFile(respuesta.content) as memoria, memoria.open() as src:
        return src.read()


def exportar_todo(cfg, islas, anios, temporadas, raiz):
    raiz = Path(raiz)
    referencias = yaml.safe_load((raiz / 'configs/base.yaml').read_text())['referencias']
    paso = referencias['resolucion_m'] * referencias['factor_remuestreo']
    salida = raiz / 'data/interim/1b'
    reporte = raiz / 'results/stage1b_exportacion/exportacion.csv'
    campos = ('isla', 'anio', 'temporada', 'escenas', 'pixeles_aoi', 'fraccion_tierra', 'ruta')
    registros = {}
    if reporte.exists():
        with reporte.open(newline='', encoding='utf-8') as archivo:
            registros = {(r['isla'], int(r['anio']), r['temporada']): r for r in csv.DictReader(archivo)}
    rutas, conteos = [], {}
    inicializado = False
    for isla, anio, temporada in product(islas, anios, temporadas):
        clave = (isla, anio, temporada)
        ruta = salida / f'{isla}_{anio}_{temporada}.tif'
        temporal = ruta.with_suffix('.part.tif')
        if temporal.exists():
            raise FileExistsError(f'Existe una exportación parcial: {temporal}')
        if ruta.exists():
            print(f'Ya existe, se omite: {ruta}', flush=True)
            rutas.append(ruta)
            conteos[clave] = int(registros[clave]['escenas']) if clave in registros and registros[clave]['escenas'] else None
            continue
        poligono = leer_aoi(raiz / cfg['islas']['aoi'][isla])
        crs = cfg['islas']['crs'][isla]
        limites = transform_bounds('EPSG:4326', crs, *poligono.bounds, densify_pts=21)
        transformacion, ancho, alto = rejilla(limites, paso)
        if not inicializado:
            ee.Initialize(project=os.environ['EE_PROJECT'])
            inicializado = True
        imagen, coleccion = construir_imagen(ee.Geometry(mapping(poligono)), anio, temporada, cfg)
        escenas = coleccion.size().getInfo()
        if not escenas:
            raise ValueError(f'No se encontraron escenas Landsat para {clave}')
        print(f'{isla} {anio} {temporada}: escenas {escenas}', flush=True)
        geom_crs = transform_geom('EPSG:4326', crs, mapping(poligono))
        teselas = (Window(columna, fila, min(512, ancho - columna), min(512, alto - fila))
                   for fila in range(0, alto, 512) for columna in range(0, ancho, 512))
        salida.mkdir(parents=True, exist_ok=True)
        tierra = interior = 0
        with temporal.open('xb'):
            pass
        with rasterio.open(temporal, 'w', driver='GTiff', height=alto, width=ancho, count=8,
                           dtype='int16', crs=crs, transform=transformacion, nodata=NODATA, compress='lzw') as dst:
            dst.descriptions = BANDAS
            with ThreadPoolExecutor(max_workers=8) as ejecutor:
                while lote := list(islice(teselas, 8)):
                    futuros = [ejecutor.submit(_descargar, imagen, crs, transformacion, tesela)
                               for tesela in lote]
                    for ventana_tesela, futuro in zip(lote, futuros):
                        datos = futuro.result()
                        tr = window_transform(ventana_tesela, transformacion)
                        dentro = geometry_mask([geom_crs], out_shape=datos.shape[1:], transform=tr, invert=True)
                        datos[:6, ~dentro] = NODATA
                        datos[6:, ~dentro] = 0
                        tierra += int(((datos[7] == 1) & dentro).sum())
                        interior += int(dentro.sum())
                        dst.write(datos, window=ventana_tesela)
        if not interior:
            raise ValueError(f'El AOI no contiene píxeles: {isla}')
        temporal.rename(ruta)
        fraccion = tierra / interior
        print(f'Área AOI (km²): {interior * paso**2 / 1e6:.3f}; fracción tierra: {fraccion:.6f}', flush=True)
        rutas.append(ruta)
        conteos[clave] = escenas
        registros[clave] = dict(zip(campos, (isla, anio, temporada, escenas, interior, fraccion, str(ruta))))
        reporte.parent.mkdir(parents=True, exist_ok=True)
        with reporte.open('w', newline='', encoding='utf-8') as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=campos)
            escritor.writeheader()
            escritor.writerows(registros.values())
    return rutas, conteos


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ejecutar', action='store_true')
    args = parser.parse_args()
    cfg = cargar(ROOT / 'configs/stage1b.yaml')
    if args.ejecutar:
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env')
        exportar_todo(cfg, cfg['islas']['crs'], cfg['composicion']['anios_exportados'],
                      cfg['composicion']['temporadas'], ROOT)
    else:
        for isla, anio, temporada in plan(cfg):
            inicio, fin = ventana(anio, temporada, cfg)
            print(f'{isla} {anio} {temporada}: {inicio} a {fin} (exclusivo)')


if __name__ == '__main__':
    main()
