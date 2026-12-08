"""Composiciones Landsat de 2016 para Google Earth."""

import argparse
import csv
import math
import os
from datetime import date
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from rasterio.warp import transform_bounds


RAIZ = Path(__file__).resolve().parents[2]
ANIO = 2016
RESOLUCION = 30
LADO_TESELA = 512
SIN_DATO = -9999
BANDAS = ['SR_B4', 'SR_B3', 'SR_B2']


def meses_mas_claros(fracciones, k=3):
    ordenados = sorted((mes for mes in fracciones if mes != 1),
                       key=lambda mes: (-fracciones[mes], mes))
    return sorted(ordenados[:k])


def estirar_rgb(bandas, minimo=0.0, maximo=0.3):
    bandas = np.asarray(bandas)
    if bandas.ndim != 3 or bandas.shape[0] != 3 or maximo <= minimo:
        raise ValueError('Se esperan tres bandas y un intervalo de estiramiento válido.')
    valido = np.isfinite(bandas).all(axis=0)
    valores = np.where(np.isfinite(bandas), bandas, minimo)
    rgb = (np.clip((valores - minimo) / (maximo - minimo), 0, 1) * 255).astype(np.uint8)
    return np.dstack((*rgb, valido.astype(np.uint8) * 255))


def caja_wgs84(transformacion, crs, alto, ancho):
    from rasterio.transform import array_bounds

    oeste, sur, este, norte = transform_bounds(
        crs, 'EPSG:4326', *array_bounds(alto, ancho, transformacion), densify_pts=21)
    return norte, sur, este, oeste


def escribir_kmz(ruta, capas):
    espacio = 'http://www.opengis.net/kml/2.2'
    ET.register_namespace('', espacio)
    raiz = ET.Element(f'{{{espacio}}}kml')
    documento = ET.SubElement(raiz, f'{{{espacio}}}Document')
    nombres = [Path(png).name for _, png, _ in capas]
    if len(set(nombres)) != len(nombres) or 'doc.kml' in nombres:
        raise ValueError('Los nombres de los archivos de las capas deben ser únicos.')
    with ZipFile(ruta, 'w', ZIP_DEFLATED) as archivo:
        for (nombre, png, caja), archivo_png in zip(capas, nombres):
            capa = ET.SubElement(documento, f'{{{espacio}}}GroundOverlay')
            ET.SubElement(capa, f'{{{espacio}}}name').text = nombre
            icono = ET.SubElement(capa, f'{{{espacio}}}Icon')
            ET.SubElement(icono, f'{{{espacio}}}href').text = archivo_png
            limites = ET.SubElement(capa, f'{{{espacio}}}LatLonBox')
            for etiqueta, valor in zip(('north', 'south', 'east', 'west'), caja):
                ET.SubElement(limites, f'{{{espacio}}}{etiqueta}').text = str(valor)
            archivo.write(png, archivo_png)
        archivo.writestr('doc.kml', ET.tostring(raiz, encoding='utf-8', xml_declaration=True))


def compuestos_2016(isla, meses):
    """Descarga enero, los tres meses más claros y las dos temporadas del AOI."""
    import ee
    import yaml
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from shapely.geometry import mapping
    from shapely.ops import transform as transformar
    from pyproj import Transformer

    from darwinet.exportar_gee import mascara_qa
    from galapagos_fewshot.dynamic_world_piloto import _descargar, filtrar_temporada
    from galapagos_fewshot.stage1b_registro import _aoi_proyectada

    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text(encoding='utf-8'))
    comp = cfg['composicion']
    crs = cfg['islas']['crs'][isla]
    aoi = _aoi_proyectada(RAIZ / cfg['islas']['aoi'][isla], crs)
    xmin, ymin, xmax, ymax = aoi.bounds
    izquierda = math.floor(xmin / RESOLUCION) * RESOLUCION
    arriba = math.ceil(ymax / RESOLUCION) * RESOLUCION
    ancho = math.ceil((xmax - izquierda) / RESOLUCION)
    alto = math.ceil((arriba - ymin) / RESOLUCION)
    tr = from_origin(izquierda, arriba, RESOLUCION, RESOLUCION)
    interior = geometry_mask([mapping(aoi)], out_shape=(alto, ancho), transform=tr, invert=True)
    region = ee.Geometry(mapping(transformar(Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform, aoi)))
    coleccion = ee.ImageCollection(comp['sensores'][0])
    for sensor in comp['sensores'][1:]:
        coleccion = coleccion.merge(ee.ImageCollection(sensor))
    coleccion = coleccion.filterBounds(region)

    def preparar(imagen):
        mascara = mascara_qa(imagen.select('QA_PIXEL'), imagen.select('QA_RADSAT'))
        escala = comp['escala']
        return imagen.select(BANDAS).multiply(escala['multiplicador']).add(escala['desplazamiento']).updateMask(mascara)

    def descargar(escenas):
        resultado = np.full((3, alto, ancho), np.nan, dtype=np.float32)
        if not escenas.size().getInfo():
            return resultado
        imagen = escenas.map(preparar).median().unmask(SIN_DATO).toFloat()
        for fila in range(0, alto, LADO_TESELA):
            for columna in range(0, ancho, LADO_TESELA):
                h, w = min(LADO_TESELA, alto - fila), min(LADO_TESELA, ancho - columna)
                datos = _descargar(imagen, crs, tr * tr.translation(columna, fila), LADO_TESELA)
                resultado[:, fila:fila + h, columna:columna + w] = datos[:, :h, :w]
        resultado[resultado == SIN_DATO] = np.nan
        resultado[:, ~interior] = np.nan
        return resultado

    fracciones, imagenes = {}, {}
    for mes in sorted(set(meses) | {1}):
        inicio = date(ANIO, mes, 1)
        fin = date(ANIO + (mes == 12), mes % 12 + 1, 1)
        imagen = descargar(coleccion.filterDate(inicio.isoformat(), fin.isoformat()))
        fracciones[mes] = float(np.isfinite(imagen).all(axis=0).sum() / interior.sum())
        imagenes[mes] = imagen
        conservar = set(meses_mas_claros(fracciones)) | {1}
        for descartado in set(imagenes) - conservar:
            del imagenes[descartado]
    for temporada, fechas in comp['temporadas'].items():
        imagenes[temporada] = descargar(filtrar_temporada(coleccion, ANIO, **fechas))
    return fracciones, imagenes, tr, crs


def _guardar_png(ruta, bandas, transformacion, crs):
    from PIL import Image
    from rasterio.enums import Resampling
    from rasterio.transform import array_bounds
    from rasterio.warp import calculate_default_transform, reproject

    alto, ancho = bandas.shape[1:]
    destino, ancho_dst, alto_dst = calculate_default_transform(
        crs, 'EPSG:4326', ancho, alto, *array_bounds(alto, ancho, transformacion))
    reproyectado = np.full((3, alto_dst, ancho_dst), np.nan, dtype=np.float32)
    for origen, salida in zip(bandas, reproyectado):
        reproject(origen, salida, src_transform=transformacion, src_crs=crs,
                  src_nodata=np.nan, dst_transform=destino, dst_crs='EPSG:4326',
                  dst_nodata=np.nan, resampling=Resampling.nearest)
    Image.fromarray(estirar_rgb(reproyectado), 'RGBA').save(ruta)
    return caja_wgs84(destino, 'EPSG:4326', alto_dst, ancho_dst)


def main(argumentos=None):
    import ee
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', required=True, choices=('san_cristobal', 'isabela'))
    isla = parser.parse_args(argumentos).isla
    carpeta = RAIZ / 'results/visualizacion_google_earth' / isla
    if carpeta.exists() and any(carpeta.iterdir()):
        raise FileExistsError(f'La carpeta de salida no está vacía: {carpeta}')
    load_dotenv(RAIZ / '.env')
    ee.Initialize(project=os.environ['EE_PROJECT'])
    fracciones, imagenes, transformacion, crs = compuestos_2016(isla, range(1, 13))
    elegidos = meses_mas_claros(fracciones)
    carpeta.mkdir(parents=True, exist_ok=True)
    capas = []
    for clave, nombre in [(1, 'enero_2016'), *[(mes, f'mes_{mes:02d}_2016') for mes in elegidos],
                          ('calida', 'mediana_calida_2016'), ('garua', 'mediana_garua_2016')]:
        ruta = carpeta / f'{nombre}.png'
        caja = _guardar_png(ruta, imagenes[clave], transformacion, crs)
        capas.append((nombre, ruta, caja))
    with (carpeta / 'fracciones_claras_2016.csv').open('w', newline='', encoding='utf-8') as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(['mes', 'fraccion_pixeles_claros'])
        escritor.writerows(sorted(fracciones.items()))
    escribir_kmz(carpeta / f'{isla}_2016.kmz', capas)
    (carpeta / 'resumen.md').write_text(
        '# Visualización Landsat 2016\n\n'
        f'Meses más claros, además de enero: {", ".join(map(str, elegidos))}. '
        'Se ordenan por fracción de píxeles del AOI con observaciones válidas tras la máscara QA; '
        'los empates favorecen el mes más temprano. Enero no entra en las medianas estacionales.\n\n'
        'RGB: SR_B4, SR_B3, SR_B2 en reflectancia; estiramiento lineal fijo de 0,0 a 0,3.\n',
        encoding='utf-8')


if __name__ == '__main__':
    main()
