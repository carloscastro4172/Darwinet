"""Referencias de cobertura obtenidas por acuerdo entre productos categóricos."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import rasterio
import yaml
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.geometry import mapping

from darwinet.aoi import ROOT, leer_aoi


def mapear_clases(datos, mapeo):
    salida = np.zeros(datos.shape, dtype='uint8')
    for origen, destino in mapeo.items():
        salida[datos == int(origen)] = destino
    return salida


def acuerdo_clases(worldcover, esri):
    return np.where((worldcover == esri) & (worldcover != 0), worldcover, 0).astype('uint8')


def mayoria_30m(datos, umbral):
    if datos.ndim != 2 or datos.shape[0] % 3 or datos.shape[1] % 3:
        raise ValueError('La rejilla debe tener dimensiones múltiplos de tres.')
    bloques = datos.reshape(datos.shape[0] // 3, 3, datos.shape[1] // 3, 3)
    resultado = np.zeros((datos.shape[0] // 3, datos.shape[1] // 3), dtype='uint8')
    for clase in (1, 2, 3):
        resultado[(bloques == clase).sum(axis=(1, 3)) >= umbral] = clase
    return resultado


def calcular_metricas(wc, esri, acuerdo, reducido, mascara10, mascara30, oceano, esri_crudo):
    nombres = ('suelo_roca', 'vegetacion', 'agua')
    comunes = mascara10 & (wc != 0) & (esri != 0)
    alto, ancho = mascara30.shape
    oceano30 = oceano.reshape(alto, mascara10.shape[0] // alto, ancho, mascara10.shape[1] // ancho).any(axis=(1, 3))
    tierra10 = mascara10 & ~oceano
    tierra30 = mascara30 & ~oceano30
    sin_dato = tierra10 & (acuerdo == 0)
    nube = sin_dato & (esri_crudo == 10)
    origen = sin_dato & ~nube & ((wc == 0) | (esri == 0))
    desacuerdo = sin_dato & ~nube & ~origen & (wc != esri)
    conteos = {'nube_esri': int(nube.sum()), 'origen': int(origen.sum()),
               'desacuerdo': int(desacuerdo.sum())}
    excluidos = int((oceano & mascara10).sum())
    if sum(conteos.values()) + excluidos != int(((acuerdo == 0) & mascara10).sum()):
        raise ValueError('El desglose de píxeles sin dato no cuadra con el total.')
    porcentajes = {f"porcentaje_sin_dato_{'nube' if causa == 'nube_esri' else causa}_10m":
                   float(100 * cantidad / tierra10.sum()) if tierra10.any() else None
                   for causa, cantidad in conteos.items()}
    return {
        **{f'sin_dato_{causa}_10m': cantidad for causa, cantidad in conteos.items()},
        **porcentajes,
        'excluidos_oceano_10m': excluidos,
        'antes_10m': {nombre: int(((acuerdo == i) & mascara10).sum()) for i, nombre in enumerate(nombres, 1)},
        'despues_30m': {nombre: int(((reducido == i) & mascara30).sum()) for i, nombre in enumerate(nombres, 1)},
        # El porcentaje total de sin dato incluye el océano excluido.
        'porcentaje_sin_dato_10m': float(100 * ((acuerdo == 0) & mascara10).sum() / mascara10.sum()) if mascara10.any() else None,
        'porcentaje_sin_dato_30m': float(100 * ((reducido == 0) & mascara30).sum() / mascara30.sum()) if mascara30.any() else None,
        'porcentaje_sin_dato_tierra_10m': float(100 * ((acuerdo == 0) & tierra10).sum() / tierra10.sum()) if tierra10.any() else None,
        'porcentaje_sin_dato_tierra_30m': float(100 * ((reducido == 0) & tierra30).sum() / tierra30.sum()) if tierra30.any() else None,
        'porcentaje_acuerdo': float(100 * ((wc == esri) & comunes).sum() / comunes.sum()) if comunes.any() else None,
        'pixeles_comparables_10m': int(comunes.sum()),
    }


def _teselas(config, bbox, nombres=('worldcover', 'esri', 'dem')):
    from pystac_client import Client
    import planetary_computer

    cliente = Client.open(config['stac_url'])
    capas = []
    for nombre in nombres:
        producto = config[nombre]
        filtros = {'collections': [producto['coleccion']], 'bbox': bbox}
        if nombre != 'dem':
            filtros['datetime'] = f"{producto['anio']}-01-01/{producto['anio']}-12-31"
        items = list(cliente.search(**filtros).items())
        if nombre == 'worldcover':
            items = [i for i in items if i.properties.get('esa_worldcover:version', producto['version']) == producto['version']]
        if not items:
            raise ValueError(f'No se encontraron teselas para {nombre}.')
        capas.append([planetary_computer.sign(i.assets['map' if nombre == 'worldcover' else 'data'].href) for i in items])
    return capas


def _leer_capa(urls, crs, transform, dimensiones):
    resultado = np.full(dimensiones, np.nan, dtype='float32')
    for url in urls:
        with rasterio.open(url) as fuente:
            temporal = np.full(dimensiones, np.nan, dtype='float32')
            reproject(source=rasterio.band(fuente, 1), destination=temporal,
                      src_transform=fuente.transform, src_crs=fuente.crs, src_nodata=fuente.nodata,
                      dst_transform=transform, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.nearest)
            valido = ~np.isnan(temporal)
            resultado[valido] = temporal[valido]
    return resultado


def generar_referencias(isla='isabela', raiz=ROOT, regenerar=False):
    raiz = Path(raiz)
    config = yaml.safe_load((raiz / 'configs/base.yaml').read_text())['referencias']
    ruta_aoi = raiz / f'data/reference/aoi_{isla}.geojson'
    poligono = leer_aoi(ruta_aoi)
    contenido_hash = json.dumps({'aoi': mapping(poligono), 'referencias': config}, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
    huella = hashlib.sha256(contenido_hash.encode('utf-8')).hexdigest()
    raster = raiz / f'data/reference/referencias_{isla}_30m.tif'
    ruta_metricas = raiz / f'results/metrics/referencias_{isla}.json'
    figura = raiz / f'results/figures/referencias_{isla}.png'
    if not regenerar and all(ruta.is_file() for ruta in (raster, ruta_metricas, figura)):
        try:
            metricas = json.loads(ruta_metricas.read_text(encoding='utf-8'))
            if isinstance(metricas, dict) and metricas.get('hash_aoi_referencias_sha256') == huella:
                return metricas
        except (ValueError, OSError):
            pass
    centro = poligono.centroid
    zona = int((centro.x + 180) // 6) + 1
    crs = f'EPSG:{32700 + zona if centro.y < 0 else 32600 + zona}'
    xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', crs, *poligono.bounds, densify_pts=21)
    resolucion = config['resolucion_m']
    factor = config['factor_remuestreo']
    paso = resolucion * factor
    izquierda, arriba = math.floor(xmin / paso) * paso, math.ceil(ymax / paso) * paso
    ancho, alto = math.ceil((xmax - izquierda) / paso), math.ceil((arriba - ymin) / paso)
    transform10 = from_origin(izquierda, arriba, resolucion, resolucion)
    dimensiones = (alto * factor, ancho * factor)
    from rasterio.warp import transform_geom
    geom = transform_geom('EPSG:4326', crs, mapping(poligono))
    mascara10 = geometry_mask([geom], out_shape=dimensiones, transform=transform10, invert=True)
    mascara30 = mascara10.reshape(alto, factor, ancho, factor).any(axis=(1, 3))
    if not mascara10.any():
        raise ValueError('El AOI no contiene centros de píxeles de 10 m.')
    urls_wc, urls_esri, urls_dem = _teselas(config, poligono.bounds)
    wc = mapear_clases(_leer_capa(urls_wc, crs, transform10, dimensiones), config['worldcover']['mapeo'])
    esri_crudo = _leer_capa(urls_esri, crs, transform10, dimensiones)
    esri = mapear_clases(esri_crudo, config['esri']['mapeo'])
    acuerdo = np.where(mascara10, acuerdo_clases(wc, esri), 0).astype('uint8')
    dem = _leer_capa(urls_dem, crs, transform10, dimensiones)
    oceano = (acuerdo == 3) & (dem <= config['dem']['elevacion_mar_m'])
    acuerdo[oceano] = 0
    reducido = mayoria_30m(acuerdo, config['umbral_mayoria'])
    metricas = calcular_metricas(wc, esri, acuerdo, reducido, mascara10, mascara30, oceano, esri_crudo)
    metricas['hash_aoi_referencias_sha256'] = huella
    for ruta in (raster, ruta_metricas, figura):
        ruta.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(raster, 'w', driver='GTiff', height=alto, width=ancho, count=1, dtype='uint8', crs=crs, transform=from_origin(izquierda, arriba, paso, paso), nodata=0, compress='lzw') as destino:
        destino.write(reducido, 1)
    from darwinet.plots import graficar_referencias
    graficar_referencias(reducido, wc, esri, mascara10, metricas, figura)
    ruta_metricas.write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding='utf-8')
    return metricas
