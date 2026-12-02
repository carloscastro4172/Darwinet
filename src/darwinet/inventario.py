"""Inventario de Sentinel-2 y composiciones RGB sobre cada isla."""
import json
import math
from pathlib import Path

import numpy as np
import planetary_computer
import rasterio
import yaml
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.windows import Window, transform as window_transform
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import box, mapping, shape

ROOT = Path(__file__).resolve().parents[2]
_FILAS_FRANJA = 256


def buscar_escenas(bbox, anio, nube_max, stac_url):
    """Selecciona escenas del periodo que cubren íntegramente el bbox."""
    busqueda = Client.open(stac_url).search(
        collections=['sentinel-2-l2a'], bbox=bbox,
        datetime=f'{anio}-02-01/{anio}-05-31',
        query={'eo:cloud_cover': {'lte': nube_max}},
    )
    limite = box(*bbox)
    return [item for item in busqueda.items()
            if item.datetime is not None and item.datetime.year == anio
            and 2 <= item.datetime.month <= 5
            and item.properties.get('eo:cloud_cover') is not None
            and item.properties['eo:cloud_cover'] <= nube_max
            and item.geometry is not None and shape(item.geometry).covers(limite)]


def _leer_escena(item, crs, transformacion, dimensiones):
    capas = []
    for banda in ('B04', 'B03', 'B02', 'SCL'):
        href = planetary_computer.sign(item.assets[banda].href)
        with rasterio.open(href) as fuente:
            with WarpedVRT(fuente, crs=crs, transform=transformacion,
                           height=dimensiones[0], width=dimensiones[1],
                           resampling=Resampling.nearest) as vrt:
                capas.append(vrt.read(1, masked=True).astype('float32').filled(np.nan))
    return np.stack(capas[:3]), capas[3]


def componer(escenas, crs, transformacion, dimensiones, mascara_aoi):
    """Mediana sin nubes; fracciones calculadas únicamente dentro del AOI."""
    if not escenas or not mascara_aoi.any():
        raise ValueError('No hay escenas o píxeles dentro del AOI.')
    from warnings import catch_warnings, simplefilter

    total_nubes = np.zeros(len(escenas), dtype=np.int64)
    total_observaciones = np.zeros(len(escenas), dtype=np.int64)
    total_observado = total_sin_valor = total_valido = 0
    composicion = np.full((3, *dimensiones), np.nan, dtype=np.float32)
    for inicio in range(0, dimensiones[0], _FILAS_FRANJA):
        alto = min(_FILAS_FRANJA, dimensiones[0] - inicio)
        franja = slice(inicio, inicio + alto)
        transform_franja = window_transform(Window(0, inicio, dimensiones[1], alto), transformacion)
        imagenes = []
        observado_franja = np.zeros((alto, dimensiones[1]), dtype=bool)
        for i, item in enumerate(escenas):
            rgb, scl = _leer_escena(item, crs, transform_franja, (alto, dimensiones[1]))
            observado = mascara_aoi[franja] & np.isfinite(scl) & (scl != 0) & np.isfinite(rgb).all(axis=0)
            nube = observado & np.isin(scl, [8, 9, 10])
            total_observaciones[i] += observado.sum()
            total_nubes[i] += nube.sum()
            observado_franja |= observado
            imagenes.append(np.where((observado & ~nube)[None, :, :], rgb, np.nan))
        with catch_warnings():
            simplefilter('ignore', RuntimeWarning)
            composicion[:, franja, :] = np.nanmedian(np.stack(imagenes), axis=0)
        valido = np.isfinite(composicion[:, franja, :]).all(axis=0)
        total_observado += observado_franja.sum()
        total_sin_valor += (observado_franja & ~valido).sum()
        total_valido += valido.sum()
        del imagenes
    if (total_observaciones == 0).any():
        raise ValueError('Una escena no tiene datos válidos dentro del AOI.')
    nubes = (total_nubes / total_observaciones).tolist()
    metricas = {
        'numero_escenas': len(escenas),
        'nubosidad_por_escena': nubes,
        'nube_media_por_escena': float(np.mean(nubes)),
        'fraccion_nube_composicion': float(total_sin_valor / total_observado),
        'fraccion_pixeles_validos': float(total_valido / mascara_aoi.sum()),
    }
    return composicion, metricas


def generar_inventario(isla, config=None):
    """Genera la composición y guarda las métricas de una isla."""
    if config is None:
        config = yaml.safe_load((ROOT / 'configs/base.yaml').read_text())
    referencias = config['referencias']
    bbox = referencias['islas'][isla]['bbox']
    ruta_aoi = ROOT / f'data/reference/aoi_{isla}.geojson'
    if ruta_aoi.exists():
        contenido = json.loads(ruta_aoi.read_text())
        geometria = shape(contenido['geometry'] if contenido.get('type') == 'Feature' else contenido)
    else:
        raise FileNotFoundError(f'No existe el AOI de {isla}: {ruta_aoi}')
    escenas = buscar_escenas(bbox, config['inventario']['anio'], config['inventario']['nube_max'], referencias['stac_url'])
    if not escenas:
        raise ValueError(f'No hay escenas que cubran el bbox de {isla}.')
    lon, lat = geometria.centroid.x, geometria.centroid.y
    zona = int((lon + 180) // 6) + 1
    crs = f'EPSG:{(32700 if lat < 0 else 32600) + zona}'
    xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', crs, *geometria.bounds, densify_pts=21)
    resolucion = referencias['resolucion_m']
    transformacion = from_origin(xmin, ymax, resolucion, resolucion)
    dimensiones = (math.ceil((ymax - ymin) / resolucion), math.ceil((xmax - xmin) / resolucion))
    geom = transform_geom('EPSG:4326', crs, mapping(geometria))
    mascara = geometry_mask([geom], out_shape=dimensiones, transform=transformacion, invert=True)
    rgb, metricas = componer(escenas, crs, transformacion, dimensiones, mascara)
    ruta = ROOT / f'results/metrics/inventario_{isla}.json'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(metricas, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return rgb, metricas
