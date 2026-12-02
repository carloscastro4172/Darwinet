"""Inventario de Sentinel-2 sobre las áreas de interés en Earth Engine."""
import io
import json
import os
import urllib.request
from datetime import datetime, timezone

import ee
import matplotlib.pyplot as plt
import numpy as np
import yaml
from dotenv import load_dotenv
from PIL import Image
from shapely.geometry import mapping

from darwinet.aoi import ROOT, leer_aoi


def inicializar():
    load_dotenv(ROOT / '.env')
    ee.Initialize(project=os.environ['EE_PROJECT'])


def cargar_config():
    return yaml.safe_load((ROOT / 'configs/base.yaml').read_text(encoding='utf-8'))


def escenas(region, anio, nube_max):
    return (ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
            .filterBounds(region)
            .filterDate(f'{anio}-02-01', f'{anio}-06-01')
            .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', nube_max)))


def mascara_sin_dato(img):
    scl = img.select('SCL')
    return scl.eq(0).Or(scl.gte(8).And(scl.lte(10)))


def nube_por_escena(region, escala):
    def agregar(img):
        fraccion = mascara_sin_dato(img).reduceRegion(
            ee.Reducer.mean(), region, escala, maxPixels=1e10).get('SCL')
        return img.set('nube_aoi', fraccion)
    return agregar


def compuesta(col, region):
    return (col.map(lambda img: img.updateMask(mascara_sin_dato(img).Not())
                    .select(['B4', 'B3', 'B2']))
            .median().clip(region))


def descargar_png(url):
    with urllib.request.urlopen(url) as respuesta:
        datos = Image.open(io.BytesIO(respuesta.read())).convert('RGBA')
    fondo = Image.new('RGBA', datos.size, (255, 255, 255, 255))
    return np.asarray(Image.alpha_composite(fondo, datos).convert('RGB'))


def graficar(isla, imagen, nubes, metricas):
    fig, (mapa, barras) = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [2, 1]})
    mapa.imshow(imagen)
    mapa.set_title(f'Composición sin nubes, {isla} (Sentinel-2 SR, mediana)')
    mapa.axis('off')
    barras.barh(range(len(nubes)), np.asarray(nubes) * 100, color='#0b5394')
    barras.set_yticks(range(len(nubes)))
    barras.invert_yaxis()
    barras.set_xlabel('Nubes dentro del AOI (%)')
    barras.set_title('Nubosidad por escena')
    fig.suptitle(f'Píxeles válidos: {metricas["fraccion_pixeles_validos"]:.2%} · '
                 f'escenas: {metricas["numero_escenas"]}')
    fig.tight_layout()
    ruta = ROOT / f'results/figures/inventario_{isla}_gee.png'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    return ruta


def inventario(isla, config):
    region = ee.Geometry(mapping(leer_aoi(ROOT / f'data/reference/aoi_{isla}.geojson')))
    opciones = config['inventario']
    escala = 20
    col = escenas(region, opciones['anio'], opciones['nube_max'])
    numero = col.size().getInfo()
    nubes = col.map(nube_por_escena(region, escala)).aggregate_array('nube_aoi').getInfo()
    imagen = compuesta(col, region)
    validos = imagen.mask().reduceRegion(ee.Reducer.mean(), region, escala, maxPixels=1e10).getInfo()
    fraccion_validos = float(next(iter(validos.values())))
    area = region.area(1).divide(1e6).getInfo()
    metricas = {
        'isla': isla,
        'fuente': 'COPERNICUS/S2_SR_HARMONIZED (Google Earth Engine)',
        'area_aoi_km2': round(area, 1),
        'numero_escenas': numero,
        'nube_media_por_escena': round(float(np.mean(nubes)), 4) if nubes else None,
        'nubosidad_por_escena': [round(n, 4) for n in nubes],
        'fraccion_pixeles_validos': round(fraccion_validos, 4),
        'fraccion_sin_dato_aoi': round(1 - fraccion_validos, 4),
        'escala_metrica_m': escala,
        'fecha_ejecucion': datetime.now(timezone.utc).isoformat(),
    }
    ruta = ROOT / f'results/metrics/inventario_{isla}_gee.json'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(metricas, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    url = imagen.visualize(bands=['B4', 'B3', 'B2'], min=0, max=3000).getThumbURL(
        {'region': region, 'dimensions': 1000, 'format': 'png'})
    graficar(isla, descargar_png(url), nubes, metricas)
    return metricas
