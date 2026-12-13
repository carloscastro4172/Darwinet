"""Exportación y análisis local de conteos mensuales de Dynamic World."""

import calendar
import json
from pathlib import Path

import ee
import numpy as np
import rasterio

from galapagos_fewshot.dynamic_world_piloto import filtrar_temporada


RAIZ = Path(__file__).resolve().parents[2]


def _clases():
    import yaml
    with (RAIZ / 'configs/stage1b.yaml').open(encoding='utf-8') as archivo:
        return yaml.safe_load(archivo)['dw_mensual']['clases']


def meses(inicio, fin):
    desde = int(inicio[:4]) * 12 + int(inicio[5:7]) - 1
    hasta = int(fin[:4]) * 12 + int(fin[5:7]) - 1
    return [(n // 12, n % 12 + 1) for n in range(desde, hasta + 1)]


def nombres_bandas():
    return [f'm{mes:02d}_{clase}' for mes in range(1, 13) for clase in _clases()]


def imagen_conteos(coleccion, anio, clases):
    bandas = []
    for mes in range(1, 13):
        ultimo = calendar.monthrange(anio, mes)[1]
        mensual = filtrar_temporada(coleccion, anio, f'{mes:02d}-01', f'{mes:02d}-{ultimo:02d}')
        for codigo, clase in enumerate(clases):
            nombre = f'm{mes:02d}_{clase}'
            etiquetas = mensual.map(lambda imagen: imagen.select('label').eq(codigo).unmask(0).toUint8())
            ceros = ee.Image.constant(0).toUint8().rename('label')
            suma = ee.ImageCollection.fromImages([ceros]).merge(etiquetas).sum().unmask(0, False).toUint8()
            error = ee.Image.constant(ee.Number.parse('desbordamiento_uint8_mas_de_255_escenas')).toUint8().rename('label')
            bandas.append(ee.Image(ee.Algorithms.If(mensual.size().lte(255), suma, error)).rename(nombre))
    return ee.Image.cat(bandas)


def region_isla(isla, cfg):
    ruta = RAIZ / cfg['islas']['aoi'][isla]
    with ruta.open(encoding='utf-8') as archivo:
        contenido = json.load(archivo)
    if contenido['type'] == 'FeatureCollection':
        from shapely.geometry import shape, mapping
        from shapely.ops import unary_union
        geometria = mapping(unary_union([shape(f['geometry']) for f in contenido['features']]))
    else:
        geometria = contenido['geometry'] if contenido['type'] == 'Feature' else contenido
    return ee.Geometry(geometria)


def lanzar_tarea(isla, anio, cfg):
    ajuste = cfg['dw_mensual']
    region = region_isla(isla, cfg)
    coleccion = ee.ImageCollection(ajuste['coleccion']).filterBounds(region)
    nombre = f'dw_mensual_{isla}_{anio}'
    return ee.batch.Export.image.toDrive(image=imagen_conteos(coleccion, anio, ajuste['clases']),
                                         description=nombre, folder=ajuste['carpeta_drive'],
                                         fileNamePrefix=nombre, region=region,
                                         crs=cfg['islas']['crs'][isla], scale=ajuste['escala_m'],
                                         maxPixels=10**13)


def leer_anio(ruta):
    with rasterio.open(ruta) as raster:
        if raster.count != 108:
            raise ValueError(f'Se requieren 108 bandas; se encontraron {raster.count}.')
        if any(dtype != 'uint8' for dtype in raster.dtypes):
            raise ValueError('Las bandas deben ser uint8.')
        datos = raster.read()
    return datos.reshape(12, 9, *datos.shape[1:])


def graficar_local(raiz, cfg):
    """Lee los años disponibles y guarda cuatro figuras y métricas por isla."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap

    raiz = Path(raiz)
    config = cfg['dw_mensual']
    calendario = set(meses(config['inicio'], config['fin']))
    colores = ['#419bdf', '#397d49', '#88b053', '#7a87c6', '#e49635',
               '#dfc35a', '#c4281b', '#a59b8f', '#b39fe1']
    figuras = []
    for isla in config['islas']:
        archivos = sorted((raiz / 'data/raw/dw_mensual').glob(f'dw_mensual_{isla}_????.tif'))
        if not archivos:
            continue
        filas, ejemplo = [], None
        for archivo in archivos:
            anio = int(archivo.stem[-4:])
            datos = leer_anio(archivo)
            for mes, conteos in enumerate(datos, 1):
                if (anio, mes) not in calendario:
                    continue
                total = conteos.sum(axis=0, dtype=np.uint16)
                suma = conteos.sum(axis=(1, 2), dtype=np.uint64)
                denominador = int(suma.sum())
                filas.append({'anio': anio, 'mes': mes, 'mediana_escenas': float(np.median(total)),
                              'fraccion_sin_escenas': float(np.mean(total == 0)),
                              'fracciones_clase': (suma / denominador).tolist() if denominador else [None] * len(config['clases'])})
                if ejemplo is None and denominador:
                    ejemplo = (anio, mes, np.ma.masked_where(total == 0, conteos.argmax(axis=0)))
        if not filas:
            continue
        destino = raiz / 'results/figures'
        metricas = raiz / 'results/metrics'
        rutas = [destino / f'dw_mensual_{isla}_{nombre}.png' for nombre in ('escenas', 'clases', 'sin_escenas', 'mapa')]
        ruta_json = metricas / f'dw_mensual_{isla}.json'
        destino.mkdir(parents=True, exist_ok=True)
        metricas.mkdir(parents=True, exist_ok=True)
        anios = sorted({fila['anio'] for fila in filas})
        calor = np.full((len(anios), 12), np.nan)
        for fila in filas:
            calor[anios.index(fila['anio']), fila['mes'] - 1] = fila['mediana_escenas']
        fig, ax = plt.subplots(figsize=(12, 5))
        im = ax.imshow(calor, aspect='auto', interpolation='nearest')
        ax.set(xticks=range(12), xticklabels=range(1, 13), yticks=range(len(anios)), yticklabels=anios, xlabel='Mes', ylabel='Año', title=f'{isla}: mediana de escenas')
        fig.colorbar(im, ax=ax, label='Escenas')
        figuras.append(fig)
        fechas = [f"{f['anio']}-{f['mes']:02d}" for f in filas]
        x = np.arange(len(filas))
        fig, ax = plt.subplots(figsize=(13, 5))
        for i, clase in enumerate(config['clases']):
            ax.plot(x, [f['fracciones_clase'][i] for f in filas], label=clase, color=colores[i])
        ax.set(ylabel='Fracción de conteos', title=f'{isla}: clases por mes', ylim=(0, 1))
        ax.legend(ncol=3)
        figuras.append(fig)
        fig, ax = plt.subplots(figsize=(13, 4))
        ax.plot(x, [f['fraccion_sin_escenas'] for f in filas])
        ax.set(ylabel='Fracción de píxeles', title=f'{isla}: píxeles sin escenas', ylim=(0, 1))
        figuras.append(fig)
        for ax in (figuras[-2].axes[0], figuras[-1].axes[0]):
            marcas = x[::12]
            ax.set_xticks(marcas, [fechas[i] for i in marcas], rotation=45)
        fig, ax = plt.subplots(figsize=(9, 7))
        if ejemplo is None:
            ax.text(0.5, 0.5, 'No hay escenas disponibles', ha='center', va='center', transform=ax.transAxes)
        else:
            im = ax.imshow(ejemplo[2], cmap=ListedColormap(colores), norm=BoundaryNorm(np.arange(10) - .5, 9))
            barra = fig.colorbar(im, ax=ax, ticks=range(9))
            barra.ax.set_yticklabels(config['clases'])
            ax.set_title(f'{isla}: clase más frecuente, {ejemplo[0]}-{ejemplo[1]:02d}')
        figuras.append(fig)
        for figura, ruta in zip(figuras[-4:], rutas):
            figura.tight_layout()
            figura.savefig(ruta, dpi=150)
        ruta_json.write_text(json.dumps(filas, ensure_ascii=False, indent=2), encoding='utf-8')
    return figuras
