"""Lectura, validación y selección interactiva del área de interés."""
import json
from pathlib import Path

import yaml
from shapely.geometry import box, mapping, shape
from shapely.geometry.base import BaseGeometry

ROOT = Path(__file__).resolve().parents[2]


def validar_aoi(geometria):
    if isinstance(geometria, dict):
        if geometria.get('type') == 'Feature':
            geometria = geometria.get('geometry')
        geometria = shape(geometria)
    if not isinstance(geometria, BaseGeometry) or geometria.geom_type != 'Polygon' or geometria.is_empty or not geometria.is_valid:
        raise ValueError('El AOI debe ser un Polygon válido y no vacío.')
    config = yaml.safe_load((ROOT / 'configs/base.yaml').read_text())
    if not box(*config['referencias']['bbox_archipielago']).covers(geometria):
        raise ValueError('El AOI debe estar dentro del archipiélago.')
    return geometria


def leer_aoi(ruta):
    contenido = json.loads(Path(ruta).read_text())
    return validar_aoi(contenido)


def guardar_aoi(geometria, ruta, sobrescribir=False):
    geometria = validar_aoi(geometria)
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open('w' if sobrescribir else 'x', encoding='utf-8') as archivo:
        json.dump({'type': 'Feature', 'properties': {}, 'geometry': mapping(geometria)}, archivo)


def poligono_desde_dem(isla, config):
    """Extrae el componente terrestre que contiene la semilla de la isla."""
    import math
    from scipy.ndimage import label
    from rasterio.features import shapes
    from rasterio.transform import from_origin, rowcol
    from rasterio.warp import transform, transform_bounds, transform_geom
    from shapely.ops import unary_union
    from darwinet.referencias import _leer_capa, _teselas

    lon, lat = config['islas'][isla]['semilla']
    zona = int((lon + 180) // 6) + 1
    crs = f'EPSG:{32700 + zona if lat < 0 else 32600 + zona}'
    bbox = config['bbox_archipielago']
    xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', crs, *bbox, densify_pts=21)
    resolucion = config['resolucion_m'] * config['factor_remuestreo']
    rejilla = from_origin(xmin, ymax, resolucion, resolucion)
    dimensiones = (math.ceil((ymax - ymin) / resolucion), math.ceil((xmax - xmin) / resolucion))
    urls, = _teselas(config, bbox, nombres=('dem',))
    dem = _leer_capa(urls, crs, rejilla, dimensiones)
    tierra = dem > config['dem']['elevacion_mar_m']
    del dem
    x, y = transform('EPSG:4326', crs, [lon], [lat])
    fila, columna = rowcol(rejilla, x[0], y[0])
    if not (0 <= fila < dimensiones[0] and 0 <= columna < dimensiones[1]) or not tierra[fila, columna]:
        raise ValueError('La semilla cae en el mar o fuera del DEM.')
    componentes, _ = label(tierra)
    mascara = componentes == componentes[fila, columna]
    del componentes, tierra
    geometrias = [shape(geom) for geom, valor in shapes(mascara.astype('uint8'), mask=mascara, transform=rejilla) if valor == 1]
    poligono = unary_union(geometrias).simplify(config['tolerancia_simplificacion_m'], preserve_topology=True)
    return validar_aoi(shape(transform_geom(crs, 'EPSG:4326', mapping(poligono))))


def mostrar_selector(ruta, propuesta=None):
    """Muestra el mapa; guardar o reemplazar requiere pulsar el botón."""
    from IPython.display import display
    import ipywidgets as widgets
    from ipyleaflet import Map, DrawControl, GeoJSON, basemaps

    ruta = Path(ruta)
    mapa = Map(center=(-0.5, -91.1), zoom=8, basemap=basemaps.Esri.WorldImagery)
    dibujo = DrawControl(polyline={}, circle={}, circlemarker={}, rectangle={}, marker={})
    mapa.add(dibujo)
    if ruta.exists():
        mapa.add(GeoJSON(data=json.loads(ruta.read_text())))
    if propuesta is not None:
        mapa.add(GeoJSON(data={'type': 'Feature', 'properties': {}, 'geometry': mapping(validar_aoi(propuesta))}, name='Propuesta DEM'))
    aviso = widgets.HTML(value='Confirme la propuesta o dibuje una corrección.' if propuesta is not None else 'Dibuje un polígono y confirme para guardarlo.')
    boton = widgets.Button(description='Confirmar AOI')
    seleccion = {'geojson': mapping(propuesta) if propuesta is not None else None}

    def al_dibujar(target, action, geo_json):
        if action in ('created', 'edited'):
            seleccion['geojson'] = geo_json
        elif action == 'deleted':
            seleccion['geojson'] = mapping(propuesta) if propuesta is not None else None

    def al_confirmar(_):
        if seleccion['geojson'] is None:
            aviso.value = 'Dibuje un polígono antes de confirmar.'
            return
        try:
            guardar_aoi(seleccion['geojson'], ruta, sobrescribir=ruta.exists())
            aviso.value = f'AOI guardado en {ruta}.'
        except (ValueError, OSError, TypeError) as error:
            aviso.value = f'No se pudo guardar el AOI: {error}'

    dibujo.on_draw(al_dibujar)
    boton.on_click(al_confirmar)
    display(mapa, boton, aviso)


def inventario_isla(isla='isabela', regenerar=False):
    """Presenta el selector y, si existe un AOI, calcula y muestra referencias."""
    from IPython.display import display, Image
    ruta = ROOT / f'data/reference/aoi_{isla}.geojson'
    try:
        config = yaml.safe_load((ROOT / 'configs/base.yaml').read_text())['referencias']
        propuesta = None if ruta.exists() else poligono_desde_dem(isla, config)
        mostrar_selector(ruta, propuesta)
    except ImportError as error:
        if error.name != 'ipyleaflet':
            raise
        print('Aviso: instale ipyleaflet para dibujar el AOI en el mapa.')
    if not ruta.exists():
        print(f'Aviso: no existe {ruta}. Confirme el polígono para generar referencias.')
        return
    from darwinet.referencias import generar_referencias
    metricas = generar_referencias(isla, regenerar=regenerar)
    display(Image(filename=str(ROOT / f'results/figures/referencias_{isla}.png')))
    display(metricas)
