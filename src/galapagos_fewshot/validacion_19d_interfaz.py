"""Interfaz de una pantalla para revisar casos ciegos de la etapa 19D."""

from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import warnings

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds, from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as reproyectar_coordenadas

from .validacion_19d import (
    CLASES_DW, COLORES_DW, RAIZ, Sesion19D, cargar_configuracion,
    catalogo_wayback, metadatos_wayback,
)

BANDAS_S2 = ('B02', 'B03', 'B04', 'B08', 'B8A', 'B11', 'B12')
BANDAS_LANDSAT = ('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
NOMBRES_CAPAS = ('RGB', 'Falso color NIR', 'NDVI', 'NDWI', 'MNDWI', 'NDBI', 'NDMI', 'BSI')
MASCARA_S2 = (0, 3, 8, 9, 10, 11)


def _razon(a, b):
    return np.divide(a - b, a + b, out=np.full_like(a, np.nan, dtype=float), where=(a + b) != 0)


def indices_espectrales(bandas):
    """Índices con definiciones constantes para los dos sensores."""
    azul, verde, rojo = bandas['blue'], bandas['green'], bandas['red']
    nir, swir1 = bandas.get('nir_index', bandas['nir']), bandas['swir1']
    return {'NDVI': _razon(nir, rojo), 'NDWI': _razon(verde, nir),
            'MNDWI': _razon(verde, swir1), 'NDBI': _razon(swir1, nir),
            'NDMI': _razon(nir, swir1),
            'BSI': _razon(swir1 + rojo, nir + azul)}


def _xy(lon, lat, crs):
    x, y = reproyectar_coordenadas('EPSG:4326', crs, [float(lon)], [float(lat)])
    return x[0], y[0]


def _crs_landsat(config):
    """Usa el CRS de la rejilla original, igual para ambos sensores auxiliares."""
    with rasterio.open(RAIZ / config['rejilla']['raster_landsat']) as src:
        return str(src.crs)


def _leer_landsat(point_id, lon, lat, temporada, config, cache):
    ruta_cache = Path(cache) / f'{point_id}_{temporada}_landsat.npz'
    if ruta_cache.is_file():
        with np.load(ruta_cache, allow_pickle=False) as datos:
            return datos['bandas'], datos['transform'], str(datos['crs'])
    raster = RAIZ / config['rejilla'][f'landsat_{temporada}']
    with rasterio.open(raster) as src:
        x, y = _xy(lon, lat, src.crs)
        lado = int(config['sentinel2']['lado_m'])
        pixeles = int(math.ceil(lado / src.res[0]))
        pixeles += pixeles % 2
        fila, columna = src.index(x, y)
        ventana = rasterio.windows.Window(columna - pixeles // 2, fila - pixeles // 2,
                                          pixeles, pixeles)
        datos = src.read(indexes=range(1, 7), window=ventana, boundless=True,
                         fill_value=0).astype('float32') * 0.0001
        datos[:, np.all(datos == 0, axis=0)] = np.nan
        tf = src.window_transform(ventana)
        crs = str(src.crs)
    Path(cache).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta_cache, bandas=datos, transform=np.array(tuple(tf)[:6]), crs=crs)
    return datos, np.array(tuple(tf)[:6]), crs


def _coleccion_s2(lon, lat, temporada, config):
    import planetary_computer
    from pystac_client import Client

    ventana = config['sentinel2']['ventanas'][temporada]
    desde = f"{config['anio']}-{ventana['inicio']}T00:00:00Z"
    hasta = f"{config['anio']}-{ventana['fin']}T23:59:59Z"
    cliente = Client.open('https://planetarycomputer.microsoft.com/api/stac/v1',
                          modifier=planetary_computer.sign_inplace)
    busqueda = cliente.search(collections=['sentinel-2-l2a'],
                              intersects={'type': 'Point', 'coordinates': [lon, lat]},
                              datetime=f'{desde}/{hasta}',
                              query={'eo:cloud_cover': {'lte': config['sentinel2']['cloud_max']}})
    items = sorted(busqueda.items(), key=lambda item: item.properties.get('datetime', ''))
    maximo = int(config['sentinel2']['max_escenas_temporada'])
    if len(items) > maximo:
        items = [items[i] for i in np.linspace(0, len(items) - 1, maximo, dtype=int)]
    return items


def _leer_banda_s2(item, nombre, crs, tf, forma):
    asset = item.assets[nombre]
    with rasterio.open(asset.href) as src:
        remuestreo = Resampling.nearest if nombre == 'SCL' else Resampling.bilinear
        with WarpedVRT(src, crs=crs, transform=tf, width=forma[1], height=forma[0],
                       resampling=remuestreo, nodata=0) as vrt:
            lectura = vrt.read(1, masked=True).astype('float32')
        if nombre == 'SCL':
            return lectura.filled(0).astype('uint8')
        bandas = asset.extra_fields.get('raster:bands', [{}])
        factor = src.scales[0] if src.scales and src.scales[0] != 1 else bandas[0].get('scale', 0.0001)
        offset = bandas[0].get('offset', 0.0)
        return np.clip(lectura.filled(np.nan) * factor + offset, 0, 1)


def _componer_s2(point_id, lon, lat, temporada, config, cache):
    ruta = Path(cache) / f'{point_id}_{temporada}_s2.npz'
    if ruta.is_file():
        with np.load(ruta, allow_pickle=False) as datos:
            return datos['bandas'], datos['transform'], str(datos['crs']), json.loads(str(datos['escenas']))
    import planetary_computer

    crs = _crs_landsat(config)
    x, y = _xy(lon, lat, crs)
    lado = int(config['sentinel2']['lado_m'])
    n = lado // 10
    tf = from_origin(x - lado / 2, y + lado / 2, 10, 10)
    escenas = []
    items = _coleccion_s2(lon, lat, temporada, config)
    for item in items:
        planetary_computer.sign_inplace(item)
        banda = np.stack([_leer_banda_s2(item, nombre, crs, tf, (n, n)) for nombre in BANDAS_S2])
        scl = _leer_banda_s2(item, 'SCL', crs, tf, (n, n))
        valido = ~np.isin(scl, MASCARA_S2) & np.isfinite(banda).all(axis=0)
        escenas.append(np.where(valido[None], banda, np.nan))
    if escenas:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            compuesta = np.nanmedian(np.stack(escenas), axis=0).astype('float32')
        observaciones = np.isfinite(np.stack(escenas)[:, 0]).sum(axis=0).astype('uint16')
    else:
        compuesta = np.full((len(BANDAS_S2), n, n), np.nan, dtype='float32')
        observaciones = np.zeros((n, n), dtype='uint16')
    detalle = [{'id': i.id, 'datetime': i.properties.get('datetime'),
                'cloud_cover': i.properties.get('eo:cloud_cover')} for i in items]
    Path(cache).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, bandas=compuesta, observaciones=observaciones,
                        transform=np.array(tuple(tf)[:6]), crs=crs,
                        escenas=json.dumps(detalle))
    return compuesta, np.array(tuple(tf)[:6]), crs, detalle


def _mapa_bandas(datos, sensor):
    if sensor == 's2':
        nombres = dict(zip(('blue', 'green', 'red', 'nir', 'nir_common', 'swir1', 'swir2'), datos))
    else:
        nombres = dict(zip(BANDAS_LANDSAT, datos))
    return nombres


def _rgb(indices, sensor, capa):
    bandas = indices
    if capa == 'RGB':
        canales = (bandas['red'], bandas['green'], bandas['blue'])
        imagen = np.stack([np.clip((c - .02) / (.4 - .02), 0, 1) ** (1 / 2.2)
                           for c in canales], axis=-1)
        alpha = np.isfinite(np.stack(canales, axis=-1)).all(axis=-1)
        return np.dstack((np.nan_to_num(imagen, nan=0.0), alpha.astype(float)))
    if capa == 'Falso color NIR':
        canales = (bandas['nir'], bandas['red'], bandas['green'])
        imagen = np.stack([np.clip((c - .02) / (.4 - .02), 0, 1) ** (1 / 2.2)
                           for c in canales], axis=-1)
        alpha = np.isfinite(np.stack(canales, axis=-1)).all(axis=-1)
        return np.dstack((np.nan_to_num(imagen, nan=0.0), alpha.astype(float)))
    from matplotlib import colormaps
    indice = indices_espectrales(bandas)[capa]
    mapa = colormaps['RdYlGn'](np.clip((np.nan_to_num(indice, nan=0) + 1) / 2, 0, 1))
    mapa[~np.isfinite(indice), 3] = 0
    return mapa


def _imagen_wayback(lon, lat, item, zoom, cache, get=None):
    """Descarga un recorte PNG/JPEG fijo de Wayback, sin controles de zoom."""
    from .validacion_etiquetar import coordenadas_tesela

    cache = Path(cache) / 'wayback' / str(item['releaseNum'])
    cache.mkdir(parents=True, exist_ok=True)
    plantilla = item['itemURL'].replace('{level}', '{z}').replace('{row}', '{y}').replace('{col}', '{x}')
    for z in range(int(zoom), 0, -1):
        x, y = coordenadas_tesela(float(lon), float(lat), z)
        ix, iy = math.floor(x), math.floor(y)
        mosaico = Image.new('RGB', (768, 768))
        try:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    tx, ty = (ix + dx) % (2 ** z), iy + dy
                    ruta = cache / str(z) / str(tx) / f'{ty}.jpg'
                    if ruta.is_file():
                        datos = ruta.read_bytes()
                    else:
                        respuesta = (get or requests.get)(plantilla.format(z=z, y=ty, x=tx), timeout=20)
                        respuesta.raise_for_status()
                        datos = respuesta.content
                        ruta.parent.mkdir(parents=True, exist_ok=True)
                        ruta.write_bytes(datos)
                    with Image.open(io.BytesIO(datos)) as tesela:
                        mosaico.paste(tesela.convert('RGB'), ((dx + 1) * 256, (dy + 1) * 256))
        except (requests.RequestException, OSError, ValueError):
            continue
        cx, cy = (x - ix + 1) * 256, (y - iy + 1) * 256
        imagen = mosaico.transform((512, 512), Image.Transform.EXTENT,
                                   (cx - 256, cy - 256, cx + 256, cy + 256),
                                   resample=Image.Resampling.BILINEAR)
        metros_pixel = 156543.033928 * math.cos(math.radians(float(lat))) / (2 ** z)
        mitad = imagen.width * metros_pixel / 2
        return imagen, (-mitad, mitad, -mitad, mitad), z
    raise RuntimeError('Wayback no tiene una imagen disponible para este punto')


def _perfil(bandas, sensor):
    if sensor == 's2':
        centro = bandas[:, bandas.shape[1] // 2 - 1:bandas.shape[1] // 2 + 2,
                        bandas.shape[2] // 2 - 1:bandas.shape[2] // 2 + 2]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            valores = np.nanmedian(centro, axis=(1, 2))
        return {'blue': valores[0], 'green': valores[1], 'red': valores[2],
                'nir': valores[4], 'swir1': valores[5], 'swir2': valores[6]}
    valores = bandas[:, bandas.shape[1] // 2, bandas.shape[2] // 2]
    return dict(zip(BANDAS_LANDSAT, valores))


def serie_ndvi_sentinel2(point_id, lon, lat, config, cache):
    """Calcula NDVI por escena, solo al pedirlo desde la interfaz."""
    ruta = Path(cache) / f'{point_id}_serie_ndvi.npz'
    if ruta.is_file():
        with np.load(ruta, allow_pickle=False) as datos:
            return datos['fechas'].tolist(), datos['ndvi'].tolist(), json.loads(str(datos['ids']))
    import planetary_computer
    from pystac_client import Client

    cliente = Client.open('https://planetarycomputer.microsoft.com/api/stac/v1',
                          modifier=planetary_computer.sign_inplace)
    busqueda = cliente.search(collections=['sentinel-2-l2a'],
                              intersects={'type': 'Point', 'coordinates': [lon, lat]},
                              datetime=f"{config['anio']}-01-01T00:00:00Z/{config['anio']}-12-31T23:59:59Z",
                              query={'eo:cloud_cover': {'lte': config['sentinel2']['cloud_max']}})
    items = sorted(busqueda.items(), key=lambda item: item.properties.get('datetime', ''))
    maximo = int(config['sentinel2']['max_escenas_serie_ndvi'])
    if len(items) > maximo:
        items = [items[i] for i in np.linspace(0, len(items) - 1, maximo, dtype=int)]
    fechas, valores, ids = [], [], []
    for item in items:
        planetary_computer.sign_inplace(item)
        datos = {}
        for banda in ('B04', 'B08'):
            asset = item.assets[banda]
            with rasterio.open(asset.href) as src:
                x, y = _xy(lon, lat, src.crs)
                row, col = src.index(x, y)
                ventana = rasterio.windows.Window(col - 1, row - 1, 3, 3)
                pixel = src.read(1, window=ventana, boundless=True, masked=True).astype('float32')
                metadata = asset.extra_fields.get('raster:bands', [{}])[0]
                factor = src.scales[0] if src.scales and src.scales[0] != 1 else metadata.get('scale', 0.0001)
                datos[banda] = float(np.ma.mean(pixel) * factor)
        asset_scl = item.assets['SCL']
        with rasterio.open(asset_scl.href) as src:
            x, y = _xy(lon, lat, src.crs)
            row, col = src.index(x, y)
            scl = src.read(1, window=rasterio.windows.Window(col, row, 1, 1),
                           boundless=True, fill_value=0)[0, 0]
        if int(scl) in MASCARA_S2:
            continue
        denominador = datos['B08'] + datos['B04']
        if denominador:
            valores.append((datos['B08'] - datos['B04']) / denominador)
            fechas.append(item.properties.get('datetime', '')[:10])
            ids.append(item.id)
    Path(cache).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, fechas=np.array(fechas), ndvi=np.array(valores), ids=json.dumps(ids))
    return fechas, valores, ids


def lanzar_etiquetador_19d(archivo_ciego, lector_id='A'):
    """Muestra el caso como una figura estática, siguiendo el visor del notebook 18."""
    import ipywidgets as w
    from IPython import get_ipython
    from IPython.display import Javascript, clear_output, display
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    config = cargar_configuracion()
    archivo_ciego = Path(archivo_ciego)
    session = Sesion19D(archivo_ciego, lector_id)
    items_wayback = catalogo_wayback()
    items_wayback = [i for i in items_wayback if int(i['releaseDateLabel'][:4]) <= config['anio'] + 2]
    if not items_wayback:
        raise RuntimeError('Wayback no devolvió versiones para el periodo configurado')
    default = next((i for i in items_wayback if i['releaseDateLabel'].startswith(str(config['anio']))), items_wayback[0])
    cache = RAIZ / 'data/interim/validacion_19d'
    carga = ThreadPoolExecutor(max_workers=3)
    actual = {'index': session.indice, 'imagenes': None, 'metadatos': None,
              'futuro': None, 'release': default, 'sincronizar': False}

    estado = w.HTML()
    metadatos = w.HTML()
    leyenda = w.HTML()
    progreso = w.IntProgress(description='Casos', style={'description_width': 'initial'})
    selector_temporada = w.Dropdown(options=[('Época cálida', 'calida'), ('Garúa', 'garua')],
                                     value='calida', description='Ventana')
    selector_capa = w.Dropdown(options=NOMBRES_CAPAS, value='RGB', description='Capa')
    selector_release = w.Dropdown(options=[(i['itemTitle'], i['releaseNum']) for i in items_wayback],
                                   value=default['releaseNum'], description='Versión Wayback')
    evidencia = w.Text(value='Wayback; Sentinel-2; Landsat', description='Evidencia',
                       layout=w.Layout(width='260px'))
    clase_corregida = w.Dropdown(
        options=[('Seleccione una clase DW si la candidata es incorrecta…', '')] +
                [(clase, clase) for clase in CLASES_DW[:-1]],
        value='', description='Corrección DW', layout=w.Layout(width='310px'))
    anotador = w.Text(description='Anotador', placeholder='Código del lector', layout=w.Layout(width='180px'))
    fecha_vhr = w.Text(description='Adquisición VHR', layout=w.Layout(width='190px'))
    fuente_vhr = w.Text(description='Proveedor/fuente', layout=w.Layout(width='190px'))
    notas = w.Text(placeholder='Notas de evidencia, fecha o mezcla', description='Notas',
                   layout=w.Layout(width='300px'))
    salida_imagenes, salida_perfil, salida_serie = w.Output(), w.Output(), w.Output()
    boton_serie = w.Button(description='Ver NDVI temporal', tooltip='Consulta escenas de 2024 bajo demanda')
    boton_si = w.Button(description='Sí [1]', button_style='success', tooltip='Confirma la clase candidata')
    boton_no = w.Button(description='No [2]', button_style='danger', tooltip='Rechaza la clase candidata')
    boton_ind = w.Button(description='Indeterminado  [3]', tooltip='No hay evidencia suficiente')
    boton_anterior = w.Button(description='Anterior')
    boton_siguiente = w.Button(description='Siguiente')
    boton_pendiente = w.Button(description='Siguiente sin etiquetar')
    boton_borrar = w.Button(description='Eliminar etiquetado', button_style='warning')
    boton_reintentar = w.Button(description='Reintentar imágenes')
    boton_informe = w.Button(description='Actualizar informe del piloto')
    estado_informe = w.HTML()
    instrucciones = w.HTML(
        '<b>Verificación:</b> Sí confirma la candidata DW; No la rechaza y requiere elegir manualmente '
        'una clase corregida de las ocho disponibles; Indeterminado se conserva como abstención.')
    botones = {'si': boton_si, 'no': boton_no, 'indeterminado': boton_ind}

    def _actualizar_perfil(imagenes):
        with salida_perfil:
            salida_perfil.clear_output(wait=True)
            import matplotlib.pyplot as plt
            perfil_s2 = _perfil(imagenes['s2'], 's2')
            perfil_ls = _perfil(imagenes['landsat'], 'landsat')
            s2 = [perfil_s2.get(k, np.nan) for k in BANDAS_LANDSAT]
            ls = [perfil_ls.get(k, np.nan) for k in BANDAS_LANDSAT]
            ondas = np.array((485, 560, 655, 865, 1610, 2200))
            fig, ax = plt.subplots(figsize=(6.5, 1.5), layout='constrained')
            ax.plot(ondas, s2, marker='o', color='#007f86', label='Sentinel-2')
            ax.plot(ondas, ls, marker='s', color='#d04c3f', label='Landsat')
            ax.set(xticks=ondas, xticklabels=('Azul', 'Verde', 'Rojo', 'NIR', 'SWIR1', 'SWIR2'),
                   xlabel='Banda común · longitud de onda central aproximada (nm)',
                   ylabel='Reflectancia', title='Perfil espectral dentro de la huella de 30 m')
            ax.set_ylim(0, .5)
            ax.legend(loc='upper right', ncol=2, fontsize=8)
            ax.grid(axis='y', alpha=.25)
            display(fig)
            plt.close(fig)

    def _renderizar(imagenes):
        capa = selector_capa.value
        s2_bandas = _mapa_bandas(imagenes['s2'], 's2')
        ls_bandas = _mapa_bandas(imagenes['landsat'], 'landsat')
        s2_rgb = _rgb(s2_bandas, 's2', 'RGB')
        ls_rgb = _rgb(ls_bandas, 'landsat', 'RGB')
        s2_capa = _rgb(s2_bandas, 's2', capa)
        ls_capa = _rgb(ls_bandas, 'landsat', capa)
        with salida_imagenes:
            clear_output(wait=True)
            fig, ejes = plt.subplots(1, 5, figsize=(22, 5), constrained_layout=True)
            paneles = ((imagenes['vhr'], imagenes['extent_vhr'],
                        f"Wayback · adquisición {(actual['metadatos'] or {}).get('fecha_adquisicion') or 'sin dato'}"),
                       (s2_rgb, imagenes['extent_s2'], 'Sentinel-2 · RGB'),
                       (ls_rgb, imagenes['extent_landsat'], 'Landsat · RGB'),
                       (s2_capa, imagenes['extent_s2'], f'Sentinel-2 · {capa}'),
                       (ls_capa, imagenes['extent_landsat'], f'Landsat · {capa}'))
            for ax, (imagen, extent, titulo) in zip(ejes, paneles):
                sin_datos = (imagen.ndim == 3 and imagen.shape[-1] == 4
                             and not np.any(imagen[..., 3] > 0))
                if sin_datos:
                    ax.set_facecolor('#e7eae7')
                    ax.text(.5, .5, 'Sin datos en esta ventana', ha='center', va='center',
                            transform=ax.transAxes, fontsize=9, color='#4b5552')
                else:
                    ax.imshow(imagen, extent=extent)
                ax.add_patch(Rectangle((-15, -15), 30, 30, fill=False,
                                       edgecolor='#ffcf40', linewidth=1.5))
                ax.set_title(titulo, fontsize=9)
                ax.set(xlabel='Metros desde la celda', ylabel='Metros desde la celda')
            display(fig)
            plt.close(fig)
        _actualizar_perfil(imagenes)
        for boton in botones.values():
            boton.disabled = False
        if capa in ('RGB', 'Falso color NIR'):
            leyenda.value = 'Reflectancia superficial · escala fija 0,02 a 0,40 en ambos sensores'
        else:
            leyenda.value = (f'{capa} · escala fija −1 a +1, adimensional · '
                             '<span style="color:#8c510a">−1</span> '
                             '<span style="color:#f7f7f7">0</span> '
                             '<span style="color:#01665e">+1</span>')
        escenas = ', '.join(f"{(e.get('datetime') or 'fecha sin dato')[:10]} · {e['id']}"
                            for e in imagenes['escenas']) or 'sin escenas válidas'
        metadatos.value = (f"<div class='meta-line'><b>Wayback adquisición:</b> {actual['metadatos'].get('fecha_adquisicion') or 'sin metadato'}"
                           f" &nbsp; <b>Proveedor/fuente:</b> {actual['metadatos'].get('proveedor') or 'sin dato'} / {actual['metadatos'].get('fuente') or 'sin dato'}"
                           f" &nbsp; <b>Resolución:</b> {actual['metadatos'].get('resolucion_m') or 'sin dato'} m"
                           f"<br><b>Escenas Sentinel-2:</b> {escenas}</div>")
        fecha_vhr.value = actual['metadatos'].get('fecha_adquisicion', '')
        fuente_vhr.value = ' '.join(x for x in (actual['metadatos'].get('proveedor', ''),
                                                actual['metadatos'].get('fuente', '')) if x)

    def _cargar_imagenes(fila):
        temporada = selector_temporada.value
        item = actual['release']
        vhr, extent_vhr, zoom_vhr = _imagen_wayback(float(fila['lon']), float(fila['lat']),
                                                    item, int(config['wayback']['zoom']), cache)
        s2, tf_s2, crs_s2, escenas = _componer_s2(fila['point_id'], float(fila['lon']),
                                                  float(fila['lat']), temporada, config, cache)
        ls, tf_ls, crs_ls = _leer_landsat(fila['point_id'], float(fila['lon']),
                                          float(fila['lat']), temporada, config, cache)
        centro_x, centro_y = _xy(float(fila['lon']), float(fila['lat']), crs_s2)
        def extent_local(tf, forma, crs):
            izquierda, abajo, derecha, arriba = array_bounds(forma[0], forma[1], Affine(*tf))
            if crs != crs_s2:
                xs, ys = reproyectar_coordenadas(crs, crs_s2,
                                                  [izquierda, derecha], [abajo, arriba])
                izquierda, derecha, abajo, arriba = min(xs), max(xs), min(ys), max(ys)
            return izquierda - centro_x, derecha - centro_x, abajo - centro_y, arriba - centro_y
        return {'vhr': np.asarray(vhr), 'extent_vhr': extent_vhr,
                's2': s2, 'landsat': ls,
                'extent_s2': extent_local(tf_s2, s2.shape[1:], crs_s2),
                'extent_landsat': extent_local(tf_ls, ls.shape[1:], crs_ls),
                'escenas': escenas, 'zoom_vhr': zoom_vhr}

    def _cargar_punto():
        for boton in botones.values():
            boton.disabled = True
        actual['imagenes'] = None
        with salida_imagenes:
            clear_output(wait=True)
            print('Cargando imágenes PNG…')
        i = session.indice
        if i >= len(session.filas):
            estado.value = '<b>Piloto completado.</b> Las respuestas quedaron guardadas.'
            progreso.value = progreso.max
            return
        fila = session.filas[i]
        progreso.max = len(session.filas)
        progreso.value = sum(bool(f['respuesta']) for f in session.filas)
        clase_corregida.value = fila.get('clase_corregida', '')
        color = COLORES_DW[CLASES_DW.index(fila['clase_candidata'])]
        estado.value = (f"<b>{i + 1}/{len(session.filas)}</b> &nbsp; Caso {fila['point_id']}"
                        f" &nbsp; <span class='candidate' style='border-color:{color}'>Candidata: {fila['clase_candidata']}</span>")
        metadatos.value = '<span>Cargando fecha y fuente de adquisición…</span>'
        item = next(i for i in items_wayback if int(i['releaseNum']) == int(selector_release.value))
        actual['release'] = item
        try:
            actual['metadatos'] = metadatos_wayback(float(fila['lon']), float(fila['lat']), item,
                                                    int(config['wayback']['zoom']))
        except requests.RequestException as error:
            actual['metadatos'] = {'fecha_adquisicion': '', 'proveedor': '', 'fuente': '',
                                   'resolucion_m': None, 'release': item['itemTitle']}
            metadatos.value = f"<div class='error-state'>No se pudieron consultar metadatos Wayback: {error}</div>"
        futuro = carga.submit(_cargar_imagenes, fila)
        actual['futuro'] = futuro
        shell = get_ipython()
        kernel = getattr(shell, 'kernel', None)
        if kernel is None:
            raise RuntimeError('Abra este visor dentro de una sesión Jupyter con kernel')
        def terminado(_):
            def actualizar():
                if actual['futuro'] is not futuro:
                    return
                try:
                    actual['imagenes'] = futuro.result()
                    _renderizar(actual['imagenes'])
                except Exception as error:
                    metadatos.value = f"<div class='error-state'>No se pudieron cargar imágenes: {error}</div>"
                    boton_ind.disabled = False
            kernel.io_loop.add_callback(actualizar)
        futuro.add_done_callback(terminado)

    def _guardar(respuesta):
        if not anotador.value.strip():
            metadatos.value = '<div class="error-state">Escriba su código de anotador antes de guardar.</div>'
            return
        if respuesta == 'no' and not clase_corregida.value:
            metadatos.value = '<div class="error-state">La candidata se rechazó: seleccione explícitamente una de las ocho clases DW.</div>'
            return
        meta = actual['metadatos'] or {}
        escenas = actual['imagenes']['escenas'] if actual['imagenes'] else []
        sesion.guardar(respuesta, clase_corregida=clase_corregida.value,
                       evidencia=evidencia.value, fuente=fuente_vhr.value,
                       fecha_adquisicion=fecha_vhr.value, proveedor=meta.get('proveedor', ''),
                       release=meta.get('release', ''), resolucion=meta.get('resolucion_m') or '',
                       escenas_sentinel2=json.dumps(escenas), notas=notas.value,
                       anotador=anotador.value)
        notas.value = ''
        salida_serie.clear_output(wait=True)
        _cargar_punto()

    boton_si.on_click(lambda _: _guardar('si'))
    boton_no.on_click(lambda _: _guardar('no'))
    boton_ind.on_click(lambda _: _guardar('indeterminado'))

    def _mover(paso):
        session.indice = max(0, min(len(session.filas) - 1, session.indice + paso))
        session._inicio = session._monotonic()
        _cargar_punto()

    def _siguiente_pendiente(_):
        pendientes = [i for i, fila in enumerate(session.filas) if not fila['respuesta']]
        if pendientes:
            despues = [i for i in pendientes if i > session.indice]
            session.indice = despues[0] if despues else pendientes[0]
            session._inicio = session._monotonic()
            _cargar_punto()

    def _borrar_etiquetado(_):
        try:
            session.eliminar_respuesta()
            session._inicio = session._monotonic()
            notas.value = ''
            _cargar_punto()
        except Exception as error:
            metadatos.value = f"<div class='error-state'>No se pudo eliminar la respuesta: {error}</div>"

    def _reintentar_imagenes(_):
        futuro = actual.get('futuro')
        if futuro is not None and futuro.done() and futuro.exception() is not None:
            actual['futuro'] = None
        _cargar_punto()

    boton_anterior.on_click(lambda _: _mover(-1))
    boton_siguiente.on_click(lambda _: _mover(1))
    boton_pendiente.on_click(_siguiente_pendiente)
    boton_borrar.on_click(_borrar_etiquetado)
    boton_reintentar.on_click(_reintentar_imagenes)

    def _cambiar_capa(_):
        if actual['imagenes']:
            _renderizar(actual['imagenes'])
    selector_capa.observe(_cambiar_capa, names='value')

    def _cambiar_release(change):
        if change['name'] != 'value':
            return
        _cargar_punto()
    selector_release.observe(_cambiar_release, names='value')

    def _cambiar_temporada(change):
        if change['name'] == 'value':
            _cargar_punto()
    selector_temporada.observe(_cambiar_temporada, names='value')

    def _ver_serie(_):
        fila = session.filas[session.indice]
        boton_serie.disabled = True
        salida_serie.clear_output(wait=True)
        with salida_serie:
            print('Cargando escenas de Sentinel-2 de 2024…')
        futuro = carga.submit(serie_ndvi_sentinel2, fila['point_id'], float(fila['lon']),
                              float(fila['lat']), config, cache)
        shell = get_ipython()
        kernel = getattr(shell, 'kernel', None)
        def serie_lista(_):
            def mostrar_serie():
                with salida_serie:
                    salida_serie.clear_output(wait=True)
                    try:
                        fechas, ndvi, _ = futuro.result()
                        if not fechas:
                            print('No hay escenas Sentinel-2 útiles para la serie.')
                        else:
                            import matplotlib.pyplot as plt
                            fig, ax = plt.subplots(figsize=(5, 1.35), layout='constrained')
                            ax.plot(fechas, ndvi, marker='o', color='#007f86')
                            ax.set(xlabel='Fecha de adquisición', ylabel='NDVI', title='Serie Sentinel-2 2024')
                            ax.set_ylim(-1, 1)
                            ax.tick_params(axis='x', rotation=45, labelsize=7)
                            display(fig)
                            plt.close(fig)
                    except Exception as error:
                        print(f'No se pudo cargar la serie NDVI: {error}')
                boton_serie.disabled = False
            kernel.io_loop.add_callback(mostrar_serie)
        futuro.add_done_callback(serie_lista)
    boton_serie.on_click(_ver_serie)

    def _actualizar_informe(_):
        from .validacion_19d import procesar_resultados
        boton_informe.disabled = True
        estado_informe.value = '<span>Actualizando métricas y exportaciones disponibles…</span>'
        try:
            resumen = procesar_resultados(archivo_ciego.parent)
            estado_informe.value = (f"<b>Informe {resumen['estado']}:</b> "
                                    f"{resumen['n_respuestas']}/{resumen['n_casos']} casos con respuesta. "
                                    "La confirmación es descriptiva, no exactitud temática.")
        except Exception as error:
            estado_informe.value = f"<div class='error-state'>No se pudo actualizar: {error}</div>"
        finally:
            boton_informe.disabled = False
    boton_informe.on_click(_actualizar_informe)

    for respuesta, boton in botones.items():
        boton.add_class('respuesta-19d')
    controles = w.HBox([selector_release, selector_temporada, selector_capa, progreso],
                        layout=w.Layout(width='100%', gap='8px', align_items='center'))
    evidencia_campos = w.VBox([
        w.HBox([anotador, fecha_vhr, fuente_vhr, evidencia],
               layout=w.Layout(width='100%', gap='5px')),
        w.HBox([clase_corregida, notas], layout=w.Layout(width='100%', gap='5px'))
    ])
    panel_datos = w.HBox([w.VBox([salida_perfil], layout=w.Layout(width='60%')),
                          w.VBox([boton_serie, salida_serie], layout=w.Layout(width='40%'))],
                         layout=w.Layout(width='100%'))
    respuestas = w.HBox([boton_si, boton_no, boton_ind],
                         layout=w.Layout(width='100%', align_items='center', justify_content='center', gap='12px'))
    navegacion = w.HBox([boton_anterior, boton_siguiente, boton_pendiente, boton_borrar,
                         boton_reintentar, boton_informe, estado_informe],
                        layout=w.Layout(width='100%', align_items='center', justify_content='center', gap='8px'))
    style = w.HTML("""<style>
    .validacion-19d-app { color:#152b32; background:#f3f5f2; padding:8px 12px; border-top:3px solid #007f86; }
    .validacion-19d-app button { cursor:pointer; min-height:38px; font-weight:600; }
    .validacion-19d-app button:focus { outline:3px solid #ffbf3f; outline-offset:2px; }
    .validacion-19d-app .candidate { border-left:5px solid; padding:5px 10px; font-weight:700; background:#fff; }
    .validacion-19d-app .meta-line { font-size:12px; line-height:1.45; }
    .validacion-19d-app .error-state { color:#8a1c13; font-weight:700; }
    </style>""")
    app = w.VBox([style, estado, controles, instrucciones, leyenda, metadatos, salida_imagenes, panel_datos,
                  evidencia_campos, respuestas, navegacion],
                 layout=w.Layout(width='100%', gap='3px'))
    app.add_class('validacion-19d-app')
    display(app)
    display(Javascript(r"""
    (() => {
      const root = document.querySelector('.validacion-19d-app');
      if (!root || root.dataset.keysBound) return;
      root.dataset.keysBound = '1';
      document.addEventListener('keydown', event => {
        if (!root.contains(document.activeElement) || /INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) return;
        const keys = {'1':'Sí [1]', '2':'No [2]', '3':'Indeterminado [3]'};
        const label = keys[event.key];
        if (!label) return;
        const button = [...root.querySelectorAll('button')].find(node => node.textContent.replace(/\s+/g, ' ').trim().startsWith(label));
        if (button && !button.disabled) { event.preventDefault(); button.click(); }
      });
    })();
    """))
    _cargar_punto()

