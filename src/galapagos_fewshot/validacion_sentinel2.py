"""Compuestos locales Sentinel-2 para apoyar la fotointerpretación ciega."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import os
from pathlib import Path
import tempfile
import warnings

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform

BANDAS = ('B02', 'B03', 'B04', 'B08')
SCL_INVALIDO = (0, 3, 8, 9, 10, 11)


def indices(reflectancia):
    azul, verde, rojo, nir = reflectancia
    def razon(a, b):
        return np.divide(a - b, a + b, out=np.full_like(a, np.nan), where=(a + b) != 0)
    return razon(nir, rojo), razon(verde, nir)


def componer(observaciones, forma):
    """Mediana y número de escenas válidas por píxel para las cuatro bandas."""
    if not observaciones:
        return np.full((4, *forma), np.nan, dtype=np.float32), np.zeros(forma, dtype=np.uint16)
    escenas = []
    for bandas, scl in observaciones:
        valido = ~np.isin(scl, SCL_INVALIDO) & np.all(np.isfinite(bandas), axis=0)
        escenas.append(np.where(valido[None, :, :], bandas, np.nan))
    pila = np.stack(escenas)
    n_obs = np.isfinite(pila[:, 0]).sum(axis=0).astype(np.uint16)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        mediana = np.nanmedian(pila, axis=0).astype(np.float32)
    return mediana, n_obs


def _leer_escena(item, lon, lat, lado_m):
    """Reproyecta ventanas COG a una cuadrícula común de 10 m centrada en el punto."""
    zona = min(60, max(1, int((lon + 180) / 6) + 1))
    crs = f'EPSG:{32600 + zona if lat >= 0 else 32700 + zona}'
    x, y = (v[0] for v in transform('EPSG:4326', crs, [lon], [lat]))
    n = int(round(lado_m / 10))
    af = from_origin(x - n * 5, y + n * 5, 10, 10)
    arrays = []
    for nombre in (*BANDAS, 'SCL'):
        asset = item.assets[nombre]
        with rasterio.open(asset.href) as src:
            with WarpedVRT(src, crs=crs, transform=af, width=n, height=n,
                           resampling=Resampling.nearest, nodata=0) as vrt:
                datos = vrt.read(1, masked=True)
        if nombre == 'SCL':
            scl = datos.filled(0)
        else:
            meta = asset.extra_fields.get('raster:bands', [{}])[0]
            escala = meta.get('scale', 0.0001)
            offset = meta.get('offset', 0.0)
            a = datos.astype('float32').filled(np.nan) * escala + offset
            arrays.append(np.clip(a, 0, 1))
    return np.stack(arrays), scl


def leer_cache(point_id, lon, lat, config, cache):
    if Path(point_id).name != point_id or point_id in ('', '.', '..'):
        raise ValueError('point_id inválido')
    ruta = Path(cache) / f'{point_id}.npz'
    if ruta.exists():
        try:
            with np.load(ruta, allow_pickle=False) as datos:
                if (int(datos['anio']) == int(config['anio'])
                        and float(datos['lado_m']) == float(config['lado_m'])
                        and float(datos['cloud_max']) == float(config['cloud_max'])
                        and int(datos['max_escenas']) == int(config['max_escenas'])
                        and float(datos['lon']) == lon and float(datos['lat']) == lat):
                    return datos['reflectancia'], datos['n_obs']
        except (KeyError, ValueError, OSError, EOFError):
            pass
    return None


def compuesto_punto(point_id, lon, lat, config, cache):
    """Consulta STAC y guarda resultados exitosos; errores de red quedan al llamador."""
    import planetary_computer
    from pystac_client import Client

    cache = Path(cache)
    anio, lado, cloud = int(config['anio']), float(config['lado_m']), float(config['cloud_max'])
    max_escenas, hilos = int(config['max_escenas']), int(config['hilos'])
    if lado <= 0 or lado % 10 or max_escenas < 1 or hilos < 1:
        raise ValueError('lado_m, max_escenas o hilos inválidos')
    guardado = leer_cache(point_id, lon, lat, config, cache)
    if guardado is not None:
        return guardado
    ruta = cache / f'{point_id}.npz'
    cliente = Client.open('https://planetarycomputer.microsoft.com/api/stac/v1', modifier=planetary_computer.sign_inplace)
    busqueda = cliente.search(collections=['sentinel-2-l2a'], intersects={'type': 'Point', 'coordinates': [lon, lat]},
                              datetime=f'{anio}-01-01T00:00:00Z/{anio}-12-31T23:59:59Z', query={'eo:cloud_cover': {'lte': cloud}})
    items = sorted(busqueda.items(), key=lambda item: (item.properties.get('eo:cloud_cover', float('inf')), item.id))[:max_escenas]
    with ThreadPoolExecutor(max_workers=hilos) as ejecutor:
        observaciones = list(ejecutor.map(lambda item: _leer_escena(item, lon, lat, lado), items))
    reflectancia, n_obs = componer(observaciones, (int(lado / 10),) * 2)
    cache.mkdir(parents=True, exist_ok=True)
    temporal = None
    try:
        with tempfile.NamedTemporaryFile(dir=cache, suffix='.npz', delete=False) as f:
            temporal = f.name
            np.savez_compressed(f, reflectancia=reflectancia, n_obs=n_obs, anio=anio,
                                lado_m=lado, cloud_max=cloud, max_escenas=max_escenas, lon=lon, lat=lat)
        os.replace(temporal, ruta)
    finally:
        if temporal and os.path.exists(temporal):
            os.unlink(temporal)
    return reflectancia, n_obs


def compuesto_temporada(point_id, lon, lat, anio, temporada, ventana, config, cache):
    """Compone y cachea una ventana estacional con IDs y fechas STAC trazables."""
    import json
    import planetary_computer
    from pystac_client import Client

    if Path(point_id).name != point_id or point_id in ('', '.', '..'):
        raise ValueError('point_id inválido')
    inicio, fin = ventana['inicio'], ventana['fin']
    if len(inicio) != 5 or len(fin) != 5 or inicio > fin:
        raise ValueError('Ventana estacional inválida')
    lado = int(config['lado_m'])
    max_escenas = int(config['max_escenas'])
    cloud = float(config['cloud_max'])
    if lado <= 0 or lado % 10 or max_escenas < 1:
        raise ValueError('Parámetros Sentinel-2 inválidos')
    carpeta = Path(cache)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f'{point_id}_{temporada}_{anio}_{inicio}_{fin}.npz'
    if ruta.exists():
        try:
            with np.load(ruta, allow_pickle=False) as datos:
                if (int(datos['anio']) == anio and float(datos['lado_m']) == lado
                        and float(datos['cloud_max']) == cloud and int(datos['max_escenas']) == max_escenas
                        and datos['lon'] == lon and datos['lat'] == lat):
                    return {'reflectancia': datos['reflectancia'], 'n_obs': datos['n_obs'],
                            'escenas': json.loads(str(datos['escenas']))}
        except (KeyError, ValueError, OSError, EOFError):
            pass
    cliente = Client.open('https://planetarycomputer.microsoft.com/api/stac/v1',
                          modifier=planetary_computer.sign_inplace)
    busqueda = cliente.search(collections=['sentinel-2-l2a'],
                              intersects={'type': 'Point', 'coordinates': [lon, lat]},
                              datetime=f'{anio}-{inicio}T00:00:00Z/{anio}-{fin}T23:59:59Z',
                              query={'eo:cloud_cover': {'lte': cloud}})
    items = sorted(busqueda.items(), key=lambda item: (item.properties.get('datetime', ''), item.id))
    if len(items) > max_escenas:
        indices = np.linspace(0, len(items) - 1, max_escenas, dtype=int)
        items = [items[i] for i in sorted(set(indices))]
    observaciones = [_leer_escena(item, lon, lat, lado) for item in items]
    reflectancia, n_obs = componer(observaciones, (lado // 10, lado // 10))
    escenas = [{'id': item.id, 'datetime': item.properties.get('datetime'),
                'cloud_cover': item.properties.get('eo:cloud_cover')}
               for item in items]
    temporal = None
    try:
        with tempfile.NamedTemporaryFile(dir=carpeta, suffix='.npz', delete=False) as archivo:
            temporal = archivo.name
            np.savez_compressed(archivo, reflectancia=reflectancia, n_obs=n_obs, anio=anio,
                                lado_m=lado, cloud_max=cloud, max_escenas=max_escenas,
                                lon=lon, lat=lat, escenas=json.dumps(escenas))
        os.replace(temporal, ruta)
    finally:
        if temporal and os.path.exists(temporal):
            os.unlink(temporal)
    return {'reflectancia': reflectancia, 'n_obs': n_obs, 'escenas': escenas}


def precargar_csv(ruta, config, cache, hilos):
    """Reanuda compuestos válidos y devuelve los puntos que fallaron."""
    from tqdm.auto import tqdm

    if hilos < 1:
        raise ValueError('hilos debe ser positivo')
    with Path(ruta).open(encoding='utf-8', newline='') as f:
        filas = list(csv.DictReader(f))
    fallidos = []
    pendientes = []
    for fila in filas:
        try:
            lon, lat = float(fila['lon']), float(fila['lat'])
            if leer_cache(fila['point_id'], lon, lat, config, cache) is None:
                pendientes.append((fila['point_id'], lon, lat))
        except Exception as error:
            fallidos.append((fila.get('point_id', '?'), str(error)))
    print(f'Puntos: {len(filas)}; en caché: {len(filas) - len(pendientes) - len(fallidos)}; pendientes: {len(pendientes)}')
    with ThreadPoolExecutor(max_workers=hilos) as ejecutor:
        futuros = {ejecutor.submit(compuesto_punto, pid, lon, lat, config, cache): pid
                   for pid, lon, lat in pendientes}
        for futuro in tqdm(as_completed(futuros), total=len(futuros), desc='Sentinel-2'):
            try:
                futuro.result()
            except Exception as error:
                fallidos.append((futuros[futuro], str(error)))
    return fallidos


def main():
    import yaml
    parser = argparse.ArgumentParser(description='Precarga compuestos Sentinel-2 de puntos ciegos')
    parser.add_argument('--isla', required=True, choices=('isabela', 'fernandina'))
    parser.add_argument('--hilos', type=int, help='Número de puntos procesados en paralelo')
    args = parser.parse_args()
    raiz = Path(__file__).resolve().parents[2]
    with (raiz / 'configs/validacion_puntos.yaml').open(encoding='utf-8') as f:
        config = yaml.safe_load(f)['sentinel2']
    fallidos = precargar_csv(raiz / f'data/reference/validacion/puntos_ciegos_{args.isla}.csv',
                              config, raiz / 'data/interim/validacion_s2',
                              args.hilos if args.hilos is not None else config['hilos'])
    if fallidos:
        print('Puntos fallidos:')
        for point_id, error in fallidos:
            print(f'  {point_id}: {error}')
    else:
        print('Sin puntos fallidos.')
    print('El límite de escenas puede cambiar la mediana; compare un punto real con y sin límite.')
    return bool(fallidos)


if __name__ == '__main__':
    raise SystemExit(main())
