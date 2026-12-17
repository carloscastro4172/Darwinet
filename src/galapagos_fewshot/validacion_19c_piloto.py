"""Selección y control del piloto ciego de fotointerpretación 19C.1."""
import csv
import contextlib
import hashlib
import json
import math
import pickle
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.features import geometry_mask
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds, transform as transform_window
from rasterio.warp import reproject, transform, transform_geom
from rasterio.transform import rowcol
from sklearn.metrics import cohen_kappa_score, confusion_matrix
import yaml

CLASES_19C = ('water', 'trees', 'grass', 'flooded_vegetation', 'crops',
              'shrub_and_scrub', 'built', 'bare', 'snow_and_ice', 'mixto', 'indeterminado')
ARCHIVO_CIEGO_COLUMNAS = ('point_id', 'isla', 'anio', 'lon', 'lat', 'enlace_wayback')
RAIZ = Path(__file__).resolve().parents[2]


def enlace_wayback(lon, lat, zoom=18):
    """Abre Wayback centrado en el punto; el lector elige la versión histórica."""
    if not -180 <= float(lon) <= 180 or not -85 <= float(lat) <= 85 or not 1 <= int(zoom) <= 22:
        raise ValueError('Punto o zoom Wayback fuera de rango')
    return f'https://livingatlas.arcgis.com/wayback/#mapCenter={float(lon):.6f},{float(lat):.6f},{int(zoom)}'


def grupo_piloto(isla, grupo=None):
    """Solo permite los paneles abiertos para este piloto."""
    permitidos = {'san_cristobal': 'validacion', 'isabela': 'adaptacion', 'fernandina': 'adaptacion'}
    if isla not in permitidos or (grupo is not None and grupo != permitidos[isla]):
        raise ValueError('El piloto no permite acceder a esta isla o partición')
    return permitidos[isla]


def _sha256(ruta):
    digest = hashlib.sha256()
    with Path(ruta).open('rb') as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b''):
            digest.update(bloque)
    return digest.hexdigest()


def _puntos_historicos(isla, crs, transformada):
    """Solo lee coordenadas de la tabla ciega histórica; ignora sus anotaciones."""
    ruta = RAIZ / 'data/reference/validacion' / f'puntos_ciegos_{isla}.csv'
    if not ruta.exists():
        return set()
    with ruta.open(encoding='utf-8', newline='') as archivo:
        coords = [(float(f['lon']), float(f['lat'])) for f in csv.DictReader(archivo)]
    if not coords:
        return set()
    xs, ys = transform('EPSG:4326', crs, [p[0] for p in coords], [p[1] for p in coords])
    return {tuple(map(int, rowcol(transformada, x, y))) for x, y in zip(xs, ys)}


def _particion(isla):
    ruta = RAIZ / 'results/stage1b_registro' / ('particiones_sc.csv' if isla == 'san_cristobal'
                                               else f'particiones_{isla}.csv')
    if not ruta.is_file():
        raise FileNotFoundError(ruta)
    with ruta.open(encoding='utf-8', newline='') as archivo:
        filas = list(csv.DictReader(archivo))
    columnas = {'bloque_x', 'bloque_y', 'grupo'}
    if not filas or not columnas <= set(filas[0]):
        raise ValueError(f'Partición no reconocida: {ruta}')
    grupo = grupo_piloto(isla)
    bloques = {(int(f['bloque_x']), int(f['bloque_y'])) for f in filas if f['grupo'] == grupo}
    if not bloques:
        raise ValueError(f'La partición no tiene bloques del panel permitido {isla}/{grupo}')
    reservados = {'prueba', 'evaluacion'}
    if grupo in reservados:
        raise ValueError('El piloto intentó abrir un panel final')
    return ruta, bloques


def _modelo_congelado():
    modelo_rel = 'results/models/dw_student_limpio_sce_0_9c.pkl'
    normalizador_rel = 'results/models/dw_standardizer_9c.json'
    manifiesto = json.loads((RAIZ / 'results/metrics/v4/manifiesto_v3.json').read_text(encoding='utf-8'))
    huellas = {modelo_rel: _sha256(RAIZ / modelo_rel), normalizador_rel: _sha256(RAIZ / normalizador_rel)}
    if any(manifiesto.get(ruta) != huella for ruta, huella in huellas.items()):
        raise ValueError('El modelo o normalizador v3 no coincide con el manifiesto congelado')
    with (RAIZ / modelo_rel).open('rb') as archivo:
        modelo = pickle.load(archivo)
    if getattr(modelo, 'head', None) is None or modelo.head.out_features != 9:
        raise ValueError('El modelo congelado no produce nueve clases')
    from .mlp import Standardizer
    normalizador = Standardizer.from_json(RAIZ / normalizador_rel)
    return modelo, normalizador, huellas


def _clase_dw_cruda_ventana(isla, ventana, transformada, crs, tiles):
    """Agrega DW mensual 10 m→30 m solo dentro de una ventana de bloque permitido."""
    from rasterio.transform import array_bounds
    from .dw_descarga_local import RAIZ as RAIZ_DW

    alto, ancho = int(ventana.height), int(ventana.width)
    destino_transform = transform_window(ventana, transformada)
    left, bottom, right, top = array_bounds(alto, ancho, destino_transform)
    mensual = np.zeros((108, alto, ancho), dtype='float32')
    ventanas_dw = []
    for tile in tiles:
        ruta = RAIZ_DW / 'DARWINET_DATASET' / tile.nombre
        if not ruta.is_file():
            raise FileNotFoundError(f'Tesela DW cruda ausente: {ruta.name}')
        with rasterio.open(ruta) as fuente:
            source_bounds = array_bounds(int(tile.ventana.height), int(tile.ventana.width), fuente.transform)
            if (source_bounds[2] <= left or source_bounds[0] >= right
                    or source_bounds[3] <= bottom or source_bounds[1] >= top):
                continue
            if not fuente.transform.is_rectilinear or fuente.transform.a <= 0 or fuente.transform.e >= 0:
                raise ValueError('DW crudo debe usar una rejilla norte-arriba rectilínea')
            resolucion_x, resolucion_y = fuente.transform.a, -fuente.transform.e
            col0 = max(0, math.ceil((left - fuente.transform.c) / resolucion_x - .5))
            col1 = min(fuente.width, math.ceil((right - fuente.transform.c) / resolucion_x - .5))
            row0 = max(0, math.ceil((fuente.transform.f - top) / resolucion_y - .5))
            row1 = min(fuente.height, math.ceil((fuente.transform.f - bottom) / resolucion_y - .5))
            source_window = Window(col0, row0, col1 - col0, row1 - row0)
            if source_window.width <= 0 or source_window.height <= 0:
                continue
            datos_leidos = fuente.read(window=source_window, masked=True)
            digest = hashlib.sha256()
            digest.update(np.ascontiguousarray(datos_leidos.data).tobytes())
            digest.update(np.ascontiguousarray(np.ma.getmaskarray(datos_leidos)).tobytes())
            ventanas_dw.append({'tesela': tile.nombre, 'fila': int(source_window.row_off),
                                'columna': int(source_window.col_off),
                                'filas': int(source_window.height), 'columnas': int(source_window.width),
                                'regla': 'centros_de_pixel_dentro_del_bloque_permitido',
                                'sha256_bytes_ventana_permitida': digest.hexdigest()})
            datos = datos_leidos.astype('float32').filled(0)
            parcial = np.zeros_like(mensual)
            reproject(datos, parcial, src_transform=fuente.window_transform(source_window),
                      src_crs=fuente.crs, dst_transform=destino_transform, dst_crs=crs,
                      resampling=Resampling.average)
            mensual += parcial
    anual = mensual.reshape(12, 9, alto, ancho).sum(axis=0)
    valido = anual.sum(axis=0) > 0
    clases = np.where(valido, anual.argmax(axis=0), 255).astype('uint8')
    return clases, ventanas_dw


def _inferir_marco_isla(isla, config, modelo, normalizador, incluir_filas=True):
    """Predice únicamente las ventanas completas de los bloques permitidos."""
    from .mlp import predict_proba

    grupo = grupo_piloto(isla)
    particion, bloques = _particion(isla)
    from .dw_descarga_local import plan_teselas
    teselas_dw = plan_teselas(isla, int(config['anio']))
    carpeta = RAIZ / 'data/interim/1b'
    rutas = [carpeta / f'{isla}_2024_{t}.tif' for t in ('calida', 'garua')]
    rutas += [RAIZ / 'data/interim/dem30' / f'{isla}_{nombre}.tif'
              for nombre in ('elevacion', 'pendiente')]
    faltan = [str(r) for r in rutas if not r.is_file()]
    if faltan:
        raise FileNotFoundError('Faltan entradas del marco: ' + ', '.join(faltan))
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text(encoding='utf-8'))
    if cfg['dw_mensual']['clases'] != list(CLASES_19C[:9]) or config['clases'] != list(CLASES_19C[:9]):
        raise ValueError('La taxonomía del piloto no coincide con stage1b.yaml')
    from .dw_mensual import _clases
    if list(_clases()) != list(CLASES_19C[:9]):
        raise ValueError('El orden de clases del modelo no coincide con la fuente de configuración')
    with rasterio.open(rutas[0]) as referencia:
        meta = (referencia.shape, referencia.transform, referencia.crs)
        if not referencia.transform.is_rectilinear or abs(referencia.transform.a) != 30 or abs(referencia.transform.e) != 30:
            raise ValueError('El marco no usa una rejilla rectilínea de 30 m')
        forma, transformada, crs = meta
        cols = np.arange(forma[1])
        rows = np.arange(forma[0])
        xs = transformada.c + (cols + .5) * transformada.a
        ys = transformada.f + (rows + .5) * transformada.e
        bx = np.floor(xs / cfg['particiones']['bloque_m']).astype(int)
        by = np.floor(ys / cfg['particiones']['bloque_m']).astype(int)
    for ruta in rutas[1:]:
        with rasterio.open(ruta) as fuente:
            if (fuente.shape, fuente.transform, fuente.crs) != meta:
                raise ValueError(f'Entrada fuera de la rejilla: {ruta}')
    aoi_data = json.loads((RAIZ / cfg['islas']['aoi'][isla]).read_text(encoding='utf-8'))
    geom = aoi_data['geometry'] if aoi_data['type'] == 'Feature' else aoi_data
    geom = transform_geom('EPSG:4326', crs, geom)
    historicos = _puntos_historicos(isla, crs, transformada)
    minimo = cfg['composicion']['min_observaciones_por_pixel_temporada_anio']
    candidatos = []
    conteos_estrato = {nombre: 0 for nombre in (*config['estratos_prioritarios'], 'residual')}
    conteos_origen = {}
    n_validos = 0
    entropia_maxima = None
    digests_entradas = [hashlib.sha256() for _ in rutas]
    ventanas_leidas = []
    ventanas_dw_leidas = []
    digests_dw_por_tesela = {}
    with contextlib.ExitStack() as stack:
        fuentes = [stack.enter_context(rasterio.open(ruta)) for ruta in rutas]
        for bloque_x, bloque_y in sorted(bloques):
            columnas = np.flatnonzero(bx == bloque_x)
            filas = np.flatnonzero(by == bloque_y)
            if not len(columnas) or not len(filas):
                continue
            ventana = Window(int(columnas[0]), int(filas[0]), len(columnas), len(filas))
            if len(columnas) != int(ventana.width) or len(filas) != int(ventana.height):
                raise ValueError('Un bloque permitido no forma una ventana raster continua')
            transformada_ventana = fuentes[0].window_transform(ventana)
            tierra = geometry_mask([geom], out_shape=(len(filas), len(columnas)),
                                    transform=transformada_ventana, invert=True)
            bloque_id = f'{bloque_x}:{bloque_y}'
            capas = []
            for indice, fuente in enumerate(fuentes[:2]):
                leido = fuente.read(indexes=list(range(1, 8)), window=ventana, masked=True)
                digests_entradas[indice].update(bloque_id.encode())
                digests_entradas[indice].update(np.ascontiguousarray(leido.data).tobytes())
                digests_entradas[indice].update(np.ascontiguousarray(np.ma.getmaskarray(leido)).tobytes())
                capas.append(leido.astype('float32').filled(np.nan))
            dem = []
            for offset, fuente in enumerate(fuentes[2:], start=2):
                leido = fuente.read(1, window=ventana, masked=True)
                digests_entradas[offset].update(bloque_id.encode())
                digests_entradas[offset].update(np.ascontiguousarray(leido.data).tobytes())
                digests_entradas[offset].update(np.ascontiguousarray(np.ma.getmaskarray(leido)).tobytes())
                dem.append(leido.astype('float32').filled(np.nan))
            ventanas_leidas.append({'bloque_x': int(bloque_x), 'bloque_y': int(bloque_y),
                                    'filas': int(ventana.height), 'columnas': int(ventana.width)})
            dw_cruda, dw_bloque = _clase_dw_cruda_ventana(isla, ventana, transformada, crs, teselas_dw)
            for lectura in dw_bloque:
                lectura['bloque_x'] = int(bloque_x)
                lectura['bloque_y'] = int(bloque_y)
                ventanas_dw_leidas.append(lectura)
                digest_tile = digests_dw_por_tesela.setdefault(lectura['tesela'], hashlib.sha256())
                digest_tile.update(f"{bloque_id}:{lectura['fila']}:{lectura['columna']}".encode())
                digest_tile.update(lectura['sha256_bytes_ventana_permitida'].encode())
            valido = tierra & np.isfinite(dem[0]) & np.isfinite(dem[1])
            for capa in capas:
                valido &= np.isfinite(capa[:6]).all(axis=0) & (capa[6] >= minimo)
            local_fila, local_col = np.where(valido)
            if not len(local_fila):
                continue
            fila_abs, col_abs = local_fila + int(ventana.row_off), local_col + int(ventana.col_off)
            nuevos = np.array([tuple(rc) not in historicos for rc in zip(fila_abs, col_abs)])
            if not nuevos.any():
                continue
            local_fila, local_col = local_fila[nuevos], local_col[nuevos]
            fila_abs, col_abs = fila_abs[nuevos], col_abs[nuevos]
            x = np.column_stack([capa[i, local_fila, local_col] / 10000
                                 for capa in capas for i in range(6)] +
                                [d[local_fila, local_col] for d in dem]).astype('float32')
            x[:, :12] = normalizador(x[:, :12])
            probabilidades = predict_proba(modelo, x, device='cpu')
            pred = probabilidades.argmax(axis=1)
            entropia = -(np.where(probabilidades > 0, probabilidades * np.log(np.maximum(probabilidades, 1e-12)), 0)).sum(axis=1) / math.log(9)
            clase_dw = dw_cruda[local_fila, local_col]
            estratos, origen = estrato_piloto(pred, clase_dw, entropia,
                                               config['umbral_entropia_normalizada'])
            n_validos += len(estratos)
            if len(entropia):
                entropia_maxima = max(float(entropia.max()), entropia_maxima or 0.0)
            xs_abs, ys_abs = transformada * (col_abs + .5, fila_abs + .5)
            lons, lats = transform(crs, 'EPSG:4326', xs_abs.tolist(), ys_abs.tolist())
            if incluir_filas:
                for fila, columna, estrato, origen_clase, clase, clase_cruda, pmax, h, lon, lat in zip(
                        fila_abs, col_abs, estratos, origen, pred, clase_dw,
                        probabilidades.max(axis=1), entropia, lons, lats):
                    candidatos.append({'isla': isla, 'anio': int(config['anio']), 'fila': int(fila),
                                       'columna': int(columna), 'lon': float(lon), 'lat': float(lat),
                                       'estrato': str(estrato), 'origen_estrato': str(origen_clase),
                                       'clase_modelo': CLASES_19C[int(clase)],
                                       'clase_dw_cruda': int(clase_cruda),
                                       'probabilidad_maxima': float(pmax), 'entropia': float(h)})
            else:
                for nombre, n in zip(*np.unique(estratos, return_counts=True)):
                    conteos_estrato[str(nombre)] += int(n)
                for s, o in zip(estratos, origen):
                    clave = (str(s), str(o))
                    conteos_origen[clave] = conteos_origen.get(clave, 0) + 1
    conteos = ({nombre: sum(f['estrato'] == nombre for f in candidatos)
                for nombre in (*config['estratos_prioritarios'], 'residual')} if incluir_filas else conteos_estrato)
    meta_marco = {'isla': isla, 'grupo': grupo, 'bloques_particion': len(bloques),
                  'celdas_validas_sin_referencia_historica': n_validos if not incluir_filas else len(candidatos),
                  'superficie_celdas_validas_km2': (n_validos if not incluir_filas else len(candidatos)) * 900 / 1e6,
                  'N_por_estrato': conteos,
                  'N_builtin_directo': conteos.get('built_directo', 0),
                  'N_built_omision_DW': conteos.get('built_omision_dw', 0),
                  'N_crops_directo': conteos.get('crops_directo', 0),
                  'N_crops_omision_DW': conteos.get('crops_omision_dw', 0),
                  'entropia_maxima': entropia_maxima if not incluir_filas else max((f['entropia'] for f in candidatos), default=None),
                  'fuente_particion': str(particion.relative_to(RAIZ)),
                  'entradas_2024': [str(r.relative_to(RAIZ)) for r in rutas],
                  'n_ventanas_permitidas_particion': len(bloques),
                  'n_ventanas_raster_leidas': len(ventanas_leidas),
                  'ventanas_raster_leidas': ventanas_leidas,
                  'hash_sha256_bytes_ventanas_leidas_por_entrada': {
                      str(r.relative_to(RAIZ)): d.hexdigest() for r, d in zip(rutas, digests_entradas)},
                  'n_ventanas_permitidas_dw_leidas': len(ventanas_dw_leidas),
                  'teselas_dw_crudas_usadas': sorted(digests_dw_por_tesela),
                  'hash_sha256_por_tesela_dw_solo_ventanas_permitidas': {
                      nombre: digest.hexdigest() for nombre, digest in sorted(digests_dw_por_tesela.items())},
                  'ventanas_dw_crudas_leidas': ventanas_dw_leidas,
                  'prediccion_solo_en_bloques_permitidos': True}
    return candidatos, meta_marco


def resumen_diseno_piloto(conteos, cuotas, n_total, n_objetivo=30):
    """Calcula cuotas, residual y probabilidades marginales del sorteo bifásico."""
    if not isinstance(n_total, int) or n_total < 0 or not isinstance(n_objetivo, int) or n_objetivo < 0:
        raise ValueError('Tamaños del marco y objetivo deben ser enteros no negativos')
    if any(not isinstance(v, int) or v < 0 for v in conteos.values()):
        raise ValueError('Conteos estratificados deben ser enteros no negativos')
    if any(not isinstance(v, int) or v < 0 for v in cuotas.values()):
        raise ValueError('Cuotas deben ser enteros no negativos')
    if sum(conteos.values()) != n_total:
        raise ValueError('La suma de los estratos no coincide con N_total')
    q = {h: min(cuotas[h], conteos.get(h, 0)) for h in cuotas}
    N_res = n_total - sum(q.values())
    n_res = min(max(0, n_objetivo - sum(q.values())), N_res)
    pi = {}
    for h, q_h in q.items():
        N_h = conteos[h]
        pi[h] = (q_h / N_h + (1 - q_h / N_h) * n_res / N_res
                 if N_h and N_res else (1.0 if N_h and q_h == N_h else None))
    return {'q': q, 'N_residual': N_res, 'n_residual': n_res,
            'pi_residual': n_res / N_res if N_res else None,
            'pi_marginal': pi, 'n_final': sum(q.values()) + n_res}


def preflight_v2_piloto(config_path=None, archivo_salida='preflight_v2.json'):
    """Recuenta estratos permitidos sin guardar coordenadas ni sortear."""
    config_path = Path(config_path) if config_path else RAIZ / 'configs/validacion_19c_piloto.yaml'
    if archivo_salida not in ('preflight_v2.json', 'preflight_v2b.json', 'preflight_v2c.json', 'preflight_v3.json'):
        raise ValueError('Nombre de salida de preflight no permitido')
    salida = RAIZ / 'results/metrics/validacion_19c_piloto' / archivo_salida
    if salida.exists():
        raise FileExistsError('preflight_v2 ya existe; no se sobrescribe')
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if (len(config['estratos_prioritarios']) != 8
            or sum(config['metodo_muestreo']['cuotas'].values()) != config['maximo_celdas_por_isla']):
        raise ValueError('Cuotas de los ocho estratos deben sumar el objetivo por isla')
    precedencia = ['built_directo_v3', 'crops_directo_v3',
                   'built_omision_dw_fuera_de_ambos_directos',
                   'crops_omision_dw_fuera_de_ambos_directos', 'trees_v3', 'grass_v3',
                   'shrub_and_scrub_v3', 'ambiguo_entropia']
    if config['metodo_muestreo']['precedencia'] != precedencia:
        raise ValueError('La precedencia debe conservar primero ambas predicciones directas v3')
    if not (RAIZ / 'results/metrics/validacion_19c_piloto/preflight.json').is_file():
        raise FileNotFoundError('Falta preflight_v1 para declarar su estado')
    modelo, normalizador, huellas = _modelo_congelado()
    resumen = {'version': archivo_salida.removeprefix('preflight_').removesuffix('.json'),
               'estado': 'preflight_revisable_sin_sorteo',
               'preflight_v1': 'preliminar; excluido del sorteo por omitir candidatos DW crudos',
               'config_sha256': _sha256(config_path), 'modelo_y_normalizador_sha256': huellas,
               'metodo': config['metodo_muestreo'], 'cuotas_por_estrato': config['metodo_muestreo']['cuotas'],
               'incluye_dw_crudo_omision': True, 'coordenadas_y_marco_completo_persistidos': False,
               'seleccion_ejecutada': False, 'islas': {}}
    hashes_particiones = {}
    for isla in ('san_cristobal', 'isabela', 'fernandina'):
        frame, meta = _inferir_marco_isla(isla, config, modelo, normalizador, incluir_filas=False)
        ruta_particion = RAIZ / meta['fuente_particion']
        hashes_particiones[isla] = _sha256(ruta_particion)
        conteos = {k: int(meta['N_por_estrato'].get(k, 0)) for k in (*config['estratos_prioritarios'], 'residual')}
        origenes = {'built_directo': meta['N_builtin_directo'], 'built_omision_dw': meta['N_built_omision_DW'],
                    'crops_directo': meta['N_crops_directo'], 'crops_omision_dw': meta['N_crops_omision_DW']}
        n_total = int(meta['celdas_validas_sin_referencia_historica'])
        diseno = resumen_diseno_piloto(
            conteos, config['metodo_muestreo']['cuotas'], n_total,
            int(config['maximo_celdas_por_isla']))
        q, marco_residual = diseno['q'], diseno['N_residual']
        n_residual = diseno['n_residual']
        meta['origen_built_crops'] = origenes
        meta['N_total_marco'] = n_total
        meta['q_directo_por_estrato'] = q
        meta['N_residual_despues_de_fase_directa'] = marco_residual
        meta['n_residual_potencial'] = n_residual
        meta['pi_residual_potencial'] = diseno['pi_residual']
        meta['pi_marginal_potencial_por_estrato'] = diseno['pi_marginal']
        meta['tamano_piloto_potencial'] = diseno['n_final']
        meta['seleccion_realizada'] = False
        resumen['islas'][isla] = meta
    resumen['hashes_particiones'] = hashes_particiones
    resumen['fernandina_dominio_final'] = dominio_final_fernandina()
    resumen['limitacion'] = 'Wayback no precargado ni usado para elegibilidad; cobertura y fecha de adquisición se registran por celda durante anotación, sin reemplazo por fallo VHR.'
    salida.parent.mkdir(parents=True, exist_ok=True)
    with salida.open('x', encoding='utf-8') as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False)
        archivo.write('\n')
    return resumen


def exportar_pi_preflight_v3():
    """Crea un sidecar de π ligado al hash de la tabla completa de preflight v3."""
    base = RAIZ / 'results/metrics/validacion_19c_piloto'
    origen = base / 'preflight_v3.json'
    destino = base / 'preflight_v3_pi.json'
    if not origen.is_file() or destino.exists():
        raise FileExistsError('Se requiere preflight v3 y un sidecar π nuevo')
    preflight = json.loads(origen.read_text(encoding='utf-8'))
    if preflight.get('seleccion_ejecutada') is not False:
        raise ValueError('El preflight debe permanecer sin sorteo')
    resumen = {'sha256_preflight_v3': _sha256(origen),
               'formula_prioridad': 'q_h/N_h + (1-q_h/N_h)*n_residual/N_residual',
               'formula_residual': 'n_residual/N_residual',
               'islas': {isla: {k: meta[k] for k in (
                   'N_total_marco', 'q_directo_por_estrato', 'N_residual_despues_de_fase_directa',
                   'n_residual_potencial', 'pi_residual_potencial',
                   'pi_marginal_potencial_por_estrato', 'tamano_piloto_potencial')}
                   for isla, meta in preflight['islas'].items()},
               'estado': 'diseno_sin_sorteo'}
    with destino.open('x', encoding='utf-8') as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False)
        archivo.write('\n')
    return resumen


def preflight_piloto(config_path=None):
    """Alias histórico que ya no escribe el marco v1 de gran tamaño."""
    return preflight_v2_piloto(config_path, archivo_salida='preflight_v3.json')


def seleccionar_piloto(config_path=None):
    """Reproduce los marcos v3 y exige unlock auditado antes de sortear."""
    config_path = Path(config_path) if config_path else RAIZ / 'configs/validacion_19c_piloto.yaml'
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    base = RAIZ / 'results/metrics/validacion_19c_piloto'
    preflight_path, pi_path = base / 'preflight_v3.json', base / 'preflight_v3_pi.json'
    unlock_path = base / 'seleccion_desbloqueada.json'
    salida = RAIZ / 'data/reference/validacion_19c_piloto/lecturas_v3'
    resumen_path = base / 'seleccion_v3.json'
    if not preflight_path.is_file() or not pi_path.is_file():
        raise RuntimeError('Faltan preflight_v3 o su sidecar de π')
    hash_preflight, hash_pi = _sha256(preflight_path), _sha256(pi_path)
    if not unlock_path.is_file():
        raise RuntimeError('Sorteo bloqueado: falta desbloqueo registrado tras auditoría')
    unlock = json.loads(unlock_path.read_text(encoding='utf-8'))
    if (unlock.get('estado') != 'aprobado' or unlock.get('sha256_preflight_v3') != hash_preflight
            or unlock.get('sha256_preflight_v3_pi') != hash_pi
            or unlock.get('config_sha256') != _sha256(config_path)):
        raise RuntimeError('El desbloqueo no corresponde al preflight v3 revisado')
    if salida.exists() or resumen_path.exists():
        raise FileExistsError('La salida del sorteo v3 ya existe; no se sobrescribe')
    preflight = json.loads(preflight_path.read_text(encoding='utf-8'))
    if _sha256(config_path) != preflight.get('config_sha256'):
        raise RuntimeError('La configuración no coincide con el preflight v3')
    modelo, normalizador, huellas = _modelo_congelado()
    if huellas != preflight['modelo_y_normalizador_sha256']:
        raise RuntimeError('Cambió el modelo o normalizador; sorteo cancelado')
    seleccion, resumen = [], {'semilla': int(config['semilla']), 'sha256_preflight_v3': hash_preflight,
        'sha256_preflight_v3_pi': hash_pi, 'islas': {}, 'seleccion_realizada': True,
        'alcance': 'piloto enriquecido; no estima exactitud insular'}
    for indice, isla in enumerate(('san_cristobal', 'isabela', 'fernandina')):
        frame, meta = _inferir_marco_isla(isla, config, modelo, normalizador, incluir_filas=True)
        esperado = preflight['islas'][isla]
        claves = ('N_por_estrato', 'celdas_validas_sin_referencia_historica',
            'n_ventanas_raster_leidas', 'ventanas_raster_leidas',
            'hash_sha256_bytes_ventanas_leidas_por_entrada', 'n_ventanas_permitidas_dw_leidas',
            'teselas_dw_crudas_usadas', 'hash_sha256_por_tesela_dw_solo_ventanas_permitidas',
            'ventanas_dw_crudas_leidas')
        if any(meta.get(k) != esperado.get(k) for k in claves):
            raise RuntimeError(f'La reproducción del marco v3 cambió en {isla}; sorteo cancelado')
        if _sha256(RAIZ / meta['fuente_particion']) != preflight['hashes_particiones'][isla]:
            raise RuntimeError(f'Cambió la partición de {isla}; sorteo cancelado')
        conteos = meta['N_por_estrato']
        diseno = resumen_diseno_piloto(conteos, config['metodo_muestreo']['cuotas'],
                                       len(frame), int(config['maximo_celdas_por_isla']))
        estratos = np.asarray([r['estrato'] for r in frame], dtype=object)
        ids_directos, _ = seleccionar_estratificado(
            estratos, config['metodo_muestreo']['cuotas'], int(config['semilla']) + indice)
        directos = set(ids_directos)
        pool_residual = np.asarray([i for i in range(len(frame)) if i not in directos], dtype=int)
        if len(pool_residual) != diseno['N_residual']:
            raise RuntimeError('El denominador residual difiere del preflight; sorteo cancelado')
        rng = np.random.default_rng(np.random.SeedSequence([int(config['semilla']) + indice, 2024, 1]))
        ids_residuales = rng.permutation(pool_residual)[:diseno['n_residual']].tolist()
        fases = [(idx, 'directa') for idx in ids_directos] + [(idx, 'residual') for idx in ids_residuales]
        for idx, fase in fases:
            fila = frame[idx].copy()
            estrato = fila['estrato']
            N_h = conteos[estrato] if estrato in diseno['q'] else conteos['residual']
            q_h = diseno['q'].get(estrato, 0)
            pi = diseno['pi_marginal'][estrato] if estrato in diseno['q'] else diseno['pi_residual']
            fila.update(N_h=N_h, q_h=q_h, N_total=len(frame), N_residual=diseno['N_residual'],
                        n_residual=diseno['n_residual'], pi=pi, fase_muestreo=fase)
            fila['point_id'] = 'P' + hashlib.sha256(
                f"{config['semilla']}|{isla}|{fila['fila']}|{fila['columna']}".encode()).hexdigest()[:12].upper()
            fila['enlace_wayback'] = enlace_wayback(fila['lon'], fila['lat'])
            seleccion.append(fila)
        resumen['islas'][isla] = {'N_por_estrato': conteos, 'q_directo_por_estrato': diseno['q'],
            'pi_marginal_por_estrato': diseno['pi_marginal'], 'N_residual': diseno['N_residual'],
            'n_residual': diseno['n_residual'], 'pi_residual': diseno['pi_residual'],
            'n_seleccionado': len(fases), 'n_por_fase': {'directa': len(ids_directos), 'residual': len(ids_residuales)}}
        del frame
    if len(seleccion) > 90 or len({r['point_id'] for r in seleccion}) != len(seleccion):
        raise ValueError('Tamaño o IDs de muestra inválidos')
    salida.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.lecturas_19c_v3-', dir=salida.parent) as tmp:
        temporal = Path(tmp)
        maestro = temporal / 'tabla_maestra.csv'
        with maestro.open('x', encoding='utf-8', newline='') as archivo:
            writer = csv.DictWriter(archivo, fieldnames=list(seleccion[0]))
            writer.writeheader(); writer.writerows(seleccion)
        for lector in config['lectores']:
            exportar_ciego(seleccion, temporal / f'lecturas_ciegas_{lector}.csv', lector)
        resumen['sha256_tabla_maestra'] = _sha256(maestro)
        temporal.rename(salida)
    with resumen_path.open('x', encoding='utf-8') as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False)
        archivo.write('\n')
    return resumen


def dominio_final_fernandina():
    """Audita el alcance geométrico remanente; no abre datos ni predicciones finales."""
    from shapely.geometry import Polygon, shape
    from pyproj import Transformer
    from shapely.ops import transform as shapely_transform, unary_union

    isla = 'fernandina'
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text(encoding='utf-8'))
    ruta, _ = _particion(isla)
    with ruta.open(encoding='utf-8', newline='') as archivo:
        filas = list(csv.DictReader(archivo))
    adaptacion = {(int(f['bloque_x']), int(f['bloque_y'])) for f in filas if f['grupo'] == 'adaptacion'}
    evaluacion = {(int(f['bloque_x']), int(f['bloque_y'])) for f in filas if f['grupo'] == 'evaluacion'}
    ruta_hist = RAIZ / 'data/reference/validacion/puntos_ciegos_fernandina.csv'
    with ruta_hist.open(encoding='utf-8', newline='') as archivo:
        coords = [(float(f['lon']), float(f['lat'])) for f in csv.DictReader(archivo)]
    xs, ys = transform('EPSG:4326', cfg['islas']['crs'][isla],
                       [p[0] for p in coords], [p[1] for p in coords])
    lado = cfg['particiones']['bloque_m']
    historial = {(math.floor(x / lado), math.floor(y / lado)) for x, y in zip(xs, ys)}
    aoi_data = json.loads((RAIZ / cfg['islas']['aoi'][isla]).read_text(encoding='utf-8'))
    aoi = shape(aoi_data['geometry'] if aoi_data['type'] == 'Feature' else aoi_data)
    transformador = Transformer.from_crs('EPSG:4326', cfg['islas']['crs'][isla], always_xy=True)
    aoi = shapely_transform(transformador.transform, aoi)
    poly = lambda b: Polygon([(b[0]*lado, b[1]*lado), ((b[0]+1)*lado, b[1]*lado),
                              ((b[0]+1)*lado, (b[1]+1)*lado), (b[0]*lado, (b[1]+1)*lado)])
    adapt_geom = unary_union([poly(b) for b in adaptacion])
    eval_blocks = [b for b in evaluacion if b not in historial]
    buffer = adapt_geom.buffer(cfg['particiones']['franja_primaria_m'])
    area = sum(poly(b).intersection(aoi).difference(buffer).area for b in eval_blocks)
    return {'bloques_evaluacion_con_punto_historico_excluidos': len(eval_blocks),
            'bloques_evaluacion_totales': len(evaluacion),
            'bloques_adaptacion': len(adaptacion),
            'area_final_remanente_km2': area / 1e6,
            'porcentaje_area_aoi': 100 * area / aoi.area if aoi.area else None,
            'rango': 'solo geometría del dominio final Fernandina; no es representativo de toda la isla'}


def estrato_piloto(prediccion, dw_cruda, entropia, umbral):
    """Separa predicciones directas de omisiones DW en estratos ocultos disjuntos."""
    prediccion, dw_cruda = np.asarray(prediccion), np.asarray(dw_cruda)
    entropia = np.asarray(entropia, dtype=float)
    if prediccion.shape != entropia.shape or dw_cruda.shape != prediccion.shape or prediccion.ndim != 1:
        raise ValueError('Predicciones, Dynamic World y entropía deben estar alineados')
    if not np.isfinite(entropia).all() or not np.isfinite(umbral) or not 0 <= umbral <= 1:
        raise ValueError('Entropía o umbral inválidos')
    if not np.isin(prediccion, range(9)).all():
        raise ValueError('Predicciones fuera de la taxonomía Dynamic World')
    if not np.isin(dw_cruda, [*range(9), 255]).all():
        raise ValueError('Dynamic World crudo fuera de taxonomía')
    estrato = np.full(prediccion.shape, 'residual', dtype=object)
    origen = np.full(prediccion.shape, 'residual', dtype=object)
    built_directo = prediccion == 6
    crops_directo = prediccion == 4
    estrato[built_directo] = 'built_directo'; origen[built_directo] = 'v3_directa'
    estrato[crops_directo] = 'crops_directo'; origen[crops_directo] = 'v3_directa'
    built_omision = (estrato == 'residual') & (dw_cruda == 6)
    estrato[built_omision] = 'built_omision_dw'; origen[built_omision] = 'omision_dw'
    crops_omision = (estrato == 'residual') & (dw_cruda == 4)
    estrato[crops_omision] = 'crops_omision_dw'; origen[crops_omision] = 'omision_dw'
    for clase, nombre in ((1, 'trees'), (2, 'grass'), (5, 'shrub_and_scrub')):
        mascara = (prediccion == clase) & (estrato == 'residual')
        estrato[mascara] = nombre; origen[mascara] = 'v3_directa'
    ambigua = (entropia >= umbral) & (estrato == 'residual')
    estrato[ambigua] = 'ambiguo'; origen[ambigua] = 'entropia_v3'
    return estrato, origen


def seleccionar_estratificado(estratos, cuotas, semilla):
    """Selecciona SRS sin reemplazo por estrato, sin trasladar cuotas faltantes."""
    estratos = np.asarray(estratos, dtype=object)
    if estratos.ndim != 1 or not np.isfinite(semilla) or int(semilla) != semilla or semilla < 0:
        raise ValueError('Estratos o semilla inválidos')
    if any(not isinstance(n, (int, np.integer)) or n < 0 for n in cuotas.values()):
        raise ValueError('Cuotas no negativas enteras requeridas')
    seleccion, resumen = [], {}
    for nombre, cuota in cuotas.items():
        candidatos = np.flatnonzero(estratos == nombre)
        rng = np.random.default_rng(np.random.SeedSequence([int(semilla), len(resumen)]))
        n = min(int(cuota), len(candidatos))
        elegidos = rng.permutation(candidatos)[:n]
        seleccion.extend(elegidos.tolist())
        resumen[nombre] = {'N_h': int(len(candidatos)), 'n_h': n,
                           'pi': float(n / len(candidatos)) if len(candidatos) else None}
    return seleccion, resumen


def validar_ciego(ruta):
    """Rechaza tablas con auxiliares o respuestas, y exige IDs únicos y coordenadas."""
    with Path(ruta).open(encoding='utf-8', newline='') as archivo:
        lector = csv.DictReader(archivo)
        columnas = tuple(lector.fieldnames or ())
        filas = list(lector)
    if columnas != ARCHIVO_CIEGO_COLUMNAS or not filas:
        raise ValueError('El CSV no cumple el esquema ciego 19C')
    ids = [fila['point_id'] for fila in filas]
    if len(ids) != len(set(ids)) or any(not i for i in ids):
        raise ValueError('IDs ciegos vacíos o duplicados')
    for fila in filas:
        if fila['isla'] not in ('san_cristobal', 'isabela', 'fernandina') or fila['anio'] != '2024':
            raise ValueError('Panel ciego inválido')
        try:
            lon, lat = float(fila['lon']), float(fila['lat'])
        except (TypeError, ValueError) as error:
            raise ValueError('Coordenadas ciegas inválidas') from error
        if not -180 <= lon <= 180 or not -90 <= lat <= 90:
            raise ValueError('Coordenadas ciegas fuera de rango')
    return ids


def exportar_ciego(filas, ruta, lector):
    """Exporta una copia de lectura sin estratos, predicciones ni pesos; nunca sobrescribe."""
    ruta = Path(ruta)
    if ruta.exists():
        raise FileExistsError(ruta)
    if lector not in ('A', 'B'):
        raise ValueError('Lector debe ser A o B')
    ruta.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(np.random.SeedSequence([sum(map(ord, lector)), len(filas)]))
    orden = rng.permutation(len(filas))
    rows = []
    for i in orden:
        fila = filas[i]
        rows.append({k: fila[k] for k in ARCHIVO_CIEGO_COLUMNAS})
    with ruta.open('x', encoding='utf-8', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=ARCHIVO_CIEGO_COLUMNAS)
        escritor.writeheader()
        escritor.writerows(rows)
    validar_ciego(ruta)
    return ruta


def resumen_lecturas(lecturas_a, lecturas_b, clases=CLASES_19C, estudio=None):
    """Resume pares humanos completos; mantiene pendiente el acuerdo si faltan."""
    tiempos = [float(r['segundos']) for r in (*lecturas_a, *lecturas_b)
               if r.get('segundos') not in (None, '')]
    base = {'cohen_kappa': None, 'tiempo_medio_segundos': float(np.mean(tiempos)) if tiempos else None,
            'tiempo_mediano_segundos': float(np.median(tiempos)) if tiempos else None,
            'acuerdo_total': None, 'abstencion_porcentaje': None,
            'porcentaje_pares_completos': None, 'n_pares_completos': 0,
            'matriz_desacuerdos': None, 'acuerdo_por_clase': None,
            'clases_identificables': [], 'esfuerzo_proyectado_horas': None}
    if not lecturas_a or not lecturas_b:
        return {'estado': 'pendiente_dos_lecturas', **base}
    a, b = {r['point_id']: r for r in lecturas_a}, {r['point_id']: r for r in lecturas_b}
    if len(a) != len(lecturas_a) or len(b) != len(lecturas_b):
        raise ValueError('IDs duplicados en archivo de anotación')
    if set(a) != set(b):
        raise ValueError('Los archivos de ambos lectores no contienen los mismos IDs')
    ids = sorted(i for i in a if a[i].get('clase_real') and b[i].get('clase_real'))
    base['porcentaje_pares_completos'] = 100 * len(ids) / len(a) if a else None
    base['n_pares_completos'] = len(ids)
    if not ids:
        return {'estado': 'pendiente_pares_completos', **base}
    la = [a[i]['clase_real'] for i in ids]
    lb = [b[i]['clase_real'] for i in ids]
    if set(la + lb) - set(clases):
        raise ValueError('Respuesta fuera de la taxonomía 19C')
    matriz = confusion_matrix(la, lb, labels=list(clases))
    desacuerdos = {c: {d: int(matriz[i, j]) for j, d in enumerate(clases) if matriz[i, j]}
                   for i, c in enumerate(clases) if matriz[i].any()}
    acuerdo = float(np.mean(np.asarray(la) == np.asarray(lb)))
    por_clase = {}
    for i, clase in enumerate(clases):
        tp = int(matriz[i, i])
        fp = int(matriz[:, i].sum() - tp)
        fn = int(matriz[i, :].sum() - tp)
        positivos = sum(x == clase or y == clase for x, y in zip(la, lb))
        f1_acuerdo = float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else None
        por_clase[clase] = {'acuerdo_positivo': f1_acuerdo,
            'pares_con_clase': positivos, 'acuerdos': tp,
            'limite_inferior_ic95': None,
            'estado_identificabilidad': ('insuficiente_soporte' if positivos < 30 else 'ic95_no_estimado'),
            'identificable_en_piloto': False}
    proyeccion = None
    if estudio:
        proyeccion = (estudio['lecturas_primarias'] + estudio['segundas_lecturas']) * (np.mean(tiempos) if tiempos else 0) / 3600
        proyeccion += estudio['revisiones_adicionales'] * estudio['minutos_revision'] / 60
        proyeccion += estudio['preparacion_horas']
    return {'estado': 'analizado_descriptivo', 'n_pares': len(ids),
            'n_pares_completos': len(ids),
            'n_ids': len(a), 'porcentaje_pares_completos': base['porcentaje_pares_completos'],
            'cohen_kappa': float(cohen_kappa_score(la, lb, labels=list(clases)))
            if len(set(la + lb)) > 1 else None,
            'acuerdo_total': acuerdo,
            'abstencion_porcentaje': 100 * np.mean(np.asarray(la + lb) == 'indeterminado'),
            'mixto_porcentaje': 100 * np.mean(np.asarray(la + lb) == 'mixto'),
            'tiempo_medio_segundos': float(np.mean(tiempos)) if tiempos else None,
            'tiempo_mediano_segundos': float(np.median(tiempos)) if tiempos else None,
            'matriz_desacuerdos': desacuerdos, 'acuerdo_por_clase': por_clase,
            'clases_identificables': [c for c, r in por_clase.items() if r['identificable_en_piloto']],
            'esfuerzo_proyectado_horas': float(proyeccion) if proyeccion is not None else None,
            'nota': 'Piloto enriquecido: acuerdo descriptivo, no exactitud del mapa ni de toda la isla. La identificabilidad requiere el IC95% ponderado por diseño del protocolo 79; no se declara sin ese IC.'}
