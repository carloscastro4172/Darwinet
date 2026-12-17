"""Piloto 19D de verificación ciega de pseudoetiquetas Dynamic World."""

from __future__ import annotations

import base64
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import uuid

import numpy as np
import rasterio
from rasterio.transform import Affine, array_bounds
from rasterio.warp import transform as reproyectar_coordenadas, transform_bounds
import requests
import yaml

from .split import block_indices, stratified_by_block

RAIZ = Path(__file__).resolve().parents[2]
CLASES_DW = ('water', 'trees', 'grass', 'flooded_vegetation', 'crops',
             'shrub_and_scrub', 'built', 'bare', 'snow_and_ice')
COLORES_DW = ('#419bdf', '#397d49', '#88b053', '#7a87c6', '#e49635',
              '#dfc35a', '#c4281b', '#a59b8f', '#b39fe1')
RESPUESTAS = ('si', 'no', 'indeterminado')
CIEGO_COLUMNAS = ('point_id', 'isla', 'anio', 'lon', 'lat', 'clase_candidata')
RESPUESTA_COLUMNAS = CIEGO_COLUMNAS + (
    'lector_id', 'anotador', 'respuesta', 'clase_confirmada', 'clase_corregida', 'fecha_respuesta_utc',
    'fecha_adquisicion_vhr', 'proveedor_vhr', 'fuente_vhr', 'release_vhr',
    'resolucion_vhr_m', 'fuentes_evidencia', 'escenas_sentinel2', 'notas',
    'segundos',
)


def cargar_configuracion(ruta=None):
    ruta = Path(ruta) if ruta else RAIZ / 'configs/validacion_19d.yaml'
    with ruta.open(encoding='utf-8') as archivo:
        config = yaml.safe_load(archivo)
    if config['clases'] != list(CLASES_DW):
        raise ValueError('El orden de clases no coincide con stage1b.yaml')
    with (RAIZ / 'configs/stage1b.yaml').open(encoding='utf-8') as archivo:
        clases_base = yaml.safe_load(archivo)['dw_mensual']['clases']
    if clases_base != list(CLASES_DW):
        raise ValueError('La configuración 19D no coincide con stage1b.yaml')
    return config


def inventario_clases(crudas, filtradas, validas, retenidas, clases=CLASES_DW):
    """Cuenta soporte antes de reglas, después de reglas y después de retención."""
    crudas, filtradas = np.asarray(crudas), np.asarray(filtradas)
    validas, retenidas = np.asarray(validas, dtype=bool), np.asarray(retenidas, dtype=bool)
    if not (crudas.shape == filtradas.shape == validas.shape == retenidas.shape):
        raise ValueError('Los mapas, la máscara válida y la máscara retenida deben coincidir')
    filas = []
    for codigo, nombre in enumerate(clases):
        n_crudo = int((validas & (crudas == codigo)).sum())
        n_limpio = int((validas & (filtradas == codigo)).sum())
        n_retenido = int((validas & retenidas & (filtradas == codigo)).sum())
        filas.append({'codigo': codigo, 'clase': nombre, 'crudo': n_crudo,
                      'limpio': n_limpio, 'retenido': n_retenido,
                      'presente_para_muestreo': n_retenido > 0})
    return filas


def _cuotas_proporcionales(tamanos, n):
    tamanos = np.asarray(tamanos, dtype=np.int64)
    if n <= 0 or not tamanos.size or tamanos.sum() == 0:
        return np.zeros(tamanos.size, dtype=np.int64)
    n = min(int(n), int(tamanos.sum()))
    exactas = n * tamanos / tamanos.sum()
    cuotas = np.floor(exactas).astype(np.int64)
    resto = n - int(cuotas.sum())
    if resto:
        orden = np.argsort(-(exactas - cuotas), kind='stable')
        cuotas[orden[:resto]] += 1
    return cuotas


def muestrear_piloto(etiquetas, confianza, retenido, grupos, bloque_id, clases=CLASES_DW,
                     n_por_clase=20, controles_por_clase=1, semilla=1904):
    """Selecciona por clase, tercil de confianza y grupo espacial; dispersa por bloque."""
    etiquetas = np.asarray(etiquetas)
    confianza = np.asarray(confianza, dtype=float)
    retenido, grupos, bloque_id = np.asarray(retenido, bool), np.asarray(grupos), np.asarray(bloque_id)
    if not (etiquetas.shape == confianza.shape == retenido.shape == grupos.shape == bloque_id.shape):
        raise ValueError('Los insumos del muestreo deben compartir forma')
    rng = np.random.default_rng(semilla)
    seleccionadas = set()
    filas = []
    for codigo, clase in enumerate(clases):
        elegibles = retenido & (etiquetas == codigo) & np.isfinite(confianza) & (grupos != '')
        indices = np.flatnonzero(elegibles)
        if not indices.size:
            continue
        estratos = []
        for grupo in ('entrenamiento', 'validacion', 'prueba'):
            del_grupo = indices[grupos.ravel()[indices] == grupo]
            if not del_grupo.size:
                continue
            terciles = np.quantile(confianza.ravel()[del_grupo], (1 / 3, 2 / 3))
            niveles = np.searchsorted(terciles, confianza.ravel()[del_grupo], side='right')
            for tercil in range(3):
                miembros = del_grupo[niveles == tercil]
                if miembros.size:
                    estratos.append((grupo, tercil, miembros))
        cuotas = _cuotas_proporcionales([len(item[2]) for item in estratos], n_por_clase)
        n_clase = int(cuotas.sum())
        for (grupo, tercil, miembros), cuota in zip(estratos, cuotas):
            if not cuota:
                continue
            elegidos = stratified_by_block(miembros, bloque_id, int(cuota), rng)
            for flat in elegidos:
                fila, columna = np.unravel_index(int(flat), etiquetas.shape)
                point_id = f"dw19d-{uuid.UUID(bytes=rng.bytes(16)).hex[:12]}"
                filas.append({'point_id': point_id, 'fila': int(fila), 'columna': int(columna),
                              'clase_dw': codigo, 'clase_candidata': clase,
                              'tipo_caso': 'primario', 'grupo': str(grupo),
                              'bloque_id': int(bloque_id.ravel()[flat]),
                              'tercil_confianza': int(tercil), 'N_h': int(len(miembros)),
                              'n_h': int(cuota), 'n_clase': n_clase,
                              'confianza_dw': float(confianza.ravel()[flat])})
                seleccionadas.add(int(flat))

    for codigo, clase in enumerate(clases):
        candidatos = np.flatnonzero(retenido & (etiquetas == codigo) & np.isfinite(confianza) & (grupos != ''))
        disponibles = np.array([i for i in candidatos if int(i) not in seleccionadas], dtype=np.int64)
        n_control = min(int(controles_por_clase), len(disponibles))
        if not n_control:
            continue
        for flat in rng.choice(disponibles, size=n_control, replace=False):
            alternativas = [i for i in range(len(clases)) if i != codigo]
            clase_falsa = int(rng.choice(alternativas))
            fila, columna = np.unravel_index(int(flat), etiquetas.shape)
            point_id = f"dw19d-{uuid.UUID(bytes=rng.bytes(16)).hex[:12]}"
            filas.append({'point_id': point_id, 'fila': int(fila), 'columna': int(columna),
                          'clase_dw': codigo, 'clase_candidata': clases[clase_falsa],
                          'tipo_caso': 'control_negativo', 'grupo': str(grupos.ravel()[flat]),
                          'bloque_id': int(bloque_id.ravel()[flat]), 'tercil_confianza': -1,
                          'N_h': int(len(candidatos)), 'n_h': n_control,
                          'n_clase': n_control, 'confianza_dw': float(confianza.ravel()[flat])})
    rng.shuffle(filas)
    return filas


def _sha256(ruta):
    digest = hashlib.sha256()
    with Path(ruta).open('rb') as archivo:
        for bloque in iter(lambda: archivo.read(1024 * 1024), b''):
            digest.update(bloque)
    return digest.hexdigest()


def _leer_particiones(ruta, forma, transformada, bloque_m):
    bx, by = block_indices(forma, transformada, bloque_m)
    with Path(ruta).open(encoding='utf-8', newline='') as archivo:
        filas = list(csv.DictReader(archivo))
    nombres = {'entrenamiento': 'entrenamiento', 'validacion': 'validacion', 'prueba': 'prueba'}
    grupos_por_bloque = {(int(f['bloque_x']), int(f['bloque_y'])): nombres[f['grupo']]
                         for f in filas if f['grupo'] in nombres}
    grupo = np.full(forma, '', dtype='<U16')
    for clave, nombre in grupos_por_bloque.items():
        mascara = (bx == clave[0]) & (by == clave[1])
        grupo[mascara] = nombre
    bloque = bx * 1_000_003 + by
    if not np.any(grupo != ''):
        raise ValueError('La partición registrada no coincide con la rejilla')
    return grupo, bloque


def _validar_rejilla(config):
    rutas = config['rejilla']
    obligatorias = ('raster_landsat', 'cube_dw', 'mapa_filtrado_dw', 'particiones',
                    'modelo_v3', 'manifiesto_v3', 'landsat_calida', 'landsat_garua')
    ausentes = [str(RAIZ / rutas[k]) for k in obligatorias if not (RAIZ / rutas[k]).is_file()]
    if ausentes:
        raise FileNotFoundError('Faltan insumos 19D: ' + ', '.join(ausentes))
    with np.load(RAIZ / rutas['cube_dw'], allow_pickle=False) as cubo, \
            np.load(RAIZ / rutas['mapa_filtrado_dw'], allow_pickle=False) as limpio:
        forma = cubo['tierra'].shape
        transformada = Affine(*cubo['transform'])
        crs = str(cubo['crs'])
        if cubo['conteos'].shape != (9, *forma) or limpio['etiquetas9'].shape != forma:
            raise ValueError('Los arreglos DW no tienen forma 9×rejilla')
        if (limpio['retenido'].shape != forma or limpio['confianza'].shape != forma
                or not np.array_equal(cubo['transform'], limpio['transform'])
                or str(limpio['crs']) != crs):
            raise ValueError('Los insumos crudos y filtrados no comparten rejilla')
        if abs(transformada.a) != 30 or abs(transformada.e) != 30 or transformada.b or transformada.d:
            raise ValueError('La rejilla DW no es la Landsat original de 30 × 30 m')
        with rasterio.open(RAIZ / rutas['raster_landsat']) as landsat:
            if (landsat.shape != forma or landsat.transform != transformada
                    or str(landsat.crs) != crs or landsat.res != (30.0, 30.0)):
                raise ValueError('DW no coincide exactamente con el raster Landsat original')
        for nombre in ('landsat_calida', 'landsat_garua'):
            with rasterio.open(RAIZ / rutas[nombre]) as imagen:
                if (imagen.shape != forma or imagen.transform != transformada
                        or str(imagen.crs) != crs):
                    raise ValueError(f'{nombre} no comparte la rejilla Landsat original')
        grupo, bloque = _leer_particiones(RAIZ / rutas['particiones'], forma, transformada,
                                          int(config['bloque_m']))
        if set(np.unique(grupo)) - {'', 'entrenamiento', 'validacion', 'prueba'}:
            raise ValueError('La partición contiene grupos espaciales inesperados')
        validas = cubo['tierra'].astype(bool) & (cubo['conteos'].sum(axis=0) > 0)
        crudas = np.argmax(cubo['conteos'], axis=0)
        filtradas = limpio['etiquetas9']
        retenidas = limpio['retenido'].astype(bool) & validas
        inventario = inventario_clases(crudas, filtradas, validas, retenidas)
        modelo = RAIZ / rutas['modelo_v3']
        manifiesto = json.loads((RAIZ / rutas['manifiesto_v3']).read_text(encoding='utf-8'))
        if manifiesto.get(rutas['modelo_v3']) != _sha256(modelo):
            raise ValueError('El hash del modelo v3 no coincide con su manifiesto congelado')
        return {'forma': forma, 'transform': transformada, 'crs': crs,
                'crudas': crudas, 'filtradas': filtradas,
                'confianza': limpio['confianza'].astype(float), 'retenidas': retenidas,
                'validas': validas, 'grupos': grupo, 'bloques': bloque,
                'inventario': inventario,
                'hashes': {key: _sha256(RAIZ / rutas[key]) for key in obligatorias}}


def _escribir_csv(ruta, filas, columnas):
    with Path(ruta).open('w', encoding='utf-8', newline='') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas, extrasaction='ignore')
        escritor.writeheader()
        escritor.writerows(filas)


def preparar_piloto(config_path=None, salida=None):
    """Verifica insumos y crea, una sola vez, el paquete ciego del piloto."""
    config = cargar_configuracion(config_path)
    destino = Path(salida) if salida else RAIZ / config['salidas']['datos']
    if destino.exists():
        raise FileExistsError(f'El paquete ya existe; se conserva sin cambios: {destino}')
    metricas = RAIZ / config['salidas']['metricas']
    if metricas.exists():
        raise FileExistsError(f'Ya existe el informe del piloto: {metricas}')
    datos = _validar_rejilla(config)
    filas = muestrear_piloto(datos['filtradas'], datos['confianza'], datos['retenidas'],
                             datos['grupos'], datos['bloques'], n_por_clase=int(config['muestras_por_clase']),
                             controles_por_clase=int(config['controles_negativos_por_clase']),
                             semilla=int(config['semilla']))
    if not filas:
        raise ValueError('No hay casos elegibles tras aplicar filtros y partición')
    transformada, crs = datos['transform'], datos['crs']
    xs = transformada.c + (np.array([f['columna'] for f in filas]) + .5) * transformada.a
    ys = transformada.f + (np.array([f['fila'] for f in filas]) + .5) * transformada.e
    lons, lats = reproyectar_coordenadas(crs, 'EPSG:4326', xs.tolist(), ys.tolist())
    maestro, ciegas = [], []
    for registro, lon, lat in zip(filas, lons, lats):
        maestro.append({**registro, 'isla': config['isla'], 'anio': int(config['anio']),
                        'lon': float(lon), 'lat': float(lat),
                        'clase_dw_cruda': CLASES_DW[int(datos['crudas'][registro['fila'], registro['columna']])],
                        'clase_dw_filtrada': CLASES_DW[int(datos['filtradas'][registro['fila'], registro['columna']])],
                        'incluido_filtro': bool(datos['retenidas'][registro['fila'], registro['columna']]),
                        'probabilidad_inclusion': None,
                        'nota_diseno': 'piloto estratificado y balanceado por bloque; no es estimador insular'})
        ciegas.append({'point_id': registro['point_id'], 'isla': config['isla'],
                       'anio': int(config['anio']), 'lon': float(lon), 'lat': float(lat),
                       'clase_candidata': registro['clase_candidata']})
    rng = np.random.default_rng(int(config['semilla']) + 1)
    indice_por_id = {f['point_id']: f for f in ciegas}
    segunda = []
    for codigo, clase in enumerate(CLASES_DW):
        disponibles = [f for f in maestro if f['tipo_caso'] == 'primario' and f['clase_candidata'] == clase]
        n = int(math.ceil(len(disponibles) * float(config['submuestra_revision_independiente'])))
        if n:
            segunda.extend(indice_por_id[f['point_id']] for f in rng.choice(disponibles, n, replace=False))
    segunda.extend(f for f in ciegas if next(m for m in maestro if m['point_id'] == f['point_id'])['tipo_caso'] == 'control_negativo')
    rng.shuffle(ciegas)
    rng.shuffle(segunda)
    resumen = {'protocolo': '19D-v1', 'isla': config['isla'], 'anio': int(config['anio']),
               'seleccion_ejecutada': True, 'n_casos': len(maestro),
               'n_primarios': sum(f['tipo_caso'] == 'primario' for f in maestro),
               'n_controles': sum(f['tipo_caso'] == 'control_negativo' for f in maestro),
               'clases': datos['inventario'], 'hashes_insumos': datos['hashes'],
               'fecha_utc': datetime.now(timezone.utc).isoformat(),
               'estimador_insular': False}
    padre = destino.parent
    padre.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='.19d-', dir=padre))
    try:
        _escribir_csv(tmp / 'tabla_maestra.csv', maestro,
                      tuple(maestro[0].keys()))
        _escribir_csv(tmp / 'lectura_A_ciega.csv', ciegas, CIEGO_COLUMNAS)
        _escribir_csv(tmp / 'lectura_B_ciega.csv', segunda, CIEGO_COLUMNAS)
        (tmp / 'preflight.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        destino.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, destino)
        metricas.parent.mkdir(parents=True, exist_ok=True)
        temporal = metricas.with_name(metricas.name + '.tmp')
        temporal.write_text(json.dumps(resumen, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        os.replace(temporal, metricas)
    except Exception:
        if tmp.exists():
            import shutil
            shutil.rmtree(tmp)
        raise
    return {'directorio': destino, 'resumen': resumen}


def intervalo_wilson(aciertos, total, z=1.959963984540054):
    if total < 0 or aciertos < 0 or aciertos > total:
        raise ValueError('Conteos Wilson inválidos')
    if total == 0:
        return None, None
    p = aciertos / total
    den = 1 + z * z / total
    centro = (p + z * z / (2 * total)) / den
    radio = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / den
    return max(0.0, centro - radio), min(1.0, centro + radio)


class Sesion19D:
    """Respuesta persistente separada para una copia ciega asignada a un lector."""
    def __init__(self, archivo_ciego, lector_id='A', monotonic=time.monotonic):
        if lector_id not in ('A', 'B'):
            raise ValueError('lector_id debe ser A o B')
        self.ciego = Path(archivo_ciego)
        self.salida = self.ciego.with_name(self.ciego.stem.replace('_ciega', '') + '_respuestas.csv')
        self.lector_id, self._monotonic = lector_id, monotonic
        with self.ciego.open(encoding='utf-8', newline='') as archivo:
            lector = csv.DictReader(archivo)
            if tuple(lector.fieldnames or ()) != CIEGO_COLUMNAS:
                raise ValueError('El archivo ciego no cumple el esquema 19D')
            originales = list(lector)
        if not originales or len({f['point_id'] for f in originales}) != len(originales):
            raise ValueError('El archivo ciego debe tener casos con IDs únicos')
        self.filas = [{**f, **{c: '' for c in RESPUESTA_COLUMNAS if c not in CIEGO_COLUMNAS},
                       'lector_id': lector_id} for f in originales]
        if self.salida.exists():
            with self.salida.open(encoding='utf-8', newline='') as archivo:
                lector = csv.DictReader(archivo)
                if tuple(lector.fieldnames or ()) != RESPUESTA_COLUMNAS:
                    raise ValueError('El CSV de respuestas tiene un esquema inesperado')
                guardadas = list(lector)
            if [f['point_id'] for f in guardadas] != [f['point_id'] for f in self.filas]:
                raise ValueError('Las respuestas existentes pertenecen a otro paquete ciego')
            self.filas = guardadas
        self.indice = next((i for i, f in enumerate(self.filas) if not f['respuesta']), 0)
        self._inicio = self._monotonic()

    def _persistir(self):
        temporal = None
        self.salida.parent.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                             dir=self.salida.parent, delete=False) as archivo:
                temporal = archivo.name
                escritor = csv.DictWriter(archivo, fieldnames=RESPUESTA_COLUMNAS)
                escritor.writeheader()
                escritor.writerows(self.filas)
                archivo.flush()
                os.fsync(archivo.fileno())
            os.replace(temporal, self.salida)
        finally:
            if temporal and os.path.exists(temporal):
                os.unlink(temporal)

    def guardar(self, respuesta, *, clase_corregida='', evidencia='', fuente='', fecha_adquisicion='',
                proveedor='', release='', resolucion='', escenas_sentinel2='', notas='', anotador=''):
        if respuesta not in RESPUESTAS:
            raise ValueError(f'respuesta debe ser una de {RESPUESTAS}')
        clases_corregibles = CLASES_DW[:-1]
        if respuesta == 'no' and clase_corregida not in clases_corregibles:
            raise ValueError('Al rechazar la candidata, seleccione una clase DW distinta de snow_and_ice')
        if respuesta != 'no' and clase_corregida:
            raise ValueError('La clase corregida solo se registra al responder no')
        if fecha_adquisicion:
            try:
                datetime.fromisoformat(fecha_adquisicion)
            except ValueError as error:
                raise ValueError('fecha_adquisicion debe ser ISO-8601') from error
        fila = self.filas[self.indice]
        anterior = fila.copy()
        fila.update(lector_id=self.lector_id, anotador=anotador.strip(), respuesta=respuesta,
                    clase_confirmada=fila['clase_candidata'] if respuesta == 'si' else '',
                    clase_corregida=clase_corregida if respuesta == 'no' else '',
                    fecha_respuesta_utc=datetime.now(timezone.utc).isoformat(),
                    fecha_adquisicion_vhr=fecha_adquisicion, proveedor_vhr=proveedor,
                    fuente_vhr=fuente, release_vhr=release, resolucion_vhr_m=resolucion,
                    fuentes_evidencia=evidencia, escenas_sentinel2=escenas_sentinel2,
                    notas=notas, segundos=f"{max(0.0, self._monotonic() - self._inicio):.3f}")
        try:
            self._persistir()
        except Exception:
            fila.update(anterior)
            raise
        self._inicio = self._monotonic()
        self.indice = next((i for i, f in enumerate(self.filas) if not f['respuesta']), self.indice)
        return self.salida

    def eliminar_respuesta(self):
        """Borra solo la lectura del caso actual y conserva su identidad ciega."""
        fila = self.filas[self.indice]
        anterior = fila.copy()
        for columna in RESPUESTA_COLUMNAS:
            if columna not in CIEGO_COLUMNAS and columna != 'lector_id':
                fila[columna] = ''
        fila['lector_id'] = self.lector_id
        try:
            self._persistir()
        except Exception:
            fila.update(anterior)
            raise
        self._inicio = self._monotonic()
        return self.salida


def resumir_respuestas(maestro, respuestas):
    """Resume confirmación del candidato por clase; no calcula exactitud ni recall."""
    por_id = {f['point_id']: f for f in maestro}
    por_clase = {}
    for clase in CLASES_DW:
        lecturas = [r for r in respuestas if r.get('respuesta') and
                    r.get('clase_candidata') == clase and
                    por_id.get(r['point_id'], {}).get('tipo_caso') == 'primario']
        n_si = sum(r['respuesta'] == 'si' for r in lecturas)
        n_no = sum(r['respuesta'] == 'no' for r in lecturas)
        n_ind = sum(r['respuesta'] == 'indeterminado' for r in lecturas)
        total = n_si + n_no + n_ind
        bajo, alto = intervalo_wilson(n_si, total)
        tasas = {}
        for nombre, cantidad in (('confirmacion', n_si), ('rechazo', n_no), ('abstencion', n_ind)):
            inferior, superior = intervalo_wilson(cantidad, total)
            tasas[nombre] = {'proporcion': cantidad / total if total else None,
                             'ic95_wilson': [inferior, superior]}
        tiempos = [float(r['segundos']) for r in lecturas if r.get('segundos')]
        por_clase[clase] = {'n_si': n_si, 'n_no': n_no, 'n_indeterminado': n_ind,
                            'n_total': total, 'tasa_confirmacion': n_si / total if total else None,
                            'ic95_wilson': [bajo, alto], 'tasas': tasas,
                            'tiempo_promedio_segundos': float(np.mean(tiempos)) if tiempos else None}
    controles = [r for r in respuestas if r.get('respuesta') and
                 por_id.get(r['point_id'], {}).get('tipo_caso') == 'control_negativo']
    contestadas = {r['point_id'] for r in respuestas if r.get('respuesta') in RESPUESTAS}
    estado = ('completo' if len(contestadas) == len(maestro) else
              'parcial' if contestadas else 'pendiente')
    return {'interpretacion': 'Tasa descriptiva de acuerdo con la clase candidata con IC Wilson; no es recall ni exactitud global ni estimador insular.',
            'clases': por_clase,
            'controles_negativos': {r: sum(f['respuesta'] == r for f in controles) for r in RESPUESTAS},
            'interpretacion_controles': 'La clase candidata de control se desplazó de la etiqueta DW de origen; no constituye una verdad temática independiente.',
            'controles_total': len(controles), 'n_casos': len(maestro),
            'n_respuestas': len(contestadas), 'estado': estado}


def cargar_respuestas(ruta):
    ruta = Path(ruta)
    if not ruta.is_file():
        return []
    with ruta.open(encoding='utf-8', newline='') as archivo:
        return list(csv.DictReader(archivo))


def iniciar_piloto(config_path=None):
    """Crea el paquete una vez o recupera el mismo paquete para reanudar."""
    config = cargar_configuracion(config_path)
    destino = RAIZ / config['salidas']['datos']
    if not destino.exists():
        preparar_piloto(config_path, destino)
    requeridos = ('tabla_maestra.csv', 'lectura_A_ciega.csv', 'lectura_B_ciega.csv', 'preflight.json')
    faltan = [nombre for nombre in requeridos if not (destino / nombre).is_file()]
    if faltan:
        raise FileNotFoundError('El paquete 19D está incompleto: ' + ', '.join(faltan))
    return destino


def _escribir_json_atomico(ruta, datos):
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    temporal = ruta.with_name(ruta.name + '.tmp')
    temporal.write_text(json.dumps(datos, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporal, ruta)


def _features_landsat(maestro, config):
    registros = [f for f in maestro if f.get('tipo_caso') == 'primario']
    features = {}
    fuentes = [RAIZ / config['rejilla']['landsat_calida'], RAIZ / config['rejilla']['landsat_garua']]
    with rasterio.open(fuentes[0]) as calida, rasterio.open(fuentes[1]) as garua:
        for registro in registros:
            fila, columna = int(registro['fila']), int(registro['columna'])
            valores = []
            for src in (calida, garua):
                pixeles = src.read(indexes=range(1, 7), window=rasterio.windows.Window(columna, fila, 1, 1),
                                   masked=True).astype('float32')
                valores.extend((pixeles.filled(np.nan)[:, 0, 0] * .0001).tolist())
            features[registro['point_id']] = valores
    return features


def _figuras_piloto(maestro, respuestas, config, directorio):
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    directorio = Path(directorio)
    directorio.mkdir(parents=True, exist_ok=True)
    respuesta = {f['point_id']: f.get('respuesta', '') for f in respuestas}
    primarios = [f for f in maestro if f.get('tipo_caso') == 'primario']
    colores = {'si': '#167c5a', 'no': '#bd4038', 'indeterminado': '#777f82'}
    fig, ax = plt.subplots(figsize=(8, 6), layout='constrained')
    for estado, color in colores.items():
        grupo = [f for f in primarios if respuesta.get(f['point_id']) == estado]
        if grupo:
            ax.scatter([float(f['lon']) for f in grupo], [float(f['lat']) for f in grupo],
                       label={'si': 'Confirmada', 'no': 'Rechazada', 'indeterminado': 'Indeterminada'}[estado],
                       color=color, s=24, alpha=.85, edgecolors='white', linewidths=.4)
    ax.set(xlabel='Longitud (°)', ylabel='Latitud (°)', title='Distribución espacial del piloto 19D')
    ax.legend(frameon=False)
    ax.set_aspect('equal', adjustable='datalim')
    fig.savefig(directorio / 'distribucion_espacial.png', dpi=180)
    plt.close(fig)

    ids = [f['point_id'] for f in primarios]
    matriz = np.zeros((9, 9), dtype=int)
    for fila in primarios:
        a = CLASES_DW.index(fila['clase_dw_cruda'])
        b = CLASES_DW.index(fila['clase_dw_filtrada'])
        matriz[a, b] += 1
    fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
    imagen = ax.imshow(matriz, cmap='Blues', vmin=0)
    ax.set(xticks=range(9), xticklabels=CLASES_DW, yticks=range(9), yticklabels=CLASES_DW,
           xlabel='DW filtrado', ylabel='DW crudo', title='Etiquetas crudas frente a filtradas en la muestra')
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    for y in range(9):
        for x in range(9):
            if matriz[y, x]:
                ax.text(x, y, str(matriz[y, x]), ha='center', va='center', fontsize=8)
    fig.colorbar(imagen, ax=ax, label='Celdas')
    fig.savefig(directorio / 'dw_crudo_vs_filtrado.png', dpi=180)
    plt.close(fig)

    features = _features_landsat(maestro, config)
    ids_validos = [pid for pid in ids if pid in features and np.isfinite(features[pid]).all()
                   and respuesta.get(pid) in RESPUESTAS]
    if len(ids_validos) >= 3:
        x = StandardScaler().fit_transform(np.asarray([features[pid] for pid in ids_validos]))
        xy = PCA(n_components=2, random_state=int(config['semilla'])).fit_transform(x)
        fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
        for estado, color in colores.items():
            ix = [i for i, pid in enumerate(ids_validos) if respuesta.get(pid) == estado]
            if ix:
                ax.scatter(xy[ix, 0], xy[ix, 1], label=estado, color=color, s=26, alpha=.85)
        ax.set(xlabel='Componente principal 1', ylabel='Componente principal 2',
               title='PCA de firmas Landsat 2024 por respuesta humana')
        ax.legend(frameon=False)
        fig.savefig(directorio / 'pca_respuestas.png', dpi=180)
        plt.close(fig)
    return {'n_muestras_pca': len(ids_validos), 'pca': 'generada' if len(ids_validos) >= 3 else 'soporte insuficiente'}


def _exportar_geojson(maestro, respuestas, config, ruta):
    por_id = {f['point_id']: f for f in respuestas}
    raster = RAIZ / config['rejilla']['raster_landsat']
    features = []
    with rasterio.open(raster) as src:
        tf, crs = src.transform, src.crs
        for fila in maestro:
            r, c = int(fila['fila']), int(fila['columna'])
            xs = [tf.c + c * tf.a, tf.c + (c + 1) * tf.a, tf.c + (c + 1) * tf.a,
                  tf.c + c * tf.a, tf.c + c * tf.a]
            ys = [tf.f + r * tf.e, tf.f + r * tf.e, tf.f + (r + 1) * tf.e,
                  tf.f + (r + 1) * tf.e, tf.f + r * tf.e]
            lon, lat = reproyectar_coordenadas(crs, 'EPSG:4326', xs, ys)
            anota = por_id.get(fila['point_id'], {})
            properties = {**fila, **{k: v for k, v in anota.items() if k not in CIEGO_COLUMNAS}}
            for k, v in list(properties.items()):
                if isinstance(v, np.generic):
                    properties[k] = v.item()
            features.append({'type': 'Feature', 'geometry': {'type': 'Polygon',
                             'coordinates': [[[float(x), float(y)] for x, y in zip(lon, lat)]]},
                             'properties': properties})
    Path(ruta).write_text(json.dumps({'type': 'FeatureCollection', 'features': features},
                                    ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def procesar_resultados(directorio=None, config_path=None):
    """Exporta métricas solo de respuestas disponibles; conserva el estado pendiente."""
    config = cargar_configuracion(config_path)
    base = Path(directorio) if directorio else RAIZ / config['salidas']['datos']
    with (base / 'tabla_maestra.csv').open(encoding='utf-8', newline='') as archivo:
        maestro = list(csv.DictReader(archivo))
    respuesta_a = cargar_respuestas(base / 'lectura_A_respuestas.csv')
    respuesta_b = cargar_respuestas(base / 'lectura_B_respuestas.csv')
    resumen = resumir_respuestas(maestro, respuesta_a)
    ruta_resultados = RAIZ / config['salidas']['metricas']
    if not any(r.get('respuesta') in RESPUESTAS for r in respuesta_a):
        _escribir_json_atomico(ruta_resultados, resumen)
        return resumen
    por_a = {r['point_id']: r for r in respuesta_a}
    por_b = {r['point_id']: r for r in respuesta_b if r.get('respuesta') in RESPUESTAS}
    por_tipo = {f['point_id']: f['tipo_caso'] for f in maestro}
    pares = sorted(pid for pid in set(por_a) & set(por_b)
                   if por_a[pid].get('respuesta') in RESPUESTAS)
    pares_primarios = [pid for pid in pares if por_tipo.get(pid) == 'primario']
    pares_control = [pid for pid in pares if por_tipo.get(pid) == 'control_negativo']
    acuerdo = {'n_lecturas_duplicadas_primarias': len(pares_primarios), 'kappa_cohen_primarias': None,
               'n_controles_duplicados': len(pares_control),
               'acuerdo_controles': (sum(por_a[p]['respuesta'] == por_b[p]['respuesta']
                                         for p in pares_control) / len(pares_control)
                                     if pares_control else None)}
    if pares_primarios:
        from sklearn.metrics import cohen_kappa_score
        kappa = cohen_kappa_score([por_a[p]['respuesta'] for p in pares_primarios],
                                  [por_b[p]['respuesta'] for p in pares_primarios],
                                  labels=RESPUESTAS)
        acuerdo['kappa_cohen_primarias'] = float(kappa) if math.isfinite(kappa) else None
    resumen['revision_independiente'] = acuerdo
    resumen['figuras'] = _figuras_piloto(maestro, respuesta_a, config,
                                         RAIZ / config['salidas']['figuras'])
    filas_exportacion = []
    for fila in maestro:
        filas_exportacion.append({**fila, **{k: por_a.get(fila['point_id'], {}).get(k, '')
                                             for k in RESPUESTA_COLUMNAS if k not in CIEGO_COLUMNAS}})
    ruta_csv = base / 'resultados_trazables.csv'
    _escribir_csv(ruta_csv, filas_exportacion, tuple(filas_exportacion[0].keys()))
    _exportar_geojson(maestro, respuesta_a, config, base / 'resultados_trazables.geojson')
    _escribir_json_atomico(ruta_resultados, resumen)
    return resumen


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Preparación e informe del piloto 19D')
    parser.add_argument('accion', choices=('preparar', 'resultados'))
    parser.add_argument('--salida')
    args = parser.parse_args()
    if args.accion == 'preparar':
        resultado = preparar_piloto(salida=args.salida)
        print(json.dumps(resultado['resumen'], indent=2, ensure_ascii=False))
    else:
        print(json.dumps(procesar_resultados(args.salida), indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()


def catalogo_wayback(url=None, cache=None):
    """Obtiene versiones Wayback; la fecha de publicación se separa de adquisición."""
    config = cargar_configuracion()
    ruta_cache = Path(cache) if cache else RAIZ / 'data/interim/validacion_19d/waybackconfig.json'
    if ruta_cache.is_file() and time.time() - ruta_cache.stat().st_mtime < 86400:
        items = json.loads(ruta_cache.read_text(encoding='utf-8'))
    else:
        respuesta = requests.get(url or config['wayback']['catalogo'], timeout=30)
        respuesta.raise_for_status()
        datos = respuesta.json()
        items = datos
        ruta_cache.parent.mkdir(parents=True, exist_ok=True)
        ruta_cache.write_text(json.dumps(datos), encoding='utf-8')
    # El endpoint oficial entrega un diccionario indexado por releaseNum; los
    # cachés previos pueden ser listas que conservan solo itemTitle/itemURL.
    pares = list(items.items()) if isinstance(items, dict) else [(None, item) for item in items]
    normalizados = []
    for clave, original in pares:
        item = dict(original)
        url_item = str(item.get('itemURL', ''))
        numero = item.get('releaseNum') or clave
        if not numero:
            coincidencia_numero = re.search(r'/tile/(\d+)(?:/|$)', url_item)
            numero = coincidencia_numero.group(1) if coincidencia_numero else None
        titulo = str(item.get('itemTitle', ''))
        fecha = item.get('releaseDateLabel')
        if not fecha:
            coincidencia_fecha = re.search(r'(20\d{2}-\d{2}-\d{2})', titulo)
            fecha = coincidencia_fecha.group(1) if coincidencia_fecha else None
        if not numero or not fecha or not item.get('itemURL') or not item.get('metadataLayerUrl'):
            continue
        item['releaseNum'] = int(numero)
        item['releaseDateLabel'] = str(fecha)[:10]
        item.setdefault('itemTitle', f'World Imagery (Wayback {item["releaseDateLabel"]})')
        normalizados.append(item)
    desde = int(config['wayback']['releases_desde'])
    normalizados = [item for item in normalizados
                    if int(item['releaseDateLabel'][:4]) >= desde]
    return sorted(normalizados, key=lambda item: item['releaseDateLabel'], reverse=True)


def metadatos_wayback(lon, lat, item, zoom=18, get=requests.get):
    """Consulta fecha real de adquisición, proveedor y resolución para el punto."""
    x, y = reproyectar_coordenadas('EPSG:4326', 'EPSG:3857', [float(lon)], [float(lat)])
    base = item['metadataLayerUrl'].rstrip('/')
    for capa in range(7, -1, -1):
        respuesta = get(f'{base}/{capa}/query', params={
            'f': 'json', 'where': '1=1', 'geometry': f'{x[0]},{y[0]}',
            'geometryType': 'esriGeometryPoint', 'inSR': '3857',
            'spatialRel': 'esriSpatialRelIntersects', 'outFields': 'SRC_DATE,SRC_RES,SRC_DESC,NICE_DESC',
            'returnGeometry': 'false'}, timeout=20)
        respuesta.raise_for_status()
        features = respuesta.json().get('features', [])
        if features:
            a = features[0]['attributes']
            fecha = str(a.get('SRC_DATE', ''))
            fecha = f'{fecha[:4]}-{fecha[4:6]}-{fecha[6:8]}' if len(fecha) == 8 else ''
            return {'fecha_adquisicion': fecha, 'proveedor': a.get('NICE_DESC', ''),
                    'fuente': a.get('SRC_DESC', ''), 'resolucion_m': a.get('SRC_RES'),
                    'release': item.get('itemTitle', ''), 'zoom': int(zoom)}
    return {'fecha_adquisicion': '', 'proveedor': '', 'fuente': '',
            'resolucion_m': None, 'release': item.get('itemTitle', ''), 'zoom': int(zoom)}

