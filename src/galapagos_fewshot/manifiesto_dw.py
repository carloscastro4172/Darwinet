"""Manifiesto reanudable de exportaciones mensuales de Dynamic World."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import ee
import rasterio
import yaml

from galapagos_fewshot.dw_mensual import RAIZ, lanzar_tarea


RUTA = RAIZ / 'results/metrics/dw_mensual_manifiesto.json'
CONFIG = RAIZ / 'configs/stage1b.yaml'
ESTADOS = {'READY': 'en_curso', 'RUNNING': 'en_curso',
           'COMPLETED': 'completada_ee', 'FAILED': 'fallida', 'CANCELLED': 'fallida'}


class Manifiesto(list):
    def __init__(self, filas, ruta):
        super().__init__(filas)
        self.ruta = Path(ruta)


def _temporal(ruta, contenido):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fd, nombre = tempfile.mkstemp(dir=ruta.parent, prefix=f'.{ruta.name}.')
    try:
        with os.fdopen(fd, 'wb') as archivo:
            archivo.write(contenido)
            archivo.flush()
            os.fsync(archivo.fileno())
        return Path(nombre)
    except BaseException:
        os.unlink(nombre)
        raise


def crear(cfg, ruta):
    ajuste = cfg['dw_mensual']
    filas = Manifiesto([{'isla': isla, 'anio': anio,
                         'descripcion': f'dw_mensual_{isla}_{anio}',
                         'estado': 'pendiente', 'task_id': None, 'intentos': 0,
                         'error': None, 'archivos': []}
                        for isla in ajuste['islas']
                        for anio in range(int(ajuste['inicio'][:4]), int(ajuste['fin'][:4]) + 1)], ruta)
    ruta = Path(ruta)
    temporal = _temporal(ruta, _serializar(filas))
    try:
        os.link(temporal, ruta)
    finally:
        temporal.unlink()
    return filas


def _serializar(manifiesto):
    return (json.dumps(manifiesto, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def cargar(ruta):
    with Path(ruta).open(encoding='utf-8') as archivo:
        return Manifiesto(json.load(archivo), ruta)


def guardar(manifiesto, ruta):
    ruta = Path(ruta)
    temporal = _temporal(ruta, _serializar(manifiesto))
    try:
        if ruta.exists():
            respaldo = _temporal(ruta, ruta.read_bytes())
            try:
                os.replace(respaldo, str(ruta) + '.bak')
            finally:
                respaldo.unlink(missing_ok=True)
        os.replace(temporal, ruta)
    finally:
        temporal.unlink(missing_ok=True)
    if isinstance(manifiesto, Manifiesto):
        manifiesto.ruta = ruta


def refrescar(manifiesto, tareas_ee):
    recientes = {}
    for tarea in tareas_ee:
        estado = tarea if isinstance(tarea, dict) else tarea.status()
        descripcion = estado.get('description')
        if descripcion not in recientes or estado.get('creation_timestamp_ms', 0) >= recientes[descripcion].get('creation_timestamp_ms', 0):
            recientes[descripcion] = estado
    for fila in manifiesto:
        tarea = recientes.get(fila['descripcion'])
        if fila['estado'] == 'verificada' or not tarea or tarea.get('state') not in ESTADOS:
            continue
        fila['estado'] = ESTADOS[tarea['state']]
        fila['task_id'] = tarea.get('id')
        fila['error'] = tarea.get('error_message')
    return manifiesto


def lanzar_pendientes(manifiesto, cfg, max_activas=3, max_intentos=3, *, seleccion=None):
    if max_activas < 1 or max_intentos < 1:
        raise ValueError('Los límites deben ser positivos.')
    tareas = [tarea.status() for tarea in ee.batch.Task.list()]
    refrescar(manifiesto, tareas)
    guardar(manifiesto, manifiesto.ruta)
    activas = sum(t.get('state') in ('READY', 'RUNNING') for t in tareas)
    lanzadas = {f['task_id'] for f in manifiesto if f['estado'] == 'en_curso' and f['task_id']}
    ajuste = cfg['dw_mensual']
    inicio, fin = int(ajuste['inicio'][:4]), int(ajuste['fin'][:4])
    for fila in manifiesto:
        if activas >= max_activas:
            break
        if (seleccion is not None and (fila['isla'], fila['anio']) not in seleccion
                or fila['isla'] not in ajuste['islas'] or not inicio <= fila['anio'] <= fin
                or fila['estado'] not in ('pendiente', 'fallida') or fila['intentos'] >= max_intentos):
            continue
        tareas = [tarea.status() for tarea in ee.batch.Task.list()]
        ids_activos = {t.get('id') for t in tareas if t.get('state') in ('READY', 'RUNNING')}
        activas = sum(t.get('state') in ('READY', 'RUNNING') for t in tareas) + len(lanzadas - ids_activos)
        if activas >= max_activas:
            break
        if any(t.get('description') == fila['descripcion'] and t.get('state') in ('READY', 'RUNNING') for t in tareas):
            refrescar(manifiesto, tareas)
            guardar(manifiesto, manifiesto.ruta)
            continue
        fila['intentos'] += 1
        try:
            tarea = lanzar_tarea(fila['isla'], fila['anio'], cfg)
            tarea.start()
            fila.update(estado='en_curso', task_id=tarea.id, error=None)
            lanzadas.add(tarea.id)
            activas += 1
        except Exception as error:
            fila.update(estado='fallida', error=str(error))
            guardar(manifiesto, manifiesto.ruta)
            raise
        guardar(manifiesto, manifiesto.ruta)
    return manifiesto


def verificar_local(manifiesto, carpeta):
    errores = []
    carpeta = Path(carpeta)
    if not carpeta.is_dir():
        return [f'No existe la carpeta: {carpeta}']
    for fila in manifiesto:
        if fila['estado'] != 'completada_ee':
            continue
        patron = re.compile(re.escape(fila['descripcion']) + r'(?:-\d+-\d+)?\.tif$', re.IGNORECASE)
        rutas = sorted(p for p in carpeta.iterdir() if p.is_file() and patron.fullmatch(p.name))
        if not rutas:
            errores.append(f"{fila['descripcion']}: no se encontraron archivos")
            continue
        archivos = []
        try:
            for ruta in rutas:
                with rasterio.open(ruta) as raster:
                    if raster.count != 108 or any(dtype != 'uint8' for dtype in raster.dtypes):
                        raise ValueError('Se requieren 108 bandas uint8')
                resumen = hashlib.sha256()
                with ruta.open('rb') as archivo:
                    for bloque in iter(lambda: archivo.read(1024 * 1024), b''):
                        resumen.update(bloque)
                archivos.append({'nombre': ruta.name, 'bytes': ruta.stat().st_size, 'sha256': resumen.hexdigest()})
        except (OSError, ValueError, rasterio.errors.RasterioError) as error:
            errores.append(f"{fila['descripcion']}: {error}")
            continue
        fila['archivos'] = archivos
        fila['estado'] = 'verificada'
    return errores


def _anios(valor):
    try:
        if '-' in valor:
            inicio, fin = map(int, valor.split('-', 1))
            if inicio > fin:
                raise argparse.ArgumentTypeError('Rango de años invertido')
            return list(range(inicio, fin + 1))
        return [int(anio) for anio in valor.split(',')]
    except ValueError as error:
        raise argparse.ArgumentTypeError('Años inválidos') from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('accion', choices=['crear', 'estado', 'lanzar', 'verificar'])
    parser.add_argument('--isla')
    parser.add_argument('--anios', type=_anios)
    parser.add_argument('--max-activas', type=int, default=3)
    args = parser.parse_args()
    with CONFIG.open(encoding='utf-8') as archivo:
        cfg = yaml.safe_load(archivo)
    if args.accion == 'crear':
        crear(cfg, RUTA)
        return
    manifiesto = cargar(RUTA)
    if args.accion in ('estado', 'verificar'):
        ee.Initialize(project=os.environ['EE_PROJECT'])
        refrescar(manifiesto, [tarea.status() for tarea in ee.batch.Task.list()])
        guardar(manifiesto, RUTA)
    filas = [f for f in manifiesto if (not args.isla or f['isla'] == args.isla)
             and (not args.anios or f['anio'] in args.anios)]
    if args.accion == 'estado':
        print('isla\taño\testado\tintentos')
        for fila in filas:
            print(f"{fila['isla']}\t{fila['anio']}\t{fila['estado']}\t{fila['intentos']}")
        print(dict(Counter(f['estado'] for f in filas)))
    elif args.accion == 'verificar':
        for error in verificar_local(filas, RAIZ / 'data/raw/dw_mensual'):
            print(error)
        guardar(manifiesto, RUTA)
    else:
        ee.Initialize(project=os.environ['EE_PROJECT'])
        seleccion = {(fila['isla'], fila['anio']) for fila in filas}
        lanzar_pendientes(manifiesto, cfg, max_activas=args.max_activas, seleccion=seleccion)


if __name__ == '__main__':
    main()
