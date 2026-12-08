import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from galapagos_fewshot import manifiesto_dw as m


@pytest.fixture
def cfg():
    return {'dw_mensual': {'inicio': '2015-01', 'fin': '2026-11',
                            'islas': ['san_cristobal', 'isabela']}}


def test_crear_y_respaldo(cfg, tmp_path):
    ruta = tmp_path / 'manifest.json'
    filas = m.crear(cfg, ruta)
    assert len(filas) == 24
    assert filas[0]['descripcion'] == 'dw_mensual_san_cristobal_2015'
    assert all(f['estado'] == 'pendiente' and f['intentos'] == 0 for f in filas)
    original = ruta.read_bytes()
    with pytest.raises(FileExistsError):
        m.crear(cfg, ruta)
    filas[0]['estado'] = 'fallida'
    m.guardar(filas, ruta)
    assert ruta.with_suffix('.json.bak').read_bytes() == original
    assert m.cargar(ruta)[0]['estado'] == 'fallida'


def test_refrescar_usa_mas_reciente_y_conserva_verificadas(cfg, tmp_path):
    filas = m.crear(cfg, tmp_path / 'm.json')
    filas[1]['estado'] = 'verificada'
    tareas = [dict(description=filas[0]['descripcion'], state='FAILED', id='old', creation_timestamp_ms=1),
              dict(description=filas[0]['descripcion'], state='RUNNING', id='new', creation_timestamp_ms=2),
              dict(description=filas[1]['descripcion'], state='FAILED', id='x', creation_timestamp_ms=3)]
    m.refrescar(filas, tareas)
    assert (filas[0]['estado'], filas[0]['task_id'], filas[0]['error']) == ('en_curso', 'new', None)
    assert filas[1]['estado'] == 'verificada'


def test_lanzar_limita_y_evita_duplicados(cfg, tmp_path, monkeypatch):
    filas = m.crear(cfg, tmp_path / 'm.json')
    filas[1]['estado'] = 'fallida'
    filas[1]['intentos'] = 3
    activas = [dict(description=filas[0]['descripcion'], state='RUNNING', id='existente', creation_timestamp_ms=1)]
    monkeypatch.setattr(m.ee.batch.Task, 'list', lambda: [SimpleNamespace(status=lambda: t) for t in activas])
    lanzadas = []
    class Tarea:
        id = 'nueva'
        def start(self):
            lanzadas.append(True)
    monkeypatch.setattr(m, 'lanzar_tarea', lambda isla, anio, cfg: Tarea())
    m.lanzar_pendientes(filas, cfg, max_activas=2, max_intentos=3)
    assert len(lanzadas) == 1
    assert filas[0]['task_id'] == 'existente'
    assert filas[1]['intentos'] == 3
    assert filas[2]['estado'] == 'en_curso' and filas[2]['intentos'] == 1
    assert m.cargar(tmp_path / 'm.json')[2]['task_id'] == 'nueva'


def escribir_tif(ruta, bandas, dtype='uint8'):
    with rasterio.open(ruta, 'w', driver='GTiff', width=2, height=2, count=bandas,
                       dtype=dtype, transform=from_origin(0, 2, 1, 1)) as dst:
        dst.write(np.zeros((bandas, 2, 2), dtype=dtype))


def test_verificar_teselas_y_error(cfg, tmp_path):
    filas = m.crear(cfg, tmp_path / 'm.json')
    filas[0]['estado'] = filas[1]['estado'] = 'completada_ee'
    for sufijo in ('-0000000000-0000000000', '-0000000000-0000000002'):
        escribir_tif(tmp_path / (filas[0]['descripcion'] + sufijo + '.tif'), 108)
    escribir_tif(tmp_path / (filas[1]['descripcion'] + '.tif'), 107)
    errores = m.verificar_local(filas, tmp_path)
    assert filas[0]['estado'] == 'verificada' and len(filas[0]['archivos']) == 2
    for archivo in filas[0]['archivos']:
        contenido = (tmp_path / archivo['nombre']).read_bytes()
        assert archivo['bytes'] == len(contenido)
        assert archivo['sha256'] == hashlib.sha256(contenido).hexdigest()
    assert filas[1]['estado'] == 'completada_ee' and errores


def test_limite_con_lista_ee_desactualizada_y_seleccion(cfg, tmp_path, monkeypatch):
    filas = m.crear(cfg, tmp_path / 'm.json')
    monkeypatch.setattr(m.ee.batch.Task, 'list', lambda: [])
    class Tarea:
        def __init__(self, identificador):
            self.id = identificador
        def start(self):
            pass
    monkeypatch.setattr(m, 'lanzar_tarea', lambda isla, anio, cfg: Tarea(str(anio)))
    seleccion = {(f['isla'], f['anio']) for f in filas[:5]}
    m.lanzar_pendientes(filas, cfg, max_activas=2, seleccion=seleccion)
    assert [f['estado'] for f in filas[:3]] == ['en_curso', 'en_curso', 'pendiente']
    assert len(m.cargar(tmp_path / 'm.json')) == 24


def test_verificar_tipo_incorrecto_y_archivo_ausente(cfg, tmp_path):
    filas = m.crear(cfg, tmp_path / 'm.json')
    filas[0]['estado'] = filas[1]['estado'] = 'completada_ee'
    escribir_tif(tmp_path / (filas[0]['descripcion'] + '.tif'), 108, 'uint16')
    errores = m.verificar_local(filas, tmp_path)
    assert len(errores) == 2
    assert all(f['estado'] == 'completada_ee' for f in filas[:2])


@pytest.mark.parametrize('accion', ['estado', 'verificar'])
def test_cli_actualiza_estado_ee_y_guarda_antes_de_operar(accion, cfg, tmp_path, monkeypatch, capsys):
    import sys
    import yaml

    ruta = tmp_path / 'manifiesto.json'
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    filas = m.crear(cfg, ruta)
    filas[0]['estado'] = 'en_curso'
    m.guardar(filas, ruta)
    carpeta = tmp_path / 'data/raw/dw_mensual'
    carpeta.mkdir(parents=True)
    escribir_tif(carpeta / (filas[0]['descripcion'] + '.tif'), 108)
    estado = {'description': filas[0]['descripcion'], 'state': 'COMPLETED',
              'id': 'tarea-1', 'creation_timestamp_ms': 1}
    proyectos = []
    ee_falso = SimpleNamespace(Initialize=lambda project: proyectos.append(project),
        batch=SimpleNamespace(Task=SimpleNamespace(list=lambda: [SimpleNamespace(status=lambda: estado)])))
    monkeypatch.setattr(m, 'ee', ee_falso)
    monkeypatch.setenv('EE_PROJECT', 'proyecto-prueba')
    monkeypatch.setattr(m, 'RUTA', ruta)
    monkeypatch.setattr(m, 'CONFIG', config)
    monkeypatch.setattr(m, 'RAIZ', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['manifiesto_dw', accion])
    verificar = m.verificar_local
    def comprobar_guardado(filas, carpeta):
        assert m.cargar(ruta)[0]['estado'] == 'completada_ee'
        return verificar(filas, carpeta)
    monkeypatch.setattr(m, 'verificar_local', comprobar_guardado)

    m.main()

    assert proyectos == ['proyecto-prueba']
    resultado = m.cargar(ruta)[0]
    assert resultado['task_id'] == 'tarea-1'
    assert resultado['estado'] == ('verificada' if accion == 'verificar' else 'completada_ee')
    if accion == 'estado':
        assert 'completada_ee' in capsys.readouterr().out
