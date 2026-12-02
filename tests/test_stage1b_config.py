import copy

import numpy as np
import pytest
import yaml
from affine import Affine

from galapagos_fewshot import stage1b_config as config
from galapagos_fewshot import stage1b_registro as registro
from galapagos_fewshot.split import partition_map


def test_cargar_y_modificar_yaml(tmp_path):
    original = config.cargar()
    assert original['teacher']['nsga2']['poblacion'] == 24
    original['teacher']['nsga2']['generaciones'] = 16
    ruta = tmp_path / 'stage1b.yaml'
    ruta.write_text(yaml.safe_dump(original))
    cambiado = config.cargar(ruta)
    assert cambiado['teacher']['nsga2']['generaciones'] == 16
    assert cambiado['teacher']['nsga2'] != config.cargar()['teacher']['nsga2']


@pytest.mark.parametrize('cambio', ['2021', 'solapado', 'fracciones', 'corridas', 'rejilla', 'fecha'])
def test_validaciones(cambio):
    cfg = copy.deepcopy(config.cargar())
    if cambio == '2021':
        cfg['anios']['entrenamiento'].append(2021)
    elif cambio == 'solapado':
        cfg['anios']['validacion'].append(cfg['anios']['entrenamiento'][0])
    elif cambio == 'fracciones':
        cfg['particiones']['sc']['fracciones'] = [0.2, 0.2, 0.2]
    elif cambio == 'corridas':
        cfg['teacher']['corridas'] += 1
    elif cambio == 'rejilla':
        cfg['knn']['k'].pop()
    else:
        cfg['composicion']['temporadas']['calida']['inicio'] = '02-30'
    with pytest.raises(ValueError):
        config.validar(cfg)


def test_rejillas():
    cfg = config.cargar()
    assert [len(f(cfg)) for f in (config.rejilla_mlp, config.rejilla_knn, config.rejilla_xgboost)] == [36, 36, 36]


def test_particion_sc_sintetica():
    transform = Affine(30, 0, 0, 0, -30, 240)
    shape = (8, 8)
    partition, _ = partition_map(shape, transform, 120, seed=0)
    rows = registro.bloques_sc(partition, np.ones(shape, dtype=bool), transform, 120, 0, [0.6, 0.2, 0.2], ['entrenamiento', 'validacion', 'prueba'])
    assert len(rows) == 4
    assert all(row['pixeles_validos'] == 16 for row in rows)
    partition[0, 0] = (partition[0, 0] + 1) % 3
    with pytest.raises(ValueError, match='1 bloques'):
        registro.bloques_sc(partition, np.ones(shape, dtype=bool), transform, 120, 0, [0.6, 0.2, 0.2], ['entrenamiento', 'validacion', 'prueba'])


def test_bloques_isabela_umbral_y_conteo():
    from shapely.geometry import box

    filas, tocan = registro.bloques_isabela(box(0, 0, 15, 10), 10, 0, [0.6, 0.4], ['adaptacion', 'evaluacion'], 0.5)
    assert tocan == 2
    assert [(f['bloque_x'], f['bloque_y'], f['fraccion_en_aoi']) for f in filas] == [(0, 0, 1.0), (1, 0, 0.5)]
    filas, tocan = registro.bloques_isabela(box(0, 0, 14, 10), 10, 0, [0.6, 0.4], ['adaptacion', 'evaluacion'], 0.5)
    assert tocan == 2
    assert len(filas) == 1
