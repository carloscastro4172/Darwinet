from pathlib import Path

import numpy as np
import pytest

from galapagos_fewshot import diagnostico_dv10 as dv


def test_guardian_resuelve_rutas(tmp_path):
    raiz = Path('data/interim/1b').resolve()
    for nombre in ('isabela_2020_calida.tif', 'san_cristobal_2023_calida.tif',
                   'san_cristobal_2024_calida.tif', 'san_cristobal_2025_calida.tif',
                   'san_cristobal_2026_calida.tif', 'san_cristobal_2021_calida.tif'):
        with pytest.raises(ValueError):
            dv.guardar_ruta(raiz / nombre, ajuste=True)
    dv.guardar_ruta(tmp_path / 'san_cristobal_2025_calida.tif', ajuste=True)
    dv.guardar_ruta(raiz / 'san_cristobal_2021_calida.tif', ajuste=False)


def test_colas_y_banderas():
    z = np.arange(1000.)
    assert dv.umbral_colas(z) == np.percentile(np.abs(z), 99.5)
    x = np.zeros((3, 12)); x[1, 2] = 1.21; x[2, 3] = -0.051
    f1, f2 = dv.banderas(x, np.array([5, 4, 6]), np.array([5, 5, 6]))
    assert f1.tolist() == [False, True, False]
    assert f2.tolist() == [False, True, True]


def test_validacion_sin_fuga():
    grupos = np.repeat(np.arange(20), 8)
    for train, test in dv.pliegues(grupos):
        assert not set(grupos[train]) & set(grupos[test])


@pytest.mark.parametrize('func,args,esperado', [
    ('decidir_a1', (.3, 2.1, 1.6, 3), 'respaldada'),
    ('decidir_a1', (.1, 1.1, .8, 1.4), 'rechazada'),
    ('decidir_a1', (.2, 1.6, 1, 2), 'inconclusa'),
    ('decidir_a2', (.6, .5, .7), 'respaldada'),
    ('decidir_a2', (.2, .1, .29), 'rechazada'),
    ('decidir_a2', (.4, .3, .5), 'inconclusa'),
    ('decidir_b', (.25, .4), 'respaldada'),
    ('decidir_b', (.1, .18), 'rechazada'),
    ('decidir_b', (.15, .3), 'inconclusa'),
    ('decidir_w1', (2,), 'respaldada'),
    ('decidir_w1', (1.2,), 'rechazada'),
    ('decidir_w1', (1.5,), 'inconclusa'),
])
def test_decisiones(func, args, esperado):
    assert getattr(dv, func)(*args) == esperado


def test_bootstrap_reproducible():
    x = np.arange(30.)
    grupos = np.repeat(np.arange(10), 3)
    assert np.array_equal(dv.bootstrap_bloques(x, grupos), dv.bootstrap_bloques(x, grupos))


def test_pca_reproduce_muestra_real():
    from galapagos_fewshot.stage1b_config import cargar
    from galapagos_fewshot.muestra_1b import crear_muestra
    from threadpoolctl import threadpool_limits
    cfg = cargar('configs/stage1b.yaml')
    with threadpool_limits(1):
        z, meta, scaler, pca = crear_muestra(cfg)
        x = dv.recuperar_muestra(cfg, meta)
        z2, _, _, _ = crear_muestra(cfg)
        dv.verificar_referencia(z, z2, pca.transform(scaler.transform(x)))


def test_referencia_rechaza_diferencias_fuera_de_escala():
    z = np.array([[1., 100.], [2., -100.]])
    dv.verificar_referencia(z, z.copy(), z + [1e-5, 0.0005])
    with pytest.raises(ValueError):
        dv.verificar_referencia(z, z + 1e-12, z)
    with pytest.raises(ValueError):
        dv.verificar_referencia(z, z.copy(), z + [3e-5, 0])


def test_guardar_referencia_pca(tmp_path):
    import hashlib
    import json
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    x = np.random.default_rng(0).normal(size=(20, 3))
    scaler = StandardScaler().fit(x)
    pca = PCA(n_components=2).fit(scaler.transform(x))
    z = pca.transform(scaler.transform(x))
    dv.guardar_referencia(tmp_path, scaler, pca, z, ['a', 'b', 'c'])
    datos = json.loads((tmp_path / 'varianza.json').read_text())
    assert datos['umbral_colas_pc1'] == np.percentile(abs(z[:, 0]), 99.5)
    for linea in (tmp_path / 'referencia.sha256').read_text().splitlines():
        sha, nombre = linea.split('  ')
        assert sha == hashlib.sha256((tmp_path / nombre).read_bytes()).hexdigest()


def test_analisis_colas_con_banderas_y_bloques():
    colas = np.tile([True, True, False, False], 10)
    flags = np.tile([True, False, False, False], 10)
    grupos = np.repeat(np.arange(10), 4)
    resultado = dv.analizar_colas(colas, flags, grupos)
    assert resultado['a1']['fraccion_cola'] == .5
    assert resultado['a2']['fraccion_sin_bandera'] == .5
    assert resultado['a2']['estado'] == 'respaldada'
    assert resultado['a1']['estado'] == 'inconclusa'


def test_clasificador_por_bloques_y_bootstrap():
    rng = np.random.default_rng(0)
    grupos = np.repeat(np.arange(30), 8)
    anios = np.tile(np.arange(8), 30)
    z = np.eye(8)[anios] * 5 + rng.normal(0, .01, (240, 8))
    resultado, predicciones = dv.clasificar_anios(z, anios, grupos)
    assert resultado['exactitud_equilibrada'] == 1.0
    assert resultado['ic'] == [1.0, 1.0]
    assert resultado['estado'] == 'respaldada'
    assert np.array_equal(predicciones, anios)


def test_sensor_sin_metadatos_es_inconcluso():
    resultado = dv.hipotesis_sensor()
    assert resultado['estado'] == 'inconclusa'
    assert 'sensor' in resultado['razon'].lower()


def test_observaciones_muestra_por_temporada(monkeypatch):
    import pandas as pd
    from affine import Affine
    cfg = {'anios': {'entrenamiento': [2014]}}
    meta = pd.DataFrame({'anio': [2014, 2014], 'x': [.5, 1.5], 'y': [-.5, -.5]})
    def cargar(cfg, isla, anio, temporada):
        obs = np.array([[3, 4]]) if temporada == 'calida' else np.array([[8, 9]])
        return np.zeros((6, 1, 2)), obs, None, Affine(1, 0, 0, 0, -1, 0), None
    monkeypatch.setattr(dv, 'cargar_compuesto', cargar)
    c, g = dv.recuperar_observaciones(cfg, meta)
    assert c.tolist() == [3, 4]
    assert g.tolist() == [8, 9]


def test_wasserstein_por_anio_con_referencia_interna():
    x = np.tile(np.arange(20, dtype=float), 2)[:, None]
    anios = np.repeat([2014, 2015], 20)
    resultado = dv.distancias_w1(x, anios)
    assert len(resultado) == 1
    assert resultado.iloc[0]['w1_entre'] == 0
    assert resultado.iloc[0]['w1_dentro'] > 0
    assert resultado.iloc[0]['ratio'] == 0


def test_mmd_simetrica_y_cero_con_muestras_identicas():
    from galapagos_fewshot.dv10_entregables import matriz_mmd
    x = np.array([[0.], [1.], [0.], [1.], [3.], [4.]])
    m = matriz_mmd(x, np.repeat([2014, 2015, 2016], 2), n_por_anio=2)
    assert np.allclose(m, m.T)
    assert np.allclose(np.diag(m), 0)
    assert abs(m.iloc[0, 1]) < 1e-12
    assert m.iloc[0, 2] > 0


def test_desplazamiento_emparejado_bootstrap_bloques():
    from galapagos_fewshot.dv10_entregables import desplazamientos
    x = np.array([[[1.], [2.], [3.], [4.]], [[3.], [4.], [5.], [6.]]])
    tabla = desplazamientos(x, [2014, 2015], np.array([0, 0, 1, 1]), ['banda'])
    assert len(tabla) == 1
    assert np.allclose(tabla[['media', 'ic_inferior', 'ic_superior']], 2)
