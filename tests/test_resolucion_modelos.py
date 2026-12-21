import json

import numpy as np
import pandas as pd
import pytest
import rasterio
import torch
from rasterio.transform import from_origin
from rasterio.windows import Window

from galapagos_fewshot import dw_descarga_local as dw
from galapagos_fewshot import resolucion_compuestos as rc
from galapagos_fewshot import resolucion_modelos as rm
from galapagos_fewshot import resolucion_piloto as rp
from galapagos_fewshot.mlp import CompactMLP, Standardizer
from galapagos_fewshot.rivales_clasicos import KNNGPU
from galapagos_fewshot.resolucion_disponibilidad import ventanas_del_anio


def ventana(anio, tipo, indice):
    return next(v for v in ventanas_del_anio(anio) if v.tipo == tipo and v.indice == indice)


def datos_separables(n=300, semilla=0):
    rng = np.random.default_rng(semilla)
    y = np.tile([1, 2, 3], n // 3)
    x = rng.normal(0, 0.05, (n, 8)).astype('float32')
    x[:, 0] += y
    return x, y


@pytest.mark.parametrize('modelo', ['rf', 'knn', 'lgbm', 'xgboost'])
def test_probabilidades_forma_suma_y_orden_de_clases(modelo):
    x, y = datos_separables()
    ajustado = rm.construir(modelo, 0).fit(x, y)
    p = rm.probabilidades(ajustado, x)
    assert p.shape == (300, 3) and np.allclose(p.sum(axis=1), 1, atol=1e-4)
    assert (p.argmax(axis=1) + 1 == y).all()


def test_probabilidades_del_mlp_y_predict_del_knn_no_cambia():
    x, y = datos_separables()
    p = rm.probabilidades(CompactMLP(in_dim=8), x)
    assert p.shape == (300, 3) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    knn = KNNGPU(5).fit(x, y)
    assert (knn.predict_proba(x).argmax(axis=1) + 1 == knn.predict(x)).all()


def predictor_del_mlp(semilla=0):
    torch.manual_seed(semilla)
    modelo, estandarizador = CompactMLP(in_dim=8), Standardizer(np.zeros(6), np.ones(6))
    return modelo, estandarizador, lambda franja: rm.probabilidades(modelo, rp.estandarizar(estandarizador, franja['x'], 6))


def referencia_uniforme(tmp_path, clase=1):
    carpeta = tmp_path / 'data/reference'
    carpeta.mkdir(parents=True, exist_ok=True)
    with rasterio.open(carpeta / 'referencias_isabela_30m.tif', 'w', driver='GTiff', height=4, width=6, count=1, dtype='uint8',
                       crs='EPSG:32715', transform=from_origin(0, 120, 30, 30)) as r:
        r.write(np.full((1, 4, 6), clase, dtype=np.uint8))


def test_la_capa1_del_motor_coincide_con_evaluar_capa1(isla_sintetica, tmp_path, monkeypatch):
    monkeypatch.setattr(rp, 'ventanas_de_configuracion', lambda nombre, anio: [isla_sintetica])
    referencia_uniforme(tmp_path)
    modelo, estandarizador, predecir = predictor_del_mlp()
    esperado = rp.evaluar_capa1(modelo, estandarizador, 'mensual8', 'isabela', 2024, remuestreos=5, semilla=0)
    resultados, _, _ = rm.evaluar('mensual8', 'isabela', 2024, {('mlp', 0): predecir}, remuestreos=5, semilla=0)
    assert resultados[('mlp', 0)]['capa1']['propios'] == esperado


@pytest.fixture
def dos_ventanas(isla_sintetica, tmp_path, monkeypatch):
    """Marzo (azul 0.1, sin observación en el píxel (1, 1)) y mayo (azul 0.3, todo con dato)."""
    t30 = from_origin(0, 120, 30, 30)
    mayo = ventana(2024, 'mes', 5)
    compuesto = np.full((7, 4, 6), 3000, dtype=np.int16)
    compuesto[6] = 2
    with rasterio.open(tmp_path / 'compuesto_mayo.tif', 'w', driver='GTiff', height=4, width=6, count=7, dtype='int16',
                       crs='EPSG:32715', transform=t30) as r:
        r.write(compuesto)
    monkeypatch.setattr(rc, 'plan_teselas', lambda isla, anio: [
        rc.Tarea(anio, isla_sintetica, dw.Tesela('compuesto.tif', Window(0, 0, 6, 4), t30, 'EPSG:32715')),
        rc.Tarea(anio, mayo, dw.Tesela('compuesto_mayo.tif', Window(0, 0, 6, 4), t30, 'EPSG:32715'))])
    monkeypatch.setattr(rp, 'ventanas_de_configuracion', lambda nombre, anio: [isla_sintetica, mayo])
    referencia_uniforme(tmp_path)
    return isla_sintetica, mayo


def test_el_agregado_anual_promedia_solo_las_ventanas_validas(dos_ventanas):
    def predecir(franja):  # marzo (azul 0.1) vota la clase 1; mayo (azul 0.3) se inclina por la 2
        return np.where(franja['x'][:, :1] < 0.2, [[0.7, 0.3, 0.0]], [[0.3, 0.45, 0.25]]).astype('float32')
    resultados, mapas, _ = rm.evaluar('mensual8', 'isabela', 2024, {('x', 0): predecir}, remuestreos=5)
    mapa = mapas[(('x', 0), 'promedio')]
    assert mapa[0, 0] == 0  # mar: sin predicción
    assert mapa[2, 2] == 1  # promedio (0.5, 0.375, 0.125): gana la clase 1, no la última ventana
    assert mapa[1, 1] == 2  # solo mayo tiene dato en ese píxel
    capa2 = resultados[('x', 0)]['capa2']['promedio']['propios']
    assert capa2['confusion'] == [[22, 1, 0], [0, 0, 0], [0, 0, 0]] and capa2['cobertura'] == 1.0


def test_los_pixeles_comunes_restringen_capa1_y_capa2(dos_ventanas):
    comunes = np.ones((4, 6), dtype=bool)
    comunes[3, :] = False
    resultados, _, _ = rm.evaluar('mensual8', 'isabela', 2024, {('x', 0): lambda franja: np.tile([[0.7, 0.2, 0.1]], (len(franja['x']), 1)).astype('float32')},
                                  comunes_isla=comunes, remuestreos=5)
    capa2 = resultados[('x', 0)]['capa2']['promedio']
    assert capa2['propios']['n_validos'] == 23 and capa2['comunes']['n_validos'] == 17
    assert capa2['comunes']['n_referencia'] == 17  # los píxeles comunes también restringen el denominador
    por_ventana = resultados[('x', 0)]['capa1']['comunes']['por_ventana']
    assert sum(f['n_validos'] for f in por_ventana) < sum(f['n_validos'] for f in resultados[('x', 0)]['capa1']['propios']['por_ventana'])


def puntos_sinteticos():
    return pd.DataFrame({'point_id': [f'P{i}' for i in range(8)], 'estrato': ['E1'] * 4 + ['E2'] * 4, 'N_h': 1000, 'W_h': 900000.0,
                         'clase_real': pd.array([1, 2, 3, 1, 2, 3, 1, 2], dtype='Int64'),
                         'fila': [0, 0, 1, 1, 2, 2, 3, 3], 'columna': [0, 1, 2, 3, 0, 1, 2, 3]})


def test_la_capa3_excluye_y_cuenta_los_puntos_sin_prediccion():
    puntos, mapa = puntos_sinteticos(), np.full((4, 6), 2, dtype=np.uint8)
    mapa[0, 0] = 0
    resultado = rm.resumir_capa3(puntos, mapa, replicas=20)
    assert resultado['puntos_sin_prediccion'] == 1 and 'OA' in resultado['metricas']


def test_la_capa3_se_omite_si_un_estrato_queda_con_menos_de_dos_puntos():
    puntos, mapa = puntos_sinteticos(), np.full((4, 6), 2, dtype=np.uint8)
    mapa[2:4, :] = 0
    resultado = rm.resumir_capa3(puntos, mapa, replicas=20)
    assert resultado['puntos_sin_prediccion'] == 4 and resultado['omitido'] == 'puntos insuficientes por estrato'


def test_la_capa3_con_comunes_excluye_los_puntos_no_comunes():
    puntos, mapa = puntos_sinteticos(), np.full((4, 6), 2, dtype=np.uint8)
    comunes = np.ones((4, 6), dtype=bool)
    comunes[0, 0] = False
    assert rm.resumir_capa3(puntos, mapa, comunes, replicas=20)['puntos_sin_prediccion'] == 1


def test_mascara_valida_excluye_mar_y_pixeles_sin_observacion(isla_sintetica, tmp_path, monkeypatch):
    monkeypatch.setattr(rm, 'CARPETA_VALIDEZ', tmp_path / 'validez')
    monkeypatch.setattr(rp, 'ventanas_de_configuracion', lambda nombre, anio: [isla_sintetica])
    valida = rm.mascara_valida('mensual8', 'isabela', 2024)
    esperado = np.ones((4, 6), dtype=bool)
    esperado[0, 0] = esperado[1, 1] = False
    assert (valida == esperado).all() and (tmp_path / 'validez/validez_mensual8_isabela_2024.npz').exists()


@pytest.fixture
def corredor(tmp_path, monkeypatch):
    """`correr` con datos, evaluación y carpetas falsas: solo cuenta lecturas y entrenamientos."""
    x, y = datos_separables()
    llamadas = {'datos': 0, 'entrenados': []}

    def datos_de_entrenamiento(nombre, semilla):
        llamadas['datos'] += 1
        return x, y, {}

    original = rm.entrenar_modelos
    monkeypatch.setattr(rm, 'entrenar_modelos', lambda nombre, semilla, modelos: (llamadas['entrenados'].append((semilla, list(modelos))), original(nombre, semilla, modelos))[1])
    monkeypatch.setattr(rp, 'datos_de_entrenamiento', datos_de_entrenamiento)
    monkeypatch.setattr(rp, 'datos_de_validacion', lambda nombre: (x[:30], y[:30]))
    monkeypatch.setattr(rm, 'evaluar', lambda nombre, isla, anio, predictores, *a, **k: (
        {clave: {'capa1': {}, 'capa2': {}} for clave in predictores}, {(clave, 'promedio'): np.zeros((2, 2), dtype=np.uint8) for clave in predictores}, 0.1))
    monkeypatch.setattr(rm, 'comunes', lambda isla, anio: None)
    monkeypatch.setattr(rm, 'cargar_puntos', lambda isla: None)
    for atributo in ('SALIDA', 'CARPETA_MODELOS', 'CARPETA_MAPAS'):
        monkeypatch.setattr(rm, atributo, tmp_path / atributo.lower())
    return llamadas


def test_los_datos_se_leen_una_vez_por_configuracion_y_semilla(corredor):
    rm.correr('mensual8', [0], ['rf', 'xgboost'])
    assert corredor['datos'] == 1
    assert sorted(p.name for p in rm.SALIDA.glob('*.json')) == ['rf_mensual8_s0.json', 'xgboost_mensual8_s0.json']
    assert json.loads((rm.SALIDA / 'rf_mensual8_s0.json').read_text())['semilla'] == 0


def test_el_corredor_omite_los_resultados_existentes(corredor):
    rm.SALIDA.mkdir(parents=True)
    (rm.SALIDA / 'rf_mensual8_s0.json').write_text('{}')
    rm.correr('mensual8', [0], ['rf', 'xgboost'])
    assert corredor['entrenados'] == [(0, ['xgboost'])]
    assert (rm.SALIDA / 'rf_mensual8_s0.json').read_text() == '{}'
    rm.correr('mensual8', [0], ['rf', 'xgboost'])
    assert corredor['entrenados'] == [(0, ['xgboost'])]  # todo existe: no entrena nada
