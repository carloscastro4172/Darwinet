import numpy as np
import pytest

from galapagos_fewshot.evaluar_dw import bootstrap_por_bloques, concordancia, linea_base


def test_concordancia_perfecta():
    y = np.array([1, 2, 3, 1])
    assert concordancia(y, y)['f1_macro'] == pytest.approx(1)


def test_linea_base_usa_mayoria_entrenamiento():
    assert linea_base(np.array([1, 2, 2, 3]), 3).tolist() == [2, 2, 2]


def test_bootstrap_reproducible_y_por_bloques():
    bloques = [(np.array([1] * 10), np.array([1] * 10)),
               (np.array([1] * 10), np.array([2] * 10))]
    a = bootstrap_por_bloques(bloques, remuestreos=100, semilla=0)
    assert a == bootstrap_por_bloques(bloques, remuestreos=100, semilla=0)
    assert a['f1_macro'] == pytest.approx([0.0, 1 / 3])


def test_bootstrap_bloque_sin_pixeles():
    bloques = [(np.array([], dtype=int), np.array([], dtype=int)),
               (np.array([1, 2, 3]), np.array([1, 2, 3]))]
    assert bootstrap_por_bloques(bloques, 100, 0)['f1_macro'] == pytest.approx([1, 1])


def test_cargar_bloques_filtro_y_rechaza_anio_distinto(tmp_path):
    from galapagos_fewshot.evaluar_dw import cargar_bloques

    entradas = np.ones((2, 6, 2, 2), dtype=np.float32)
    etiquetas = np.array([[[1, 2], [3, -1]], [[1, 1], [3, -1]]])
    archivo = tmp_path / 'bloque_1.npz'
    np.savez(archivo, entradas=entradas, etiquetas=etiquetas, anio=2024)
    bloques, fraccion = cargar_bloques(tmp_path)
    assert fraccion == 0.5
    assert bloques[0][1].tolist() == [1, 3]
    np.savez(archivo, entradas=entradas, etiquetas=etiquetas, anio=2023)
    with pytest.raises(ValueError, match='Año incompatible'):
        cargar_bloques(tmp_path)


def test_mlp_reproduce_ajuste_existente():
    from galapagos_fewshot.entrenar_dw import _entrenar_mlp
    from galapagos_fewshot.evaluar_dw import entrenar_mlp
    from galapagos_fewshot.mlp import Standardizer

    rng = np.random.default_rng(3)
    x = rng.normal(size=(18, 12)).astype('float32')
    y = np.tile([1, 2, 3], 6)
    xv, yv = x[:6], y[:6]
    parametros = {'capas': [4, 3], 'dropout': 0.0, 'tasa_aprendizaje': 0.001, 'decaimiento': 0.0001}
    cfg = {'activacion': 'silu', 'epocas_max': 2, 'paciencia': 1}
    normalizador = Standardizer.fit(x)
    prob, _ = _entrenar_mlp(normalizador(x), y, normalizador(xv), yv, parametros, cfg, 0)
    predecir = entrenar_mlp(x, y, xv, yv, parametros, cfg, 0)
    np.testing.assert_array_equal(predecir(xv), np.array([1, 2, 3])[prob.argmax(axis=1)])


def test_resumen_cinco_semillas():
    from galapagos_fewshot.evaluar_dw import resumir_semillas
    r = resumir_semillas([{'f1_macro': x} for x in [0, 1, 2, 3, 4]])
    assert r['f1_macro']['media'] == 2
    assert r['f1_macro']['desviacion_estandar'] == pytest.approx(np.std([0, 1, 2, 3, 4]))


def test_evaluacion_usa_probabilidades_y_bootstrap_auc():
    from galapagos_fewshot.evaluar_dw import evaluar_probabilidades
    x = np.eye(3, dtype=np.float32)
    y = np.array([1, 2, 3])
    r = evaluar_probabilidades([(x, y)], lambda datos: datos * .8 + .2 / 3,
                              {'remuestreos': 10, 'semilla': 0})
    assert r['auc_macro'] == pytest.approx(1)
    assert r['intervalos_95']['auc_macro'] == pytest.approx([1, 1])
    assert r['por_clase']['2']['soporte'] == 1


def test_resumen_semillas_incluye_metricas_por_clase_y_ausentes():
    from galapagos_fewshot.evaluar_dw import resumir_semillas
    corridas = [{'auc_macro': None, 'por_clase': {'1': {'f1': float(i)}}} for i in range(5)]
    resumen = resumir_semillas(corridas)
    assert resumen['por_clase']['1']['f1']['media'] == 2
    assert resumen['auc_macro'] is None


def test_bootstrap_probabilistico_incluye_metricas_por_clase():
    from galapagos_fewshot.evaluar_dw import evaluar_probabilidades
    x = np.eye(3)
    r = evaluar_probabilidades([(x, np.array([1, 2, 3]))], lambda a: a * .8 + .2 / 3,
                              {'remuestreos': 2, 'semilla': 0})
    assert r['intervalos_95']['por_clase']['1']['f1'] == pytest.approx([1, 1])


def test_f1_por_clase_y_remuestreos_validos():
    from galapagos_fewshot.evaluar_dw import evaluar_probabilidades
    bloques = [(np.array([[1., 0, 0], [0, 1., 0]]), np.array([1, 1])),
               (np.array([[0, 1., 0]]), np.array([2]))]
    a = evaluar_probabilidades(bloques, lambda x: x, {'remuestreos': 100, 'semilla': 0})
    b = evaluar_probabilidades(bloques, lambda x: x, {'remuestreos': 100, 'semilla': 0})
    assert a == b
    assert a['por_clase']['1']['f1'] == pytest.approx(2 / 3)
    assert a['por_clase']['1']['soporte'] == 2
    assert 0 < a['intervalos_95']['por_clase']['1']['remuestreos_validos'] < 100
    assert a['intervalos_95']['por_clase']['3']['remuestreos_validos'] == 0


def test_mascara_oceano_excluye_solo_pixeles_marcados():
    from galapagos_fewshot.evaluar_dw import evaluar_con_mascara_oceano
    x = np.eye(3)
    bloques = [(x, np.array([1, 2, 3]))]
    r = evaluar_con_mascara_oceano(bloques, lambda datos: datos, {'remuestreos': 4, 'semilla': 0},
                                  np.array([False, True, False]))
    assert r['mascara_aplicada'] is True
    assert r['principal_sin_oceano']['por_clase']['2']['soporte'] == 0
    assert r['suplemento_con_oceano']['por_clase']['2']['soporte'] == 1
    assert r['principal_sin_oceano']['por_clase']['1']['soporte'] == 1
    with pytest.raises(ValueError, match='máscara'):
        evaluar_con_mascara_oceano(bloques, lambda datos: datos, {'remuestreos': 4, 'semilla': 0}, np.array([True]))


def test_artefactos_conservan_coordenadas_y_metricas(tmp_path):
    import json
    from galapagos_fewshot.evaluar_dw import guardar_artefactos_validacion

    ruta = tmp_path / 'datos/validacion/2023'
    ruta.mkdir(parents=True)
    entradas = np.ones((2, 6, 2, 2), dtype=np.float32)
    etiquetas = np.array([[[1, 2], [3, 1]], [[1, 1], [3, 1]]])
    entradas[0, 0, 1, 1] = np.nan
    np.savez(ruta / 'bloque_2_3.npz', entradas=entradas, etiquetas=etiquetas, anio=2023)
    pred = lambda x: np.tile([0.7, 0.2, 0.1], (len(x), 1))
    salida = tmp_path / 'salida'
    guardar_artefactos_validacion(tmp_path / 'datos', salida, {'mlp': (pred, 12, 0.5, 10)},
                                 {'remuestreos': 4, 'semilla': 0}, 0)
    with np.load(salida / 'validacion_2023/mlp.npz') as datos:
        assert datos['y_true'].tolist() == [1, 3]
        assert datos['bloque'].tolist() == ['bloque_2_3', 'bloque_2_3']
        assert datos['fila'].tolist() == [0, 1]
        assert datos['columna'].tolist() == [0, 0]
    met = json.loads((salida / 'metricas_2023.json').read_text())['mlp']
    assert met['accuracy'] == pytest.approx(0.5)
    assert met['por_clase']['1']['f1'] == pytest.approx(2 / 3)
    assert met['intervalos_95']['por_clase']['1']['f1'] == pytest.approx([2 / 3, 2 / 3])
