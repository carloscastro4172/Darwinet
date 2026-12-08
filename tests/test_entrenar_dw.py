import numpy as np
import pytest
import yaml
from pathlib import Path

from galapagos_fewshot import entrenar_dw as dw


def test_muestras_excluyen_desacuerdo_nan_y_sin_etiqueta():
    entradas = np.arange(2 * 6 * 1 * 5, dtype=np.float32).reshape(2, 6, 1, 5)
    entradas[1, 3, 0, 2] = np.nan
    etiquetas = np.array([[[1, 1, 2, -1, 3]], [[1, 2, 2, -1, 3]]])
    x, y, fraccion = dw.construir_muestras(entradas, etiquetas)
    np.testing.assert_array_equal(y, [1, 3])
    np.testing.assert_array_equal(x[0], entradas[:, :, 0, 0].reshape(-1))
    assert fraccion == 2 / 5


def test_muestreo_estratificado_reproducible():
    x = np.arange(240).reshape(120, 2)
    y = np.repeat([1, 2, 3], [60, 40, 20])
    anios = np.repeat(2017, len(y))
    a, b, _ = dw.muestrear_estratificado(x, y, anios, maximo=30, semilla=0)
    c, d, _ = dw.muestrear_estratificado(x, y, anios, maximo=30, semilla=0)
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b, d)
    np.testing.assert_array_equal(np.unique(b, return_counts=True)[1], [15, 10, 5])


def test_muestreo_por_anio_y_clase():
    anios = np.repeat([2017, 2019], [30, 70])
    y = np.tile([1, 2, 3], 34)[:100]
    x = np.arange(100)[:, None]
    todos, etiquetas, registro = dw.muestrear_estratificado(x, y, anios, maximo=None)
    np.testing.assert_array_equal(todos, x)
    np.testing.assert_array_equal(etiquetas, y)
    seleccion, clases, registro = dw.muestrear_estratificado(x, y, anios, maximo=20)
    assert len(clases) == 20
    assert sum(anios[seleccion[:, 0]] == 2017) == 6
    assert set(clases) == {1, 2, 3}
    assert all(registro[str(a)][str(c)]['despues'] >= 1 for a in (2017, 2019) for c in (1, 2, 3))
    with pytest.raises(ValueError, match='año'):
        dw.muestrear_estratificado(x, y, None, maximo=20)


def test_seleccion_por_menor_log_loss():
    resultados = [{'log_loss': 0.7}, {'log_loss': 0.2}, {'log_loss': 0.4}]
    assert dw.seleccionar_mejor(resultados) == resultados[1]


def test_rejillas_configuradas():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/stage1b.yaml').read_text())
    rejillas = dw.construir_rejillas(cfg)
    assert {k: len(v) for k, v in rejillas.items()} == {'mlp': 36, 'knn': 36, 'xgboost': 36}
    assert len({str(v) for v in rejillas['mlp']}) == 36


def test_anios_configurados_excluyen_2014_y_2015():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / 'configs/stage1b.yaml').read_text())
    for clave in ('entrenamiento', 'isabela_adaptacion'):
        assert cfg['anios'][clave] == [2016, 2017, 2018, 2019, 2020, 2022]


def test_metricas_con_clases_faltantes():
    y = np.array([1, 1, 2])
    prob = np.array([[.8, .2, 0], [.4, .6, 0], [.1, .9, 0]])
    met = dw.metricas_validacion(y, prob)
    assert met['matriz_confusion'] == [[1, 1, 0], [0, 1, 0], [0, 0, 0]]
    assert met['recall_por_clase'] == [0.5, 1.0, 0.0]
    assert np.isfinite(met['log_loss'])


def test_carga_solo_rutas_autorizadas_y_requiere_etiquetas(tmp_path):
    for grupo, anio in [('entrenamiento', 2017), ('entrenamiento', 2019), ('validacion', 2023)]:
        carpeta = tmp_path / grupo / str(anio)
        carpeta.mkdir(parents=True)
        np.savez(carpeta / 'bloque_0_0.npz', entradas=np.ones((2, 6, 1, 1)),
                 etiquetas=np.ones((2, 1, 1)), anio=anio)
    train, validacion = dw.cargar_datos(tmp_path)
    assert len(train[1]) == 2 and len(validacion[1]) == 1
    np.testing.assert_array_equal(train[3], [2017, 2019])
    np.savez(tmp_path / 'validacion/2023/bloque_0_0.npz', entradas=np.ones((2, 6, 1, 1)), anio=2023)
    with pytest.raises((KeyError, ValueError)):
        dw.cargar_datos(tmp_path)


def test_entrenamiento_sintetico_y_figuras(tmp_path):
    rng = np.random.default_rng(0)
    y = np.repeat([1, 2, 3], 8)
    x = rng.normal(size=(24, 12)).astype('float32') + y[:, None]
    cfg = {'semilla_base': 0,
           'mlp': {'rejilla': {'capas': [[4, 3]], 'dropout': [0.0], 'tasa_aprendizaje': [0.01], 'decaimiento': [0.0001]},
                   'epocas_max': 2, 'paciencia': 2, 'activacion': 'silu'},
           'knn': {'k': [3], 'pesos': ['uniform']},
           'xgboost': {'profundidad': [2], 'tasa_aprendizaje': [0.1], 'arboles': [2]}}
    resultados = dw.ejecutar_rejillas(x, y, x, y, cfg)
    for filas in resultados.values():
        assert len(filas) == 1
        assert np.isfinite(filas[0]['log_loss'])
        assert sum(map(sum, filas[0]['matriz_confusion'])) == len(y)
    dw.guardar_figuras(resultados, tmp_path)
    assert len(list(tmp_path.glob('entrenamiento_dw_*.png'))) == 3

@pytest.mark.parametrize('anio', [2015, 2021, 2023, 2024, 2025])
def test_anios_prohibidos(anio, tmp_path):
    with pytest.raises(ValueError, match='Año'):
        dw.cargar_datos(tmp_path, [anio])


def test_pesos_uniformes_y_columnas_temporada():
    np.testing.assert_array_equal(dw.pesos_clase(np.array([1, 1, 2, 3]), False), [1, 1, 1])
    x = np.arange(24).reshape(2, 12)
    np.testing.assert_array_equal(dw.seleccionar_temporada(x, 'calida'), x[:, :6])
    np.testing.assert_array_equal(dw.seleccionar_temporada(x, 'garua'), x[:, 6:])


def test_auc_y_metricas_por_clase():
    y = np.array([1, 2, 3])
    met = dw.metricas_validacion(y, np.eye(3) * .8 + .2 / 3)
    assert met['auc_macro'] == pytest.approx(1)
    assert met['por_clase']['1']['f1'] == pytest.approx(1)
    met = dw.metricas_validacion(y[:2], np.array([[.8, .1, .1], [.1, .8, .1]]))
    assert met['auc_macro'] is None and met['auc_causa']


def test_flujo_multianio_sintetico(tmp_path, monkeypatch):
    import json
    import sys
    from galapagos_fewshot import evaluar_dw, costo_modelos

    cfg = {'semilla_base': 0, 'anios': {'entrenamiento_multianio': [2016, 2017, 2018, 2019, 2020, 2022]},
           'mlp': {'rejilla': {'capas': [[4, 3]], 'dropout': [0.0], 'tasa_aprendizaje': [0.01], 'decaimiento': [0.0001]},
                   'epocas_max': 1, 'paciencia': 1, 'activacion': 'silu', 'semillas_final': [0, 1, 2, 3, 4]},
           'knn': {'k': [3], 'pesos': ['uniform']},
           'xgboost': {'profundidad': [2], 'tasa_aprendizaje': [0.1], 'arboles': [2]},
           'evaluacion': {'intervalos': {'remuestreos': 2, 'semilla': 0}},
           'muestreo': {'maximo_por_modelo': {'mlp': None, 'xgboost': None, 'knn': 18}}}
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/stage1b.yaml').write_text(yaml.safe_dump(cfg))
    rng = np.random.default_rng(10)
    for grupo, anio in [('entrenamiento', a) for a in cfg['anios']['entrenamiento_multianio']] + [('validacion', 2023), ('san_cristobal/prueba', 2024), ('isabela/evaluacion', 2024)]:
        base = 'data/interim/entrenamiento' if grupo in ('entrenamiento', 'validacion') else 'data/interim/evaluacion'
        carpeta = tmp_path / base / grupo / str(anio)
        carpeta.mkdir(parents=True)
        etiquetas = np.tile(np.array([1, 2, 3, 1, 2, 3]), (2, 1, 1))
        np.savez(carpeta / 'bloque_0.npz', entradas=rng.random((2, 6, 1, 6), dtype=np.float32), etiquetas=etiquetas, anio=anio)
    archivo_simulado = str(tmp_path / 'src/galapagos_fewshot/entrenar_dw.py')
    monkeypatch.setattr(dw, '__file__', archivo_simulado)
    monkeypatch.setattr(evaluar_dw, '__file__', archivo_simulado)
    carpeta = tmp_path / 'salida_personalizada'
    monkeypatch.setattr(sys, 'argv', ['entrenar_dw', '--multianio', '--salida', str(carpeta)])
    dw.main()
    import torch
    from galapagos_fewshot.mlp import CompactMLP, predict_proba
    with np.load(carpeta / 'modelos/normalizador.npz') as normalizador:
        media, desviacion = normalizador['media'], normalizador['desviacion']
    with np.load(carpeta / 'validacion_2023/X_validacion.npz') as validacion:
        x_validacion, y_validacion = validacion['X'], validacion['y']
    entrenamiento_original, validacion_original = dw.cargar_datos(tmp_path / 'data/interim/entrenamiento', cfg['anios']['entrenamiento_multianio'])
    np.testing.assert_allclose(media, entrenamiento_original[0].mean(axis=0))
    np.testing.assert_allclose(desviacion, entrenamiento_original[0].std(axis=0))
    np.testing.assert_allclose(x_validacion, (validacion_original[0] - media) / desviacion)
    np.testing.assert_array_equal(y_validacion, validacion_original[1])
    modelo = CompactMLP(in_dim=12, h1=4, h2=3, n_classes=3, act='silu', dropout=0.0)
    modelo.load_state_dict(torch.load(carpeta / 'modelos/mlp.pt', map_location='cpu', weights_only=True))
    with np.load(carpeta / 'validacion_2023/mlp.npz') as predicciones:
        np.testing.assert_array_equal(y_validacion, predicciones['y_true'])
        np.testing.assert_allclose(predict_proba(modelo, x_validacion, device='cpu'), predicciones['proba'], atol=1e-6)
    monkeypatch.setattr(costo_modelos, 'tiempo_inferencia', lambda predecir, x: {'segundos_mediana': 0})
    mascara = tmp_path / 'oceano.npy'
    np.save(mascara, np.array([True, False, False, False, False, False]))
    monkeypatch.setattr(sys, 'argv', ['evaluar_dw', '--salida', str(carpeta), '--mascara-oceano', str(mascara)])
    evaluar_dw.main()
    entrenamiento = json.loads((carpeta / 'entrenamiento_multianio.json').read_text())
    evaluacion = json.loads((carpeta / 'evaluacion_multianio.json').read_text())
    assert len(entrenamiento['modelos']['mlp']['semillas']) == 5
    assert entrenamiento['modelos']['knn']['muestreo']['maximo'] == 18
    assert entrenamiento['modelos']['mlp']['muestreo']['maximo'] is None
    for nombre, esperado in [('knn', 18), ('mlp', 36), ('xgboost', 36)]:
        registro = entrenamiento['modelos'][nombre]['muestreo']['por_anio_y_clase']
        assert sum(clase['despues'] for anio in registro.values() for clase in anio.values()) == esperado
    assert set(json.loads((carpeta / 'ablaciones_multianio.json').read_text())) == {'A0', 'A1', 'A2', 'A3', 'A4'}
    anios = json.loads((carpeta / 'ablaciones_anios_multianio.json').read_text())
    assert [(r['N'], r['anios'], r['muestras_entrenamiento']) for r in anios] == [
        (2, [2017, 2019], 12), (4, [2016, 2017, 2018, 2019], 24),
        (6, [2016, 2017, 2018, 2019, 2020, 2022], 36)]
    ablaciones = json.loads((carpeta / 'ablaciones_multianio.json').read_text())
    for fila, clave in [(anios[0], 'A1'), (anios[2], 'A0')]:
        for metrica in ('log_loss', 'f1_macro', 'kappa'):
            assert fila[metrica] == ablaciones[clave][metrica]
    assert all(np.isfinite(fila['log_loss']) for fila in anios)
    assert len(evaluacion['escenarios']['san_cristobal_prueba_2024']['modelos']['mlp']['semillas']) == 5
    isabela = evaluacion['escenarios']['isabela_evaluacion_2024']['modelos']['knn']
    assert isabela['mascara_aplicada'] is True
    assert isabela['principal_sin_oceano']['por_clase']['1']['soporte'] == 1
    assert isabela['suplemento_con_oceano']['por_clase']['1']['soporte'] == 2
    assert json.loads((carpeta / 'costos_modelos.json').read_text())['knn']['muestras_almacenadas'] == 18
    assert (carpeta / 'costos_modelos.json').exists()
    import csv
    for nombre, columnas in [('mlp', ['epoca', 'perdida_train', 'perdida_val']),
                             ('xgboost', ['ronda', 'logloss_train', 'logloss_val'])]:
        with (carpeta / 'entrenamiento' / f'historial_{nombre}.csv').open() as archivo:
            lector = csv.DictReader(archivo)
            assert lector.fieldnames == columnas
            assert list(lector)
    referencia = None
    for nombre in ('mlp', 'knn', 'xgboost'):
        with np.load(carpeta / 'validacion_2023' / f'{nombre}.npz') as datos:
            assert set(datos.files) == {'y_true', 'y_pred', 'proba', 'bloque', 'fila', 'columna'}
            np.testing.assert_allclose(datos['proba'].sum(axis=1), 1, atol=1e-6)
            actual = [datos[k].copy() for k in ('y_true', 'bloque', 'fila', 'columna')]
            if referencia is not None:
                for a, b in zip(actual, referencia):
                    np.testing.assert_array_equal(a, b)
            referencia = actual
    metricas = json.loads((carpeta / 'metricas_2023.json').read_text())
    assert set(metricas) == {'mlp', 'knn', 'xgboost'}
    for valores in metricas.values():
        assert {'accuracy', 'f1_macro', 'por_clase', 'intervalos_95', 'log_loss',
                'inferencia_ms_millon', 'tamano_modelo_bytes', 'memoria_pico_mb',
                'tiempo_entrenamiento_s'} <= valores.keys()
    entorno = json.loads((carpeta / 'entorno.json').read_text())
    assert {'python', 'torch', 'scikit-learn', 'xgboost', 'imbalanced-learn',
            'SciencePlots', 'cpu', 'gpu', 'ram_bytes', 'semilla', 'fecha'} <= entorno.keys()
    assert not (tmp_path / 'results').exists()


def test_clase_ausente_tiene_metricas_nulas_y_causa():
    r = dw.metricas_validacion(np.array([1, 2]), np.array([[.8, .1, .1], [.1, .8, .1]]))
    assert r['por_clase']['3']['f1'] is None
    assert r['por_clase']['3']['recall'] is None
    assert r['por_clase']['3']['causa']
