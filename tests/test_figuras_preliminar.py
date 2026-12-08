import numpy as np
import pandas as pd
import pytest

from galapagos_fewshot.figuras_preliminar import curvas_aprendizaje, matrices_confusion, curvas_precision_recall


@pytest.fixture
def predicciones(tmp_path):
    rutas = {}
    for modelo in ('mlp', 'knn', 'xgboost'):
        ruta = tmp_path / f'{modelo}.npz'
        np.savez(ruta, y_true=[1, 1, 2, 2], y_pred=[1, 2, 2, 2],
                 proba=[[.8, .2], [.4, .6], [.1, .9], [.2, .8]],
                 bloque=[1, 1, 2, 2], fila=[0, 1, 0, 1], columna=[0, 0, 0, 0])
        rutas[modelo] = ruta
    return rutas


def comprobar_archivos(carpeta, nombre):
    for extension in ('png', 'pdf', 'csv'):
        assert (carpeta / f'{nombre}.{extension}').is_file()


def test_curvas_aprendizaje(tmp_path):
    mlp = tmp_path / 'mlp.csv'
    xgb = tmp_path / 'xgb.csv'
    pd.DataFrame({'epoca': [1, 2], 'perdida_train': [.8, .5], 'perdida_val': [.9, .6]}).to_csv(mlp, index=False)
    pd.DataFrame({'ronda': [1, 2], 'logloss_train': [.7, .4], 'logloss_val': [.8, .5]}).to_csv(xgb, index=False)
    fig = curvas_aprendizaje(mlp, xgb, tmp_path)
    comprobar_archivos(tmp_path, 'f6_curvas_aprendizaje')
    assert 'PRELIMINARY 2016–2019' in fig._suptitle.get_text()


def test_matriz_confusion(predicciones, tmp_path):
    matrices_confusion(predicciones, {1: 'Trees', 2: 'Water'}, tmp_path)
    comprobar_archivos(tmp_path, 'f7_matrices_confusion')
    datos = pd.read_csv(tmp_path / 'f7_matrices_confusion.csv')
    assert np.allclose(datos.groupby(['model', 'true_class']).fraction.sum(), 1)


def test_precision_recall(predicciones, tmp_path):
    curvas_precision_recall(predicciones, {1: 'Trees', 2: 'Water'}, tmp_path)
    comprobar_archivos(tmp_path, 'f8_precision_recall')
    datos = pd.read_csv(tmp_path / 'f8_precision_recall.csv')
    assert set(datos['model']) == set(predicciones)
    assert datos['precision'].between(0, 1).all()


def test_falta_archivo(tmp_path):
    with pytest.raises(FileNotFoundError, match='ausente.csv'):
        curvas_aprendizaje(tmp_path / 'ausente.csv', tmp_path / 'xgb.csv', tmp_path)


def test_estilo_exigido_sin_variantes():
    import ast
    from pathlib import Path
    import galapagos_fewshot.figuras_preliminar as modulo

    arbol = ast.parse(Path(modulo.__file__).read_text())
    llamadas = [n for n in ast.walk(arbol) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr in ('use', 'context')
                and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == 'style']
    assert llamadas
    assert all(ast.literal_eval(n.args[0]) == ['science', 'ieee']
               and n.func.attr == 'use' for n in llamadas)


def test_distribucion_y_firmas(tmp_path):
    from galapagos_fewshot.figuras_preliminar import distribucion_clases, firmas_espectrales
    tabla = pd.DataFrame({'split': ['Train', 'Train'], 'year': [2016, 2016], 'class': ['Water', 'Vegetation'], 'pixels': [2, 4]})
    distribucion_clases(tabla, tmp_path)
    comprobar_archivos(tmp_path, 'f1_distribucion_clases')
    x = np.arange(48, dtype=float).reshape(4, 12) / 100
    firmas_espectrales(x, np.array([0, 0, 1, 1]), {0: 'Water', 1: 'Vegetation'}, tmp_path)
    comprobar_archivos(tmp_path, 'f2_firmas_espectrales')
    assert len(pd.read_csv(tmp_path / 'f2_firmas_espectrales.csv')) == 24


def test_tsne_muestreo_reproducible(tmp_path, monkeypatch):
    import galapagos_fewshot.figuras_preliminar as f
    class TSNEFalso:
        def __init__(self, **kwargs):
            assert kwargs == {'perplexity': 30, 'init': 'pca', 'random_state': 0}
        def fit_transform(self, x):
            return x[:, :2]
    monkeypatch.setattr(f, 'TSNE', TSNEFalso)
    ruta = tmp_path / 'X_validacion.npz'
    np.savez(ruta, X=np.arange(72 * 12).reshape(72, 12), y=np.repeat([0, 1], 36))
    f.tsne_validacion(ruta, {0: 'Water', 1: 'Vegetation'}, tmp_path)
    comprobar_archivos(tmp_path, 'f12_tsne')
    assert len(pd.read_csv(tmp_path / 'f12_tsne.csv')) == 72


def test_tabla_comparacion_y_f9(tmp_path):
    from galapagos_fewshot.figuras_preliminar import tabla_comparacion, barras_f1
    metricas = {}
    for i, nombre in enumerate(('mlp', 'knn', 'xgboost')):
        metricas[nombre] = {'accuracy': .7 + i * .1, 'f1_macro': .6 + i * .1,
                            'log_loss': .4 - i * .1, 'inferencia_ms_millon': 30 - i,
                            'tamano_modelo_bytes': 100 + i,
                            'por_clase': {'1': {'f1': .5 + i * .1}},
                            'intervalos_95': {'f1_macro': [.4 + i * .1, .8 + i * .1],
                                              'por_clase': {'1': {'f1': [.3 + i * .1, .7 + i * .1]}}}}
    tabla_comparacion(metricas, {1: 'Water'}, tmp_path, tmp_path)
    assert r'\textbf{' in (tmp_path / 't5_comparacion.tex').read_text()
    barras_f1(metricas, tmp_path)
    comprobar_archivos(tmp_path, 'f9_macro_f1')


def test_ejemplos_y_perturbacion(tmp_path):
    from galapagos_fewshot.figuras_preliminar import ejemplos_bloques, perturbacion_ejemplo
    rutas = []
    for i in range(3):
        ruta = tmp_path / f'bloque_{i}.npz'
        np.savez(ruta, entradas=np.full((2, 6, 4, 4), .1 + .05 * i),
                 etiquetas=np.ones((2, 4, 4), dtype=int))
        rutas.append(ruta)
    ejemplos_bloques(rutas, {1: 'Water'}, tmp_path)
    perturbacion_ejemplo(rutas[0], tmp_path)
    comprobar_archivos(tmp_path, 'f4_ejemplos')
    comprobar_archivos(tmp_path, 'f5_perturbacion')
    assert 'example, not adopted' in pd.read_csv(tmp_path / 'f5_perturbacion.csv').columns


def test_importancia_modelo_y_archivo_ausente(tmp_path):
    import torch
    from galapagos_fewshot.mlp import CompactMLP
    from galapagos_fewshot.figuras_preliminar import importancia_temporadas
    ruta = tmp_path / 'X_validacion.npz'
    rng = np.random.default_rng(1)
    x = rng.normal(size=(36, 12)).astype('float32')
    y = np.tile([1, 2, 3], 12)
    np.savez(ruta, X=x, y=y)
    modelo = tmp_path / 'mlp.pt'
    torch.save(CompactMLP(in_dim=12, n_classes=3).state_dict(), modelo)
    importancia_temporadas(modelo, ruta, {1: 'Soil', 2: 'Vegetation', 3: 'Water'}, tmp_path)
    comprobar_archivos(tmp_path, 'f11_importancia')
    assert len(pd.read_csv(tmp_path / 'f11_importancia.csv')) == 120
    with pytest.raises(FileNotFoundError, match='ausente.pt'):
        importancia_temporadas(tmp_path / 'ausente.pt', ruta, {1: 'Soil', 2: 'Vegetation', 3: 'Water'}, tmp_path)


def test_mapas_seleccion_y_coordenadas(predicciones, tmp_path, monkeypatch):
    import galapagos_fewshot.entrenar_dw as entrenamiento
    from galapagos_fewshot.figuras_preliminar import mapas_validacion
    rutas = {}
    for i, nombre in enumerate(('mlp', 'knn', 'xgboost')):
        ruta = predicciones[nombre]
        with np.load(ruta) as f:
            datos = dict(f)
        datos['bloque'] = np.array(['bloque_1', 'bloque_1', 'bloque_2', 'bloque_2'])
        datos['proba'] = np.full((4, 2), .1 + i * .1)
        np.savez(ruta, **datos)
        rutas[nombre] = ruta
    monkeypatch.setattr(entrenamiento, 'metricas_validacion', lambda y, p: {'log_loss': float(p[0, 0])})
    for i in (1, 2):
        np.savez(tmp_path / f'bloque_{i}.npz', entradas=np.ones((2, 6, 2, 2)) * .1,
                 etiquetas=np.ones((2, 2, 2)))
    mapas_validacion(rutas, tmp_path, {1: 'Water', 2: 'Vegetation'}, tmp_path,
                      'perdida_blanda_val_2023')
    comprobar_archivos(tmp_path, 'f10_mapas_validacion')
    assert set(pd.read_csv(tmp_path / 'f10_mapas_validacion.csv').model) == {'mlp'}


def test_conteos_respetan_acuerdo_y_solo_etiquetas(tmp_path):
    from galapagos_fewshot.figuras_preliminar import conteos_division
    directorio = tmp_path / '2024'
    directorio.mkdir()
    np.savez(directorio / 'bloque_0.npz', etiquetas=np.array([[[1, 2], [3, 0]], [[1, 3], [3, 0]]]))
    tabla = conteos_division({('Test SC', 2024): directorio}, {1: 'Soil', 2: 'Vegetation', 3: 'Water'})
    assert tabla.pixels.tolist() == [1, 0, 1]
    with pytest.raises(FileNotFoundError, match='bloque_'):
        conteos_division({('Train', 2016): tmp_path / 'ausente'}, {1: 'Soil'})


def test_main_detecta_insumo_faltante_y_rechaza_anios_no_autorizados(tmp_path, monkeypatch):
    from galapagos_fewshot.figuras_preliminar import main
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match='2016'):
        main(['--anios', '2021', '--salida', str(tmp_path / 'out')])
    with pytest.raises(FileNotFoundError, match='stage1b.yaml'):
        main(['--salida', str(tmp_path / 'out')])


def test_main_con_artefactos_sinteticos(tmp_path, monkeypatch):
    import json
    import shutil
    from pathlib import Path
    import torch
    from galapagos_fewshot.mlp import CompactMLP
    import galapagos_fewshot.figuras_preliminar as f
    class TSNEFalso:
        def __init__(self, **kwargs): pass
        def fit_transform(self, x): return x[:, :2]
    monkeypatch.setattr(f, 'TSNE', TSNEFalso)
    config = Path(f.__file__).resolve().parents[2] / 'configs/stage1b.yaml'
    (tmp_path / 'configs').mkdir()
    shutil.copyfile(config, tmp_path / 'configs/stage1b.yaml')
    monkeypatch.chdir(tmp_path)
    carpetas = [f'data/interim/entrenamiento/entrenamiento/{a}' for a in range(2016, 2020)] + [
        'data/interim/entrenamiento/validacion/2023',
        'data/interim/evaluacion/san_cristobal/prueba/2024',
        'data/interim/evaluacion/isabela/evaluacion/2024']
    rng = np.random.default_rng(4)
    for carpeta in carpetas:
        p = Path(carpeta); p.mkdir(parents=True)
        for i in range(3):
            y = np.resize(np.array([1, 2, 3]), (6, 6))
            np.savez(p / f'bloque_{i}.npz', entradas=rng.uniform(0, .3, (2, 6, 6, 6)), etiquetas=np.stack([y, y]))
    raiz = Path('results/preliminar'); (raiz / 'entrenamiento').mkdir(parents=True)
    (raiz / 'validacion_2023').mkdir(); (raiz / 'modelos').mkdir()
    seleccion = {'anios_entrenamiento': [2016, 2017, 2018, 2019], 'modelos': {m: {'seleccion': {'parametros': {'p': 1}}, 'muestreo': {'maximo': None}} for m in f.MODELOS}}
    (raiz / 'entrenamiento_2016_2017_2018_2019.json').write_text(json.dumps(seleccion))
    (raiz / 'entorno.json').write_text(json.dumps({'python': '3'}))
    pd.DataFrame({'epoca': [1], 'perdida_train': [.5], 'perdida_val': [.6]}).to_csv(raiz / 'entrenamiento/historial_mlp.csv', index=False)
    pd.DataFrame({'ronda': [1], 'logloss_train': [.5], 'logloss_val': [.6]}).to_csv(raiz / 'entrenamiento/historial_xgboost.csv', index=False)
    y = np.tile([1, 2, 3], 36); proba = np.eye(3)[y - 1] * .8 + .2 / 3
    metricas = {}
    for m in f.MODELOS:
        np.savez(raiz / f'validacion_2023/{m}.npz', y_true=y, y_pred=y, proba=proba,
                 bloque=np.repeat(['bloque_0', 'bloque_1', 'bloque_2'], 36),
                 fila=np.tile(np.repeat(np.arange(6), 6), 3), columna=np.tile(np.arange(6), 18))
        metricas[m] = {'accuracy': 1., 'f1_macro': 1., 'log_loss': .1, 'inferencia_ms_millon': 10.,
                       'tamano_modelo_bytes': 500, 'tiempo_entrenamiento_s': 1, 'memoria_pico_mb': 2,
                       'por_clase': {str(c): {'f1': 1.} for c in (1, 2, 3)},
                       'intervalos_95': {'f1_macro': [.9, 1.], 'por_clase': {str(c): {'f1': [.9, 1.]} for c in (1, 2, 3)}}}
    (raiz / 'metricas_2023.json').write_text(json.dumps(metricas))
    np.savez(raiz / 'validacion_2023/X_validacion.npz', X=rng.normal(size=(108, 12)).astype('float32'), y=y)
    torch.save(CompactMLP(in_dim=12, n_classes=3).state_dict(), raiz / 'modelos/mlp.pt')
    f.main(['--salida', 'results/figures/revision', '--anios', '2016', '2017', '2018', '2019'])
    assert 'F10: complete-block predictions unavailable' in Path('results/figures/revision/INDICE.md').read_text()
    assert (pd.read_csv('results/figures/revision/f1_distribucion_clases.csv').year == 2024).any()
    assert not Path('results/metrics/preliminar/t5_comparacion.csv').exists()


def test_revision_paleta_y_estadisticas(tmp_path):
    import galapagos_fewshot.figuras_preliminar as f
    assert f.COLORES[:3] == ('#8C6D31', '#009E73', '#0072B2')
    x = np.vstack([np.zeros(12), np.ones(12), np.full(12, np.nan)])
    f.firmas_espectrales(x, np.ones(3), {1: 'Bare soil and rock'}, tmp_path)
    tabla = pd.read_csv(tmp_path / 'f2_firmas_espectrales.csv')
    assert {'median', 'p25', 'p75'} <= set(tabla.columns)
    assert np.allclose(tabla['median'], .5)


def test_revision_bloques_por_clase(predicciones):
    import galapagos_fewshot.figuras_preliminar as f
    assert f.bloques_por_clase(predicciones['mlp'], {1: 'Water', 2: 'Vegetation'}) == {
        'Water': (1, 2), 'Vegetation': (1, 2)}
