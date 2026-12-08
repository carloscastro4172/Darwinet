import importlib.util
import numpy as np
import pytest


def modulo(nombre):
    spec = importlib.util.find_spec('galapagos_fewshot.' + nombre)
    assert spec is not None, f'Falta implementar {nombre}'
    return __import__('galapagos_fewshot.' + nombre, fromlist=[''])


def test_dbcv_canonica_y_permutaciones():
    from hdbscan.validity import validity_index
    t = modulo('teacher_1b')
    rng = np.random.default_rng(8)
    x = np.r_[rng.normal(-3, .1, (20, 2)), rng.normal(3, .1, (20, 2)), [[0, 0]]]
    lab = np.r_[np.zeros(20, dtype=int), np.ones(20, dtype=int), -1]
    order = np.lexsort(x.T[::-1])
    expected = validity_index(x[order], lab[order])
    p = rng.permutation(len(x))
    assert t.dbcv_canonica(x, lab) == pytest.approx(expected)
    assert t.dbcv_canonica(x[p], lab[p]) == pytest.approx(expected)


def test_muestra_descarta_agua_y_observaciones_insuficientes():
    m = modulo('muestra_1b')
    from galapagos_fewshot.stage1b_config import cargar
    cfg = cargar()
    bands = np.ones((6, 1, 4), dtype=float)
    bands[1, 0, 1] = 2
    obs = np.full((1, 4), 3.)
    obs2 = obs.copy(); obs2[0, 2] = 2
    mask = m.mascara_valida(cfg, bands, bands, obs, obs2, np.ones((1, 4), bool))
    assert mask.tolist() == [[True, False, False, True]]
    assert 2021 not in cfg['anios']['entrenamiento']
    with pytest.raises(ValueError, match='entrenamiento'):
        m.cargar_compuesto(cfg, cfg['islas']['calibracion'], 2021, 'calida')


def test_min_samples_no_tiene_tope_de_cluster(monkeypatch):
    from galapagos_fewshot.stage1b_config import cargar
    t = modulo('teacher_1b')
    parametros = []
    class Modelo:
        labels_ = np.array([0, 0, 1, 1, 2, 2])
        relative_validity_ = .1
    def ajustar(x, p):
        parametros.append(p)
        return Modelo()
    monkeypatch.setattr(t, 'fit_hdbscan', ajustar)
    monkeypatch.setattr(t, 'dbcv_canonica', lambda x, labels: .2)
    problema = t.Problema(np.arange(12).reshape(6, 2), cargar())
    resultado = {}
    problema._evaluate(np.array([0., 1., 0., 0.]), resultado)
    assert parametros[0].min_cluster_size == 5
    assert parametros[0].min_samples == 30
    assert resultado['F'] == [-.2, 0.]


def test_eleccion_y_desempate():
    t = modulo('teacher_1b')
    rows = [dict(mediana_ari=.7, ruido=.2, parametros=(5, 3, .1, 'leaf')),
            dict(mediana_ari=.7, ruido=.1, parametros=(7, 3, .1, 'leaf')),
            dict(mediana_ari=.7, ruido=.1, parametros=(6, 3, .1, 'leaf')),
            dict(mediana_ari=.6, ruido=0, parametros=(5, 3, .1, 'leaf'))]
    assert t.elegir(rows) == 2


def test_veredicto():
    t = modulo('teacher_1b')
    from galapagos_fewshot.stage1b_config import cargar
    assert t.veredicto(0, cargar()) == 'teacher no validado; resultados descriptivos'
    assert t.veredicto(float('nan'), cargar()) == 'teacher no validado; resultados descriptivos'


def test_busqueda_usa_yaml_y_es_determinista(tmp_path):
    import yaml
    from galapagos_fewshot.stage1b_config import cargar
    t = modulo('teacher_1b')
    cfg = cargar()
    assert cfg['teacher']['nsga2']['generaciones'] == 15
    cfg['teacher']['nsga2']['generaciones'] = 2
    path = tmp_path / 'stage1b.yaml'
    path.write_text(yaml.safe_dump(cfg))
    short = cargar(path)
    rng = np.random.default_rng(12)
    x = np.r_[rng.normal(-4, .2, (20, 2)), rng.normal(0, .2, (20, 2)), rng.normal(4, .2, (20, 2))]
    a = t.buscar(x, short, 0)
    b = t.buscar(x, short, 0)
    assert a.equals(b)
    short['teacher']['nsga2']['generaciones'] = 15
    c = t.buscar(x, short, 0)
    assert len(c) > len(a)
    assert not a[a.en_frente].equals(c[c.en_frente])


def test_estabilidad_filtra_clusters():
    t = modulo('teacher_1b')
    labels = np.array([0, 0, 0, 1, 1, 1])
    replicas = [np.array([2, 2, 2, 3, -1, -1]), np.array([2, 2, 2, -1, 3, -1])]
    final, scores = t.filtrar_estabilidad(labels, replicas, .6)
    assert scores[0] == 1
    assert scores[1] < .6
    assert final.tolist() == [0, 0, 0, -1, -1, -1]


def test_regresion_dbcv_etapa_1(monkeypatch):
    import json
    from pathlib import Path
    monkeypatch.syspath_prepend('scripts/verificacion')
    from diagnostico_dbcv_stage1b import cargar_muestra
    t = modulo('teacher_1b')
    x, labels, _ = cargar_muestra()
    ref = json.loads(Path('results/stage1b_diagnostico_dbcv/diagnostico_dbcv_paso4.json').read_text())
    assert t.dbcv_canonica(x, labels) == pytest.approx(ref['dbcv_canonico']['valor'], abs=1e-10)


def test_dv5_dbcv_no_finita_en_busqueda_y_criterio(monkeypatch):
    from galapagos_fewshot.stage1b_config import cargar
    t = modulo('teacher_1b')
    monkeypatch.setattr(t, 'validity_index', lambda x, labels: float('nan'))
    x = np.arange(12).reshape(6, 2)
    labels = np.array([0, 0, 1, 1, 2, 2])
    class Modelo:
        labels_ = labels
        relative_validity_ = .1
    monkeypatch.setattr(t, 'fit_hdbscan', lambda *args, **kwargs: Modelo())
    problema = t.Problema(x, cargar())
    out = {}
    problema._evaluate(np.zeros(4), out)
    assert out['F'][0] == 1
    assert t.dbcv_canonica(x, labels) == -1
    assert t.veredicto(float('nan'), cargar()) == 'teacher no validado; resultados descriptivos'


@pytest.fixture
def corrida_sintetica():
    from galapagos_fewshot.stage1b_config import cargar
    cfg = cargar()
    cfg['teacher']['nsga2']['generaciones'] = 2
    cfg['teacher']['nsga2']['poblacion'] = 8
    rng = np.random.default_rng(12)
    x = np.r_[rng.normal(-4, .2, (20, 2)), rng.normal(0, .2, (20, 2)), rng.normal(4, .2, (20, 2))]
    return x, cfg


def test_corrida_guarda_generaciones_y_modelos(tmp_path, corrida_sintetica):
    import json
    t = modulo('teacher_1b')
    x, cfg = corrida_sintetica
    df = t.ejecutar_corrida(x, cfg, 0, tmp_path, 'hash')
    info = json.loads((tmp_path / 'corrida_completa.json').read_text())
    assert info['generaciones'] == 3
    assert info['evaluaciones'] == len(df)
    assert (tmp_path / 'evaluaciones.csv').exists()
    assert len(list((tmp_path / 'modelos').glob('*.joblib'))) == df.en_frente.sum()


def test_corrida_completa_no_reajusta(tmp_path, corrida_sintetica, monkeypatch):
    t = modulo('teacher_1b')
    x, cfg = corrida_sintetica
    original = t.ejecutar_corrida(x, cfg, 0, tmp_path, 'hash')
    def prohibido(*args, **kwargs):
        pytest.fail('Se reajustó un modelo')
    monkeypatch.setattr(t, 'fit_hdbscan', prohibido)
    assert t.ejecutar_corrida(x, cfg, 0, tmp_path, 'hash').equals(original)


def test_reanuda_csv_parcial_con_mismo_frente(tmp_path, corrida_sintetica, monkeypatch):
    import pandas as pd
    t = modulo('teacher_1b')
    x, cfg = corrida_sintetica
    esperado = t.ejecutar_corrida(x, cfg, 0, tmp_path / 'completa', 'hash')
    parcial = tmp_path / 'parcial'
    parcial.mkdir()
    (parcial / 'config_hash.txt').write_text('hash')
    esperado[esperado.generacion == 1].to_csv(parcial / 'evaluaciones.csv', index=False)
    original = t.fit_hdbscan
    ajustados = []
    def contar(x, p, **kwargs):
        if not kwargs.get('prediction_data'):
            ajustados.append(p)
        return original(x, p, **kwargs)
    monkeypatch.setattr(t, 'fit_hdbscan', contar)
    obtenido = t.ejecutar_corrida(x, cfg, 0, parcial, 'hash')
    pd.testing.assert_frame_equal(obtenido, esperado)
    guardados = {t.parametros(row) for _, row in esperado[esperado.generacion == 1].iterrows()}
    assert not guardados.intersection(ajustados)


def test_conteo_incorrecto_repite_corrida(tmp_path, corrida_sintetica, monkeypatch):
    import json
    t = modulo('teacher_1b')
    x, cfg = corrida_sintetica
    t.ejecutar_corrida(x, cfg, 0, tmp_path, 'hash')
    archivo = tmp_path / 'corrida_completa.json'
    info = json.loads(archivo.read_text()); info['evaluaciones'] += 1
    archivo.write_text(json.dumps(info))
    original = t.fit_hdbscan
    llamadas = []
    def contar(*args, **kwargs):
        llamadas.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(t, 'fit_hdbscan', contar)
    t.ejecutar_corrida(x, cfg, 0, tmp_path, 'hash')
    assert llamadas
    assert json.loads(archivo.read_text())['evaluaciones'] == len(t.pd.read_csv(tmp_path / 'evaluaciones.csv'))


def test_hash_distinto_invalida_checkpoint(tmp_path, corrida_sintetica, monkeypatch):
    import json
    t = modulo('teacher_1b')
    x, cfg = corrida_sintetica
    t.ejecutar_corrida(x, cfg, 0, tmp_path, 'hash1')
    original = t.fit_hdbscan
    llamadas = []
    def contar(*args, **kwargs):
        llamadas.append(1)
        return original(*args, **kwargs)
    monkeypatch.setattr(t, 'fit_hdbscan', contar)
    t.ejecutar_corrida(x, cfg, 0, tmp_path, 'hash2')
    assert llamadas
    assert json.loads((tmp_path / 'corrida_completa.json').read_text())['hash_config'] == 'hash2'


def test_ari_reutiliza_predicciones_identicas(monkeypatch):
    t = modulo('teacher_1b')
    a = np.array([0, 0, 1, 1])
    b = np.array([0, 1, 1, 0])
    llamadas = []
    original = t.adjusted_rand_score
    def contar(x, y):
        llamadas.append(1)
        return original(x, y)
    monkeypatch.setattr(t, 'adjusted_rand_score', contar)
    cache = {}
    valor = t.mediana_ari_frentes(a, [a.copy(), b, b.copy()], cache)
    assert valor == pytest.approx(np.median([original(a, a), original(a, b), original(a, b)]))
    assert t.mediana_ari_frentes(b, [a], cache) == pytest.approx(original(b, a))
    assert len(llamadas) == 2
