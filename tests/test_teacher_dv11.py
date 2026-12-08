import inspect

import numpy as np
import pandas as pd
import pytest

from galapagos_fewshot import teacher_dv11 as dv
from galapagos_fewshot.stage1b_config import cargar


def test_semillas_y_k():
    cfg = cargar()['teacher_dv11']
    dv.validar_semillas(cfg)
    for seed in (0, 4, 200, 219, 999, 1000, 2000):
        with pytest.raises(ValueError, match='semilla'):
            dv.validar_semillas({**cfg, 'semillas_muestra': [seed]})
    assert dv.ajustar(np.random.default_rng(0).normal(size=(30, 5)), cfg, 100).n_clusters == 3
    assert 'elegir_kmeans' not in inspect.getsource(dv)


def test_nulo_conserva_marginales():
    x = np.arange(60).reshape(12, 5)
    null = dv.copia_nula(x, np.random.default_rng(1))
    assert all(np.array_equal(np.sort(x[:, i]), np.sort(null[:, i])) for i in range(5))


def test_criterios():
    cfg = cargar()['teacher_dv11']
    real = pd.DataFrame({'semilla': np.repeat(range(5), 3), 'jaccard': [0.8]*15, 'conservado': [True]*15})
    nulo = real.assign(jaccard=0.7)
    positivo = dv.criterios(real, nulo, 0.6, 2, cfg)
    assert all(positivo[c]['cumple'] for c in ('C1', 'C2', 'C3', 'C4'))
    assert positivo['veredicto'] == 'teacher DV11 validado'
    negativo = dv.criterios(real, nulo.assign(jaccard=0.9), 0.6, 2, cfg)
    assert negativo['C1']['cumple'] and negativo['C2']['cumple'] and not negativo['C3']['cumple']
    assert negativo['veredicto'] == 'teacher DV11 no validado; resultados descriptivos'
    assert not dv.criterios(real.assign(conservado=False), nulo, 0.4, 1, cfg)['C1']['cumple']
    assert not dv.criterios(real, nulo, 0.4, 1, cfg)['C2']['cumple']
    assert not dv.criterios(real, nulo, 0.4, 1, cfg)['C4']['cumple']


def test_nombrado_solo_entrenamiento():
    meta = pd.DataFrame({'bloque_x': [1, 1, 2, 2, 2], 'bloque_y': [1]*5})
    bloques = pd.DataFrame({'bloque_x': [1, 2], 'bloque_y': [1, 1], 'grupo': ['entrenamiento', 'prueba']})
    tabla = dv.nombrar(np.zeros(5, dtype=int), np.array([0, 0, 1, 1, 1]), meta, bloques, 3, .6)
    assert tabla.loc[0, 'clase'] == 'suelo_roca'
    assert tabla.loc[0, 'pureza'] == 1


def test_entradas_sin_indices():
    cfg = cargar()
    assert not {'DVI', 'MSI'} & {x.upper() for x in cfg['composicion']['bandas']}
    with pytest.raises(ValueError, match='componentes'):
        dv.validar_entrada(np.ones((10, 6)))
