"""Pruebas de las garantías de ejecución de la fase B."""
from unittest.mock import patch
import pytest
import torch
from galapagos_fewshot.dw_v4_evaluacion import solo_cpu, _cpu_resultado


def test_solo_cpu():
    with patch('torch.cuda.is_available', return_value=True):
        with solo_cpu():
            assert not torch.cuda.is_available()
        assert torch.cuda.is_available()


def test_entrenamiento_rechaza_gpu(monkeypatch):
    import galapagos_fewshot.dw_v4_evaluacion as ev
    monkeypatch.setattr(ev, '_seleccion', lambda: {'Q*': 'sqrt', 'q*': 'q0.50'})
    monkeypatch.setattr(ev.dw_v4, '_config', lambda: {'semillas_modelo': [0], 'semilla_muestra': 0})
    monkeypatch.setattr(ev.dw_v4, 'entrenar_celda', lambda *a, **kw: {'resultado': {'dispositivo': 'cuda'}})
    with pytest.raises(RuntimeError):
        ev.entrenar_experimento('E0r', 0)

import numpy as np
from galapagos_fewshot.dw_v4_evaluacion import (EXPERIMENTOS, _indices_remuestreo,
    contrastes_pareados, _independiente)


def test_bootstrap_pareado_misma_remuestra():
    a = _indices_remuestreo(4, 10, 0)
    b = _indices_remuestreo(4, 10, 0)
    assert np.array_equal(a, b) and a.shape == (10, 4)


def test_contraste_cero_para_experimento_identico():
    m = np.zeros((4, len(EXPERIMENTOS), 5, 9, 9), dtype=int)
    m[:, :, :, 0, 0] = 15
    m[:, :, :, 1, 1] = 15
    t = contrastes_pareados(m, _indices_remuestreo(4, 30, 0))
    fila = t[(t.contraste == 'E0r-E0') & (t.clase == 'macro')].iloc[0]
    assert fila['delta'] == fila.ic95_inferior == fila.ic95_superior == 0


def test_e2b_mismo_n_que_e0():
    import json
    from pathlib import Path
    raiz = Path('results/metrics/v4')
    if not (raiz / 'entrenamiento_E2b_0.json').exists():
        pytest.skip('Entrenamiento de fase B no disponible')
    e0 = json.loads((raiz / 'entrenamiento_E0r_0.json').read_text())
    e2b = json.loads((raiz / 'entrenamiento_E2b_0.json').read_text())
    assert e2b['n_entrenamiento'] == e0['n_entrenamiento']


def test_e3_soporte_built_mayor_que_v3():
    import json
    from pathlib import Path
    raiz = Path('results/metrics/v4')
    if not (raiz / 'entrenamiento_E3_0.json').exists():
        pytest.skip('Entrenamiento de fase B no disponible')
    e0 = json.loads((raiz / 'entrenamiento_E0r_0.json').read_text())
    e3 = json.loads((raiz / 'entrenamiento_E3_0.json').read_text())
    assert e3['conteos_clase'][6] >= 2 * e0['conteos_clase'][6] or e3['conteos_clase'][6] == e3['retenidos_clase'][6]


def test_veredictos_preregistrados():
    from galapagos_fewshot.dw_v4_evaluacion import veredicto
    assert veredicto(dict(D1=True,D2=True,D3=True,D4=True,D5=True)) == 'v4 selected'
    assert veredicto(dict(D1=True,D2=True,D3=False,D4=True,D5=True)) == 'agreement-only improvement'
    assert veredicto(dict(D1=False,D2=True,D3=False,D4=True,D5=True)) == 'no sufficient evidence / negative result'


def test_parametros_plan_congelado():
    from galapagos_fewshot.dw_v4_evaluacion import _parametros_plan
    p = _parametros_plan()
    assert p['destinos_minimos'] == 2 and p['proporcion_mayoritaria'] == .05 and p['ic_d2_min'] == -.05


def test_independiente_ponderada_y_sin_prediccion():
    import pandas as pd
    datos = {'referencia': np.array([[1, 2, 3, 1, 2, 3]]), 'tierra': np.ones((1, 6), bool)}
    # DW 6, 1 and 0 map to macroclasses 1, 2 and 3.
    pred = np.array([[6, 1, 0, 6, 1, 255]], dtype=np.uint8)
    manual = pd.DataFrame({'fila': [0]*6, 'columna': list(range(6)), 'clase_real': [1,2,3,1,2,3],
                           'estrato': ['E1']*6, 'W_h': [1.]*6, 'N_h': [100]*6})
    filas = _independiente(datos, pred, manual, np.ones((1, 6), bool), {})
    macro = [f for f in filas if f['fuente'] == 'manual photointerpretation' and f['clase'] == 'macro_con_soporte'][0]
    assert macro['n_excluidos_sin_prediccion'] == 1
    assert macro['f1'] == pytest.approx(1.)


def test_metricas_e0_igual_a_auditoria():
    from pathlib import Path
    import pandas as pd
    ruta = Path('results/metrics/v4/metricas_isabela.csv')
    if not ruta.exists():
        pytest.skip('Evaluación de fase B no disponible')
    actual = pd.read_csv(ruta, dtype={'clase':str})
    anterior = pd.read_csv('results/metrics/auditoria_9c_metricas_isabela_estudiante_vs_limpio.csv', dtype={'clase':str})
    actual = actual[(actual.experimento == 'E0') & (actual.semilla == 0) & (actual.poblacion == 'P_ret_v3')]
    anterior = anterior[anterior.semilla == 0]
    comparacion = actual.merge(anterior, on='clase', suffixes=('_nueva', '_auditoria'))
    assert np.array_equal(comparacion.soporte_ref_nueva, comparacion.soporte_ref_auditoria)
    np.testing.assert_allclose(comparacion.f1_nueva, comparacion.f1_auditoria, equal_nan=True)
    # Audit stage 19 uses retained pixels; P_todos is a different population.
    total = pd.read_csv(ruta)
    poblacion = total[(total.experimento == 'E0') & (total.semilla == 0) & (total.poblacion == 'P_todos')]
    assert poblacion.n_poblacion.iloc[0] > actual.n_poblacion.iloc[0]


def test_e0r_predicciones_y_bootstrap_identicos():
    from pathlib import Path
    from galapagos_fewshot.dw_v4_evaluacion import DESTINOS
    raiz = Path('results/models/v4')
    if not (raiz / 'pred_sc_prueba_E0_0.npz').exists():
        pytest.skip('Evaluación de fase B no disponible')
    for destino in DESTINOS:
        for semilla in range(5):
            with np.load(raiz / f'pred_{destino}_E0_{semilla}.npz') as a, np.load(raiz / f'pred_{destino}_E0r_{semilla}.npz') as b:
                np.testing.assert_array_equal(a['pred'], b['pred'])
