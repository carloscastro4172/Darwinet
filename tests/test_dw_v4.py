"""Controles de reproducción de la fase A."""
import json
from pathlib import Path

import pytest

from galapagos_fewshot.dw_v4 import entrenar_celda


def test_e0_reproduce_v3():
    referencia = json.loads(Path('results/metrics/dw_student_limpio_sce_0_9c.json').read_text())
    from galapagos_fewshot.dw_v4_evaluacion import solo_cpu
    with solo_cpu():
        obtenido = entrenar_celda('v3', 'v3', 0)
    assert obtenido['conteos_clase'] == referencia['conteos_clase']
    assert obtenido['conteos_clase'][6] == 192
    assert obtenido['resultado']['mejor_f1_validacion'] == pytest.approx(referencia['mejor_f1_validacion'], abs=1e-6)

import numpy as np
from galapagos_fewshot.dw_v4 import (asignar_cuotas, muestrear_estratificado,
    retencion_pool_entrenamiento, retenido_por_umbral, umbrales_por_clase, _etapa)


def test_sin_empates_retencion_exacta():
    h = np.r_[np.zeros(40), np.ones(60)]
    n = np.ones(100)
    r, cortes = retencion_pool_entrenamiento(h, n, np.zeros(100), np.ones(100, bool), np.full(100, 2019), np.arange(100), .25, 0)
    assert r.sum() == 25
    assert retenido_por_umbral(np.zeros(1), np.ones(1), np.zeros(1), np.ones(1, bool), cortes)[0]
    r2, _ = retencion_pool_entrenamiento(h, n, np.zeros(100), np.ones(100, bool), np.full(100, 2019), np.arange(100), .25, 0)
    assert np.array_equal(r, r2)


def test_sin_empates_prefiere_mas_escenas():
    r, _ = retencion_pool_entrenamiento(np.zeros(4), np.arange(4), np.zeros(4), np.ones(4, bool), np.ones(4), np.arange(4), .5, 0)
    assert r.tolist() == [False, False, True, True]


def test_q1_retiene_todo_lo_valido():
    r, _ = retencion_pool_entrenamiento(np.zeros(3), np.ones(3), np.zeros(3), np.array([True, False, True]), np.ones(3), np.arange(3), 1, 0)
    assert r.tolist() == [True, False, True]


def test_cuotas_y_muestreo():
    for esquema in ('prop', 'sqrt', 'eq'):
        c = asignar_cuotas(np.array([100, 10, 0]), 60, esquema)
        assert c.sum() == 60 and (c <= [100, 10, 0]).all() and c[2] == 0
    assert asignar_cuotas(np.array([100, 10, 0]), 60, 'eq')[1] == 10
    assert asignar_cuotas(np.array([90, 10]), 50, 'prop').tolist() == [45, 5]
    d = {'y9': np.repeat([0, 1], 30), 'anio': np.tile(np.repeat([2016, 2017, 2018], 10), 2), 'bloque': np.arange(60) % 4}
    idx = muestrear_estratificado(d, np.ones(60, bool), 24, 'eq', 0)
    assert len(idx) == len(set(idx)) == 24
    assert set(d['anio'][idx]) == {2016, 2017, 2018}
    assert np.array_equal(idx, muestrear_estratificado(d, np.ones(60, bool), 24, 'eq', 0))


def test_permiso():
    with pytest.raises(PermissionError):
        entrenar_celda('v3', 'v3', 0, grupos=('entrenamiento', 'prueba'))
    with pytest.raises(PermissionError):
        entrenar_celda('v3', 'v3', 0, isla='isabela')


def test_umbral_v3_reproduce_json():
    actual = umbrales_por_clase(_etapa()['anios']['entrenamiento'], .25, 'v3')
    esperado = json.loads(Path('results/metrics/dw_limpieza_san_cristobal_2016.json').read_text())['umbrales']
    assert set(actual) == {int(k) for k in esperado}
    for k, v in esperado.items():
        assert actual[int(k)][0] == pytest.approx(v, abs=1e-9)


def test_conteo_built_estratificado_mayor():
    from galapagos_fewshot.dw_v4 import construir_entrenamiento
    d = construir_entrenamiento('eq', 'v3', 0, anios=_etapa()['anios']['entrenamiento'])
    built = int((d['y9'] == 6).sum())
    assert built >= 2 * 192 or built == d['retenidos_clase'][6]


def test_seleccion_guarda_desempate_y_no_sobrescritura(monkeypatch, tmp_path):
    import pandas as pd
    import galapagos_fewshot.dw_v4 as v4
    monkeypatch.setattr(v4, 'RAIZ', tmp_path)
    monkeypatch.setattr(v4, 'verificar_preregistro', lambda: None)
    monkeypatch.setattr(v4, '_config', lambda: {'semillas_seleccion': [0, 1, 2], 'guarda_soporte': 1000,
        'guarda_perdida_f1': .05, 'empate': .005, 'esquemas_cuota': ['prop', 'sqrt', 'eq'],
        'filtros': ['v3', 'q0.25', 'q0.50', 'q0.75', 'q1.00']})
    ruta = tmp_path / 'results/metrics/v4'
    ruta.mkdir(parents=True)
    (ruta / 'seleccion_rejilla.csv').write_text('test')
    (ruta / 'preregistro.json').write_text('test')
    filas = []
    for m in ['v3', 'prop', 'sqrt', 'eq']:
        for f in ['v3', 'q0.25', 'q0.50', 'q0.75', 'q1.00']:
            for s in range(3):
                score = {'v3': .7, 'prop': .801, 'sqrt': .804, 'eq': .9}[m] if f == 'v3' else {'v3': .7, 'q0.25': .801, 'q0.50': .804, 'q0.75': .78, 'q1.00': .77}[f]
                fila = {'muestreador': m, 'filtro': f, 'semilla': s, 'f1_macro': score}
                for i in range(9):
                    fila[f'soporte_clase_{i}'] = 1000 if i == 0 else 1
                    fila[f'f1_clase_{i}'] = .5 if m == 'eq' else .8
                filas.append(fila)
    resultado = v4.elegir(pd.DataFrame(filas))
    assert resultado['Q*'] == 'prop' and resultado['q*'] == 'q0.25'
    assert 'eq' in resultado['excluidas']
    with pytest.raises(FileExistsError):
        v4.elegir(pd.DataFrame(filas))
