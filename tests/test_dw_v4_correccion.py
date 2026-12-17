"""Controles descriptivos de las correcciones de la etapa 19B."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from galapagos_fewshot.dw_v4_correccion import control_fernandina_semillas, actualizar_d5


def test_superficies_fernandina_usan_area_terrestre_por_pixel():
    from galapagos_fewshot.dw_v4_correccion import superficies_fernandina

    control = pd.DataFrame({
        'fuente': ['DW raw', 'DW clean', 'E3'],
        'n_tierra': [1000, 1000, 1000],
        'n_validos': [900, 900, 900],
        'n_predichos': [800, 800, 800],
        'n_crops': [20, 10, 15],
        'n_built': [8, 0, 5],
        'km2_denominador': [0.9, 0.9, 0.9],
    })

    tabla = superficies_fernandina(control)

    pd.testing.assert_frame_equal(tabla[control.columns], control)
    np.testing.assert_allclose(tabla.km2_crops, [0.018, 0.009, 0.0135])
    np.testing.assert_allclose(tabla.km2_built, [0.0072, 0, 0.0045])
    np.testing.assert_allclose(tabla.km2_predichos, [0.72, 0.72, 0.72])


def test_control_media_dentro_de_rangos():
    control = pd.read_csv('results/metrics/v4/control_fernandina.csv')
    tabla = control_fernandina_semillas(control)
    assert len(tabla) == 20
    assert (tabla['min'] <= tabla.media).all()
    assert (tabla.media <= tabla['max']).all()
    assert (tabla.desviacion >= 0).all()


def test_actualizar_d5_preserva_valores():
    control = pd.read_csv('results/metrics/v4/control_fernandina.csv')
    decision = json.loads(Path('results/metrics/v4/decision.json').read_text())
    base = copy.deepcopy(decision)
    for item in base['bases'].values():
        item['D5'].pop('rangos_por_semilla', None)
        item['D5'].pop('rangos_solapados', None)
    nueva = actualizar_d5(control, base)
    assert nueva == decision
    assert base['veredicto'] == nueva['veredicto']


def test_decisiones_exploratorias_son_post_hoc():
    for exp in ('E2', 'E2b'):
        r = json.loads(Path(f'results/metrics/v4/decision_exploratoria_{exp}.json').read_text())
        assert r['post_hoc'] is True and r['no_confirmatorio'] is True
        assert r['advertencia'] == 'selected on the same targets after seeing them; hypothesis only'
        assert r['candidato'] == exp
