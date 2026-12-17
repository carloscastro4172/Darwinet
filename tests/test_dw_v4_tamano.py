import numpy as np
import pytest

from galapagos_fewshot.dw_v4_tamano import resumir_viabilidad


def test_rango_comun_usa_solo_identidades_con_entradas_validas():
    resultado = resumir_viabilidad(
        anio=np.array([2016, 2016, 2016, 2016, 2022, 2022, 2022, 2022]),
        y9=np.array([0, -1, 1, 0, 1, -1, 1, 0]),
        retenidos={
            'v3': np.array([True, True, True, False, True, True, False, True]),
            'alt': np.array([True, True, True, True, True, False, True, False]),
        },
        n0=2,
        clases=['water', 'trees'],
        n_semillas=5,
    )

    assert resultado['n_pool_ajuste'] == 8
    assert resultado['n_pool_entradas_validas'] == 6
    assert resultado['elegibilidad'] == {
        'v3': {'antes_cruce': 6, 'despues_cruce': 4},
        'alt': {'antes_cruce': 6, 'despues_cruce': 5},
    }
    assert resultado['elegibles_por_clase_limpia'] == {
        'v3': {'water': 2, 'trees': 2},
        'alt': {'water': 2, 'trees': 3},
    }
    assert resultado['por_anio'][0]['alt_despues_cruce'] == 3
    assert resultado['rejilla'] == [2, 4]
    assert resultado['rango_comun_viable']
    assert not resultado['e3_viable']
    assert resultado['entrenamientos_previstos_si_se_autoriza'] == 25


@pytest.mark.parametrize(
    'n0, esperado, viable, e3, corridas',
    [(2, [2, 4, 5], True, True, 30), (5, [], False, False, 0), (6, [], False, False, 0)],
)
def test_rejilla_incluye_extremo_y_exige_crecimiento(n0, esperado, viable, e3, corridas):
    resultado = resumir_viabilidad(
        anio=np.full(6, 2016),
        y9=np.zeros(6, dtype=int),
        retenidos={'v3': np.ones(6, dtype=bool), 'alt': np.arange(6) < 5},
        n0=n0,
        clases=['water'],
        n_semillas=5,
    )

    assert resultado['n_comun'] == 5
    assert resultado['rejilla'] == esperado
    assert resultado['rango_comun_viable'] == viable
    assert resultado['e3_viable'] == e3
    assert resultado['entrenamientos_previstos_si_se_autoriza'] == corridas
