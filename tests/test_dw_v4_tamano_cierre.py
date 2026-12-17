import pandas as pd

from galapagos_fewshot.dw_v4_tamano_cierre import resumir_precondiciones


def test_precondiciones_exigen_islas_distintas_y_datos_disponibles():
    libro = pd.DataFrame({
        'isla': ['isabela', 'isabela', 'san_cristobal', 'fernandina'],
        'clasificacion': ['no_visto', 'no_visto', 'visto', 'no_visto'],
        'insumos_listos': [True, True, True, False],
    })

    resultado = resumir_precondiciones(libro, {'rango_comun_viable': True}, 2)

    assert resultado['islas_confirmatorias'] == ['isabela']
    assert resultado['rango_comun_viable']
    assert resultado['estado'] == 'inconclusa_no_evaluable'


def test_precondiciones_exigen_tambien_un_rango_comun():
    libro = pd.DataFrame({
        'isla': ['isabela', 'fernandina'],
        'clasificacion': ['no_visto', 'no_visto'],
        'insumos_listos': [True, True],
    })

    sin_rango = resumir_precondiciones(libro, {'rango_comun_viable': False}, 2)
    con_rango = resumir_precondiciones(libro, {'rango_comun_viable': True}, 2)

    assert sin_rango['estado'] == 'inconclusa_no_evaluable'
    assert con_rango['estado'] == 'precondiciones_cumplidas'
