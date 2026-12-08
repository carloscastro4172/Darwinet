import numpy as np
import pytest

from galapagos_fewshot.dynamic_world_piloto import mayoria_temporada
from galapagos_fewshot.extraer_entrenamiento import etiquetas_modo


def funcion():
    from galapagos_fewshot.etiquetas_conteos import etiquetas_desde_conteos
    return etiquetas_desde_conteos


def test_leyenda_cuatro_y_sin_dato():
    c = np.zeros((2, 9, 3, 30), dtype=np.uint8)
    for clase in range(9):
        c[:, clase, :, 3 * clase:3 * clase + 3] = 3
    assert funcion()(c, 4).tolist() == [[4, 2, 3, 3, 3, 3, 1, 1, -1, -1]]


def test_minimo_acuerdo_y_empate():
    c = np.zeros((2, 9, 3, 9), dtype=np.uint8)
    c[:, 1, :, :3] = 2
    c[0, 1, :, 3:6] = 3
    c[1, 7, :, 3:6] = 3
    c[:, 2, :, 6:] = 3
    c[:, 1, :, 6:] = 3
    assert funcion()(c, 4).tolist() == [[-1, -1, 2]]


def test_equivalencia_leyenda_tres_mil_pixeles():
    rng = np.random.default_rng(42)
    escenas = rng.integers(-1, 10, size=(2, 8, 30, 300))
    probabilidades = rng.random(escenas.shape)
    c = np.stack([np.stack([((escenas[t] == k) & (probabilidades[t] >= .5)).sum(axis=0)
                           for k in range(9)]) for t in range(2)]).astype(np.uint8)
    etiquetas = [etiquetas_modo(mayoria_temporada(escenas[t], probabilidades[t], .5)[0])
                 for t in range(2)]
    esperado = np.where((etiquetas[0] > 0) & (etiquetas[0] == etiquetas[1]), etiquetas[0], -1)
    np.testing.assert_array_equal(funcion()(c, 3), esperado)


@pytest.mark.parametrize('regla', ['R1', 'R2'])
def test_reglas_pendientes(regla):
    with pytest.raises(NotImplementedError, match=regla):
        funcion()(np.zeros((2, 9, 3, 3), dtype=np.uint8), 3, regla)


def test_leyenda_sc_y_empate_dw():
    from galapagos_fewshot.etiquetas_conteos import etiquetas_leyenda_sc
    c = np.zeros((2, 9, 3, 30), dtype=np.uint8)
    for clase in range(9):
        c[:, clase, :, 3 * clase:3 * clase + 3] = 3
    c[:, 1, :, 27:] = 3
    c[:, 7, :, 27:] = 3
    assert etiquetas_leyenda_sc(c).tolist() == [[-1, 2, 3, 3, 3, 3, 1, 1, -1, 2]]


def test_franja_costa_y_aplicacion():
    from galapagos_fewshot.etiquetas_conteos import franja_costa, aplicar_costa
    mar = np.zeros((64, 64), dtype=bool)
    assert not franja_costa(mar).any()
    mar[:, :3] = True
    franja = franja_costa(mar)
    assert franja[:, 3:6].all()
    assert not franja[:, 6:].any()
    etiquetas = np.ones((64, 64), dtype=np.int8)
    resultado = aplicar_costa(etiquetas, franja)
    np.testing.assert_array_equal(resultado, np.where(franja, -1, 1))
    assert (etiquetas == 1).all()
