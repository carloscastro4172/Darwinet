import numpy as np

from galapagos_fewshot.diagnostico_teacher import submuestra, umbral_observaciones, contar_supervivientes


def test_submuestra_sin_reemplazo():
    indices = submuestra(100, np.random.default_rng(3))
    assert len(indices) == 63
    assert len(np.unique(indices)) == 63


def test_umbral_observaciones():
    obs = np.array([3, 7, 8, 9])
    mask, umbral = umbral_observaciones(obs, minimo_filas=2)
    assert umbral == 8
    assert (obs[mask] >= 8).all()


def test_conteos_monotonos():
    conteos = contar_supervivientes({0: .39, 1: .45, 2: .55, 3: .65})
    assert conteos == [3, 2, 1]
