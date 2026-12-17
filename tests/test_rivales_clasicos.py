import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from galapagos_fewshot.rivales_clasicos import KNNGPU, COLUMNAS_PUNTOS


def test_knn_gpu_igual_a_sklearn_con_pesos_por_distancia():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 14)).astype('float32')
    x[:, 12] = x[:, 12] * 300 + 400  # elevación y pendiente en unidades nativas
    x[:, 13] = x[:, 13] * 10 + 15
    y = rng.integers(1, 4, 600)
    q = np.vstack([rng.normal(size=(150, 14)).astype("float32"), x[:5]])  # los 5 últimos tienen distancia 0
    q[:150, 12] = q[:150, 12] * 300 + 400
    q[:150, 13] = q[:150, 13] * 10 + 15
    z = lambda a: np.hstack([a[:, :12], (a[:, 12:] - x[:, 12:].mean(0)) / x[:, 12:].std(0)])
    esperado = KNeighborsClassifier(n_neighbors=15, weights='distance').fit(z(x), y).predict(z(q))
    obtenido = KNNGPU(15, dispositivo='cpu').fit(x, y).predict(q, bloque=64)
    assert np.array_equal(esperado, obtenido)
    assert np.array_equal(obtenido[-5:], y[:5])


def test_orden_de_las_14_entradas_de_los_puntos():
    assert len(COLUMNAS_PUNTOS) == 14
    assert COLUMNAS_PUNTOS[:6] == ['calida_blue', 'calida_green', 'calida_red', 'calida_nir', 'calida_swir1', 'calida_swir2']
    assert COLUMNAS_PUNTOS[12:] == ['elevacion', 'pendiente']
