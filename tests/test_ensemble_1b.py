import numpy as np
from sklearn.metrics import silhouette_score

from galapagos_fewshot.ensemble_1b import copia_nula, remuestrear, silhouette_sin_ruido, elegir_kmeans
from galapagos_fewshot.teacher_1b import filtrar_estabilidad


def test_nulo_conserva_marginales_y_altera_correlacion():
    x = np.arange(200, dtype=float)
    X = np.column_stack((x, x * 2, x * -3))
    nulo = copia_nula(X, np.random.default_rng(4))
    np.testing.assert_allclose(nulo.mean(axis=0), X.mean(axis=0))
    np.testing.assert_allclose(nulo.std(axis=0), X.std(axis=0))
    assert abs(np.corrcoef(nulo.T)[0, 1]) < 0.4


def test_remuestreo_mismo_tamano_con_reemplazo():
    indices = remuestrear(100, np.random.default_rng(0))
    assert len(indices) == 100
    assert len(np.unique(indices)) < 100


def test_silhouette_dbscan_ignora_ruido():
    X = np.array([[0.], [0.1], [4.], [4.1], [2.]])
    labels = np.array([0, 0, 1, 1, -1])
    assert silhouette_sin_ruido(X, labels) == silhouette_score(X[:4], labels[:4])
    assert np.isnan(silhouette_sin_ruido(X, np.array([0, 0, 0, 0, -1])))


def test_kmeans_es_determinista():
    X = np.random.default_rng(3).normal(size=(40, 5))
    assert elegir_kmeans(X, 7)[0] == elegir_kmeans(X, 7)[0]


def test_jaccard_etiquetas_identicas():
    labels = np.array([0, 0, 1, 1, -1])
    _, scores = filtrar_estabilidad(labels, [labels.copy()], 0.6)
    assert scores == {0: 1.0, 1: 1.0}
