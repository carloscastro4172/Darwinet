import torch
from galapagos_fewshot.costo_modelos import flops_mlp, flops_knn


def test_flops_capas_densas():
    assert flops_mlp(torch.nn.Linear(3, 2)) == 12
    assert flops_mlp(torch.nn.Sequential(torch.nn.Linear(3, 2), torch.nn.ReLU(), torch.nn.Linear(2, 1))) == 16
    assert flops_knn(5, 3) == 30


def test_tiempo_repite_y_trunca_las_filas():
    import numpy as np
    from galapagos_fewshot.costo_modelos import tiempo_inferencia
    x = np.array([[1, 2], [3, 4], [5, 6]])
    muestras = []
    resultado = tiempo_inferencia(lambda filas: muestras.append(filas.copy()), x, repeticiones=3, n_pixeles=7)
    assert len(muestras) == 3 and resultado['pixeles'] == 7
    np.testing.assert_array_equal(muestras[0], x[[0, 1, 2, 0, 1, 2, 0]])
