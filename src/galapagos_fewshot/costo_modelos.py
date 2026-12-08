"""Costos analíticos y mediciones de inferencia en CPU."""
import time

import numpy as np
from torch import nn


def flops_mlp(modelo):
    return 2 * sum(c.in_features * c.out_features for c in modelo.modules() if isinstance(c, nn.Linear))


def flops_knn(n_entrenamiento, dimensiones):
    return 2 * n_entrenamiento * dimensiones


def costo_xgboost(modelo, profundidad):
    tabla = modelo.get_booster().trees_to_dataframe()
    arboles = int(tabla['Tree'].nunique())
    hojas = int((tabla['Feature'] == 'Leaf').sum())
    return {'nodos': len(tabla), 'hojas': hojas, 'arboles': arboles,
            'comparaciones_maximas': profundidad * arboles, 'flops': None}


def tiempo_inferencia(predecir, x, repeticiones=3, n_pixeles=1_000_000):
    if not len(x):
        raise ValueError('El conjunto de prueba está vacío')
    muestra = np.tile(x, (int(np.ceil(n_pixeles / len(x))), 1))[:n_pixeles]
    tiempos = []
    for _ in range(repeticiones):
        inicio = time.perf_counter()
        predecir(muestra)
        tiempos.append(time.perf_counter() - inicio)
    return {'segundos_mediana': float(np.median(tiempos)), 'segundos': tiempos,
            'pixeles': n_pixeles, 'metodo': 'filas de prueba repetidas y truncadas'}
