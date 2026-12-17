"""Estratos y selección espacial para fotointerpretación.

La separación mínima induce probabilidades de inclusión desiguales; las fórmulas
para muestreo aleatorio simple no describen la varianza de este diseño.
"""
import numpy as np
from scipy.spatial import cKDTree


def estratificar(dw, modelo):
    """Asignar cada píxel válido a un estrato disjunto; cero significa sin dato."""
    dw, modelo = np.asarray(dw), np.asarray(modelo)
    if dw.shape != modelo.shape:
        raise ValueError('Los mapas deben tener la misma forma')
    if not np.isin(dw, [0, 1, 2, 3]).all() or not np.isin(modelo, [0, 1, 2, 3]).all():
        raise ValueError('Clases de mapa inválidas')
    valido = (dw > 0) & (modelo > 0)
    resultado = np.zeros(dw.shape, dtype=np.uint8)
    resultado[valido] = 5
    resultado[valido & (dw == 3) & (modelo == 1)] = 1
    resultado[valido & (dw == 1) & (modelo == 1)] = 2
    resultado[valido & (dw == 2) & (modelo == 2)] = 3
    resultado[valido & (dw == 3) & (modelo == 3)] = 4
    return resultado


def muestrear(estratos, transformada, cuotas, distancia, semilla):
    """Permutación aleatoria por estrato con rechazo por distancia global.

    El orden de estratos afecta la inclusión y se mantiene según `cuotas`.
    Las áreas devueltas están en m², no normalizadas.
    """
    mapa = np.asarray(estratos)
    if mapa.ndim != 2 or distancia < 0 or not np.isin(mapa, range(6)).all():
        raise ValueError('Estratos o distancia inválidos')
    area = abs(transformada.a * transformada.e - transformada.b * transformada.d)
    if area <= 0:
        raise ValueError('Transformada sin área de píxel')
    claves = ('E1', 'E2', 'E3', 'E4a', 'E4b')
    if set(cuotas) != set(claves) or any(int(cuotas[k]) != cuotas[k] or cuotas[k] < 0 for k in claves):
        raise ValueError('Cuotas inválidas')
    rng = np.random.default_rng(semilla)
    elegidos, coords, resumen = [], [], {}
    for codigo, nombre in enumerate(claves, 1):
        candidatos = np.argwhere(mapa == codigo)
        cantidad = len(candidatos)
        candidatos = candidatos[rng.permutation(cantidad)]
        aceptados = 0
        for fila, col in candidatos:
            if aceptados >= cuotas[nombre]:
                break
            x, y = transformada @ (float(col) + .5, float(fila) + .5)
            if coords and cKDTree(coords).query([x, y])[0] < distancia:
                continue
            coords.append((x, y))
            elegidos.append((int(fila), int(col), nombre, x, y))
            aceptados += 1
        resumen[nombre] = {'N_h': cantidad, 'W_h': cantidad * area, 'area_m2': cantidad * area,
                           'n_h': aceptados, 'deficit': int(cuotas[nombre] - aceptados)}
    return elegidos, resumen
