"""Conversión local de conteos Dynamic World en etiquetas estacionales."""

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

from galapagos_fewshot.extraer_entrenamiento import etiquetas_modo


def etiquetas_desde_conteos(conteos, leyenda, regla='R0'):
    if regla in ('R1', 'R2'):
        raise NotImplementedError(regla)
    if regla != 'R0':
        raise ValueError('Regla desconocida.')
    conteos = np.asarray(conteos)
    if (conteos.ndim != 4 or conteos.shape[:2] != (2, 9)
            or conteos.shape[2] % 3 or conteos.shape[3] % 3
            or not np.issubdtype(conteos.dtype, np.integer) or np.any(conteos < 0)):
        raise ValueError('Se esperan conteos no negativos con forma (2, 9, alto, ancho), con dimensiones múltiplos de 3.')
    if leyenda not in (3, 4):
        raise ValueError('La leyenda debe ser 3 o 4.')
    modos = np.where(conteos.sum(axis=1) >= 3, conteos.argmax(axis=1), -1)
    etiquetas = [etiquetas_modo(modo, leyenda) for modo in modos]
    return np.where((etiquetas[0] > 0) & (etiquetas[0] == etiquetas[1]),
                    etiquetas[0], -1).astype(np.int8)


def etiquetas_leyenda_sc(conteos):
    etiquetas = etiquetas_desde_conteos(conteos, 4)
    return np.where(etiquetas == 4, -1, etiquetas).astype(np.int8)


def franja_costa(mar, distancia_m=60, paso_m=30):
    """Distancia a tierra junto al mar; fuera del bloque no se considera mar."""
    mar = np.asarray(mar, dtype=bool)
    costa = binary_dilation(mar) & ~mar
    if not costa.any():
        return np.zeros_like(mar)
    return distance_transform_edt(~costa, sampling=paso_m) <= distancia_m


def aplicar_costa(etiquetas, franja):
    return np.where(franja, -1, etiquetas)
