"""Evaluación común sobre bloques de referencia, con bootstrap por bloques."""
import numpy as np

from .evaluar_dw import concordancia


def metricas_bloques(y, pred, bloques, remuestreos, semilla):
    """Bootstrap equivalente a remuestrear píxeles, usando matrices por bloque."""
    y, pred, bloques = np.asarray(y), np.asarray(pred), np.asarray(bloques)
    if y.shape != pred.shape or y.shape != bloques.shape or not len(y):
        raise ValueError('Predicciones y bloques incompatibles')
    resultado = concordancia(y, pred)
    _, indices = np.unique(bloques, return_inverse=True)
    n = indices.max() + 1
    codigos = indices * 9 + (y.astype(int) - 1) * 3 + pred.astype(int) - 1
    matrices = np.bincount(codigos, minlength=n * 9).reshape(n, 3, 3)
    rng = np.random.default_rng(semilla)
    muestras = []
    for _ in range(remuestreos):
        matriz = matrices[rng.integers(n, size=n)].sum(axis=0).astype(float)
        verdaderos, predichos = matriz.sum(axis=1), matriz.sum(axis=0)
        tp = np.diag(matriz)
        f1 = np.divide(2 * tp, verdaderos + predichos, out=np.zeros(3), where=(verdaderos + predichos) != 0)
        total = matriz.sum()
        esperado = (verdaderos * predichos).sum() / total ** 2
        kappa = (tp.sum() / total - esperado) / (1 - esperado) if esperado != 1 else np.nan
        recall = np.divide(tp, verdaderos, out=np.zeros(3), where=verdaderos != 0)
        muestras.append([f1.mean(), kappa, *recall, *f1])
    muestras = np.asarray(muestras)
    intervalo = lambda x: np.percentile(x[np.isfinite(x)], [2.5, 97.5]).tolist() if np.isfinite(x).any() else None
    resultado['intervalos_95'] = {'f1_macro': intervalo(muestras[:, 0]), 'kappa': intervalo(muestras[:, 1]),
                                 'recall_por_clase': [intervalo(muestras[:, i]) for i in range(2, 5)],
                                 'f1_por_clase': [intervalo(muestras[:, i]) for i in range(5, 8)],
                                 'remuestreos_sin_pixeles': 0,
                                 'remuestreos_kappa_definida': int(np.isfinite(muestras[:, 1]).sum())}
    resultado['bootstrap'] = {'remuestreos': remuestreos, 'semilla': semilla, 'n_bloques': int(n)}
    return resultado
