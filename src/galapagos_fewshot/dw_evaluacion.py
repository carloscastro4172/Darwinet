"""Evaluación común sobre bloques de referencia, con bootstrap por bloques."""
import numpy as np

from .evaluar_dw import concordancia


def metricas_bloques(y, pred, bloques, remuestreos, semilla, *, solo_presentes=False):
    """Bootstrap equivalente a remuestrear píxeles, usando matrices por bloque."""
    y, pred, bloques = np.asarray(y), np.asarray(pred), np.asarray(bloques)
    if y.shape != pred.shape or y.shape != bloques.shape or not len(y):
        raise ValueError('Predicciones y bloques incompatibles')
    resultado = concordancia(y, pred)
    if solo_presentes:
        matriz_total = np.asarray(resultado['matriz_confusion'])
        soporte = matriz_total.sum(axis=1)
        diagonal = matriz_total.diagonal()
        denominador = soporte + matriz_total.sum(axis=0)
        f1_total = np.divide(2 * diagonal, denominador, out=np.zeros(3), where=denominador > 0)
        resultado['soporte'] = soporte.tolist()
        resultado['n_clases_promediadas'] = int((soporte > 0).sum())
        resultado['f1_macro'] = float(f1_total[soporte > 0].mean())
    _, indices = np.unique(bloques, return_inverse=True)
    n = indices.max() + 1
    codigos = indices * 9 + (y.astype(int) - 1) * 3 + pred.astype(int) - 1
    matrices = np.bincount(codigos, minlength=n * 9).reshape(n, 3, 3)
    resultado.update(intervalos_desde_matrices(matrices, remuestreos, semilla, solo_presentes=solo_presentes))
    return resultado


def intervalos_desde_matrices(matrices, remuestreos, semilla, *, solo_presentes=False):
    """Bootstrap por bloques a partir de matrices de confusión (bloques, 3, 3), sin expandir los píxeles."""
    n = len(matrices)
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
        muestras.append([f1[verdaderos > 0].mean() if solo_presentes else f1.mean(), kappa, *recall, *f1])
    muestras = np.asarray(muestras)
    intervalo = lambda x: np.percentile(x[np.isfinite(x)], [2.5, 97.5]).tolist() if np.isfinite(x).any() else None
    resultado = {}
    resultado['intervalos_95'] = {'f1_macro': intervalo(muestras[:, 0]), 'kappa': intervalo(muestras[:, 1]),
                                 'recall_por_clase': [intervalo(muestras[:, i]) for i in range(2, 5)],
                                 'f1_por_clase': [intervalo(muestras[:, i]) for i in range(5, 8)],
                                 'remuestreos_sin_pixeles': 0,
                                 'remuestreos_kappa_definida': int(np.isfinite(muestras[:, 1]).sum())}
    resultado['bootstrap'] = {'remuestreos': remuestreos, 'semilla': semilla, 'n_bloques': int(n)}
    return resultado


def metricas_nueve_clases(y, pred, bloques, remuestreos, semilla):
    """Métricas DW de 0 a n−1 con macro F1 sobre soporte observado."""
    from .dw_mensual import _clases
    n_clases = len(_clases())
    y, pred, bloques = np.asarray(y), np.asarray(pred), np.asarray(bloques)
    if (y.ndim != 1 or y.shape != pred.shape or y.shape != bloques.shape or not len(y)
            or np.any((y < 0) | (y >= n_clases) | (pred < 0) | (pred >= n_clases))
            or np.any(y != y.astype(int)) or np.any(pred != pred.astype(int))):
        raise ValueError('Etiquetas o bloques inválidos')
    _, indice = np.unique(bloques, return_inverse=True)
    n_bloques = indice.max() + 1
    codigos = indice * n_clases ** 2 + y.astype(int) * n_clases + pred.astype(int)
    matrices = np.bincount(codigos, minlength=n_bloques * n_clases ** 2).reshape(n_bloques, n_clases, n_clases)

    def calcular(matriz):
        soporte, predichos = matriz.sum(1), matriz.sum(0)
        diagonal = matriz.diagonal()
        f1 = np.divide(2 * diagonal, soporte + predichos, out=np.zeros(n_clases, dtype=float), where=(soporte + predichos) > 0)
        presentes = soporte > 0
        total = matriz.sum()
        esperado = (soporte * predichos).sum() / total ** 2
        kappa = (diagonal.sum() / total - esperado) / (1 - esperado) if esperado != 1 else None
        return soporte, f1, float(f1[presentes].mean()), kappa

    matriz = matrices.sum(0)
    soporte, f1, macro, kappa = calcular(matriz)
    rng = np.random.default_rng(semilla)
    muestras = [calcular(matrices[rng.integers(n_bloques, size=n_bloques)].sum(0)) for _ in range(remuestreos)]
    def intervalo(valores):
        valores = np.asarray([v for v in valores if v is not None and np.isfinite(v)])
        return np.percentile(valores, [2.5, 97.5]).tolist() if len(valores) else None
    return {'clases': _clases(), 'n': int(len(y)), 'confusion': matriz.tolist(),
            'soporte': soporte.tolist(), 'n_clases_promediadas': int((soporte > 0).sum()),
            'f1_por_clase': [float(f1[i]) if soporte[i] else None for i in range(n_clases)],
            'f1_macro': macro, 'kappa': kappa,
            'intervalos_95': {'f1_macro': intervalo([m[2] for m in muestras]),
                              'kappa': intervalo([m[3] for m in muestras]),
                              'f1_por_clase': [intervalo([m[1][i] for m in muestras if m[0][i] > 0]) for i in range(n_clases)]},
            'bootstrap': {'remuestreos': remuestreos, 'semilla': semilla, 'n_bloques': int(n_bloques)}}
