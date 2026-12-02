"""Diagnóstico §0, paso 4: mecanismo de la dependencia del orden en hdbscan.validity.

Mecanismo leído en hdbscan/validity.py (internal_minimum_spanning_tree): para cada arista del MST,
los candidatos de desempate son los puntos con distancia `np.isclose` a la arista (rtol=1e-5, atol=1e-8),
y se toma candidates[0], es decir, el primero en orden de filas.

Este paso mide:
  4a. Pares de distancias con al menos un vecino isclose (criterio de la librería), por clúster.
  4b. DBCV con filas ordenadas canónicamente (np.lexsort): debe ser idéntica para cualquier permutación.
  4c. relative_validity_ con filas ordenadas canónicamente, para 10 permutaciones.
No entrena modelos ni exporta compuestos. Escribe en results/stage1b_diagnostico_dbcv/.
"""
import json
import sys
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd

RAIZ = Path('/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos')
sys.path.insert(0, str(RAIZ / 'src'))
sys.path.insert(0, str(RAIZ / 'scripts/verificacion'))
SAL = RAIZ / 'results/stage1b_diagnostico_dbcv'

import diagnostico_dbcv_stage1b as d1  # noqa: E402
from galapagos_fewshot import discovery  # noqa: E402

SEMILLAS = list(range(100, 110))


def fraccion_con_isclose(valores):
    """Fracción de distancias que tienen otra distancia a distancia isclose (rtol=1e-5, atol=1e-8)."""
    s = np.sort(valores)
    diff = np.diff(s)
    tol = 1e-8 + 1e-5 * np.abs(s[1:])
    cerca = diff <= tol
    marcado = np.zeros(s.size, dtype=bool)
    marcado[1:] |= cerca
    marcado[:-1] |= cerca
    return float(marcado.mean())


def paso_4a(X, lab):
    filas = []
    for c in sorted(set(lab.tolist())):
        if c < 0:
            continue
        idx = np.flatnonzero(lab == c)
        D = np.sqrt(((X[idx][:, None, :] - X[idx][None, :, :]) ** 2).sum(-1))
        d = D[np.triu_indices(len(idx), k=1)]
        filas.append(dict(cluster=int(c), puntos=int(len(idx)), pares=int(d.size),
                          fraccion_pares_con_vecino_isclose=round(fraccion_con_isclose(d), 4)))
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    d = D[np.triu_indices(len(X), k=1)]
    filas.append(dict(cluster='todos', puntos=int(len(X)), pares=int(d.size),
                      fraccion_pares_con_vecino_isclose=round(fraccion_con_isclose(d), 4)))
    return pd.DataFrame(filas)


def canonico(X, lab):
    orden = np.lexsort(X.T[::-1])
    return X[orden], lab[orden]


def paso_4b_4c(X, lab, p):
    dbcv_c, rv_c, ari_c = [], [], []
    ref = canonico(X, lab)
    for s in SEMILLAS:
        perm = np.random.default_rng(s).permutation(len(X))
        Xc, lc = canonico(X[perm], lab[perm])
        dbcv_c.append(float(hdbscan.validity.validity_index(Xc, lc)))
        cl = discovery.fit_hdbscan(Xc, p)
        rv_c.append(float(cl.relative_validity_))
    X_iguales = all(np.array_equal(canonico(X[np.random.default_rng(s).permutation(len(X))],
                                            lab[np.random.default_rng(s).permutation(len(X))])[0], ref[0])
                    for s in SEMILLAS)
    return dict(
        dbcv_canonico=dict(valores=dbcv_c, desv=float(np.std(dbcv_c)), valor=float(dbcv_c[0])),
        relative_validity_canonico=dict(valores=rv_c, desv=float(np.std(rv_c))),
        dbcv_canonico_original=float(hdbscan.validity.validity_index(ref[0], ref[1])),
        X_canonica_identica_en_permutaciones=bool(X_iguales),
    )


def main():
    X, lab, p = d1.cargar_muestra()
    t4a = paso_4a(X, lab)
    t4a.to_csv(SAL / 'D4a_vecinos_isclose_por_cluster.csv', index=False)
    print(t4a.to_string(index=False), flush=True)
    r = paso_4b_4c(X, lab, p)
    print(json.dumps({k: v for k, v in r.items()}, indent=2, default=float)[:1500], flush=True)
    (SAL / 'diagnostico_dbcv_paso4.json').write_text(
        json.dumps(dict(paso4a='D4a_vecinos_isclose_por_cluster.csv', **r), indent=2, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
