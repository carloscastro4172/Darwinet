"""Diagnóstico §0 de la etapa 1b: por qué DBCV (hdbscan.validity.validity_index) depende del orden de filas.

No entrena modelos ni exporta compuestos. Usa la muestra de descubrimiento de la reproducción
(results/stage1b_reproduccion/indices_reejecucion.npz) y la solución oficial (results/stage1_sc/metrics.json).
Escribe en results/stage1b_diagnostico_dbcv/. No modifica results/stage1_sc/ ni configs/.

Pasos:
  1. Confirma que X y las etiquetas se permutan con el mismo índice.
  2a. Cuenta distancias empatadas dentro de cada clúster (distancias euclídeas en el espacio estandarizado).
  2b. Repite DBCV con 10 permutaciones tras añadir ruido mínimo fijo (semilla registrada).
  3.  Para la permutación con relative_validity_ bajo, ARI entre etiquetas reajustadas y originales.
"""
import json
import sys
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

RAIZ = Path('/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos')
sys.path.insert(0, str(RAIZ / 'src'))
sys.path.insert(0, str(RAIZ / 'scripts/verificacion'))
SAL = RAIZ / 'results/stage1b_diagnostico_dbcv'
SAL.mkdir(parents=True, exist_ok=True)

import verificacion_stage1b_v2 as v  # noqa: E402
from galapagos_fewshot import discovery  # noqa: E402

SEMILLAS_PERM = list(range(100, 110))      # las mismas 10 semillas que M2b
SEMILLA_RUIDO = 2026                     # registrada en el diagnóstico
RUIDOS = [1e-6, 1e-5]


def cargar_muestra():
    sc, refl, std, ref, bloque, cand = v.cargar()
    disc = np.load(v.REF / 'indices_reejecucion.npz')['disc']
    X = std(refl[disc]).astype(np.float64)
    p = discovery.HDBParams(**json.loads((v.OFICIAL / 'metrics.json').read_text())['discovery']['chosen'])
    lab = discovery.fit_hdbscan(X, p).labels_
    return X, lab, p


def paso_1_indices(X, lab):
    """Permutación de X y de lab con el mismo índice: verificación por comparación con el orden original."""
    perm = np.random.default_rng(SEMILLAS_PERM[0]).permutation(len(X))
    Xp, lp = X[perm], lab[perm]
    ok_X = np.array_equal(Xp[np.argsort(perm)], X)
    ok_l = np.array_equal(lp[np.argsort(perm)], lab)
    misma_fila = all(np.array_equal(X[i], Xp[np.where(perm == i)[0][0]]) and
                     lab[i] == lp[np.where(perm == i)[0][0]] for i in range(0, len(X), 500))
    return dict(X_se_restaura=bool(ok_X), etiquetas_se_restauran=bool(ok_l), fila_con_su_etiqueta=bool(misma_fila))


def paso_2a_empates(X, lab):
    """Distancias euclídeas: pares empatados (mismo valor) dentro de cada clúster."""
    filas = []
    for c in sorted(set(lab.tolist())):
        idx = np.flatnonzero(lab == c)
        if c < 0 or len(idx) < 3:
            continue
        D = np.sqrt(((X[idx][:, None, :] - X[idx][None, :, :]) ** 2).sum(-1))
        iu = np.triu_indices(len(idx), k=1)
        d = D[iu]
        valores, cuentas = np.unique(d, return_counts=True)
        pares = d.size
        en_empate = int(cuentas[cuentas > 1].sum())
        filas.append(dict(cluster=int(c), puntos=int(len(idx)), pares=int(pares),
                          valores_distintos=int(valores.size), pares_con_empate=en_empate,
                          fraccion_pares_con_empate=round(en_empate / pares, 6)))
    # Global, como en validity_index sobre todo el conjunto
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    d = D[np.triu_indices(len(X), k=1)]
    valores, cuentas = np.unique(d, return_counts=True)
    glob = dict(puntos=int(len(X)), pares=int(d.size), valores_distintos=int(valores.size),
                pares_con_empate=int(cuentas[cuentas > 1].sum()))
    return pd.DataFrame(filas), glob


def dbcv_permutaciones(Xb, lab, etiqueta):
    vals = []
    for s in SEMILLAS_PERM:
        perm = np.random.default_rng(s).permutation(len(Xb))
        vals.append(float(hdbscan.validity.validity_index(Xb[perm], lab[perm])))
    return dict(etiqueta=etiqueta, valores=vals, media=float(np.mean(vals)), desv=float(np.std(vals)),
                minimo=float(np.min(vals)), maximo=float(np.max(vals)))


def paso_2b_ruido(X, lab):
    resultados = []
    resultados.append(dbcv_permutaciones(X, lab, 'sin ruido (referencia)'))
    for r in RUIDOS:
        ruido = np.random.default_rng(SEMILLA_RUIDO).normal(0.0, r, X.shape)
        Xn = X + ruido
        orden_original = float(hdbscan.validity.validity_index(Xn, lab))
        res = dbcv_permutaciones(Xn, lab, f'ruido {r:g}')
        res['orden_original'] = orden_original
        res['cambio_maximo_por_ruido_en_orden_original'] = float(
            abs(orden_original - float(hdbscan.validity.validity_index(X, lab))))
        resultados.append(res)
    return resultados


def paso_3_arí(X, lab, p):
    """Reajuste de HDBSCAN sobre X permutado; etiquetas devueltas al orden original y comparadas con lab."""
    filas = []
    for s in SEMILLAS_PERM:
        perm = np.random.default_rng(s).permutation(len(X))
        cl = discovery.fit_hdbscan(X[perm], p)
        vuelta = np.empty_like(cl.labels_)
        vuelta[perm] = cl.labels_
        filas.append(dict(semilla=s, relative_validity=round(float(cl.relative_validity_), 4),
                          clusters_reajustados=int(cl.labels_.max() + 1),
                          clusters_originales=int(lab.max() + 1),
                          ruido_reajustado=round(float(np.mean(vuelta < 0)), 4),
                          ruido_original=round(float(np.mean(lab < 0)), 4),
                          ARI_vs_original=round(float(adjusted_rand_score(lab, vuelta)), 4)))
    return pd.DataFrame(filas)


def main():
    X, lab, p = cargar_muestra()
    res = {}
    res['paso1_indices'] = paso_1_indices(X, lab)
    print('paso 1', res['paso1_indices'], flush=True)

    tabla_cl, glob = paso_2a_empates(X, lab)
    tabla_cl.to_csv(SAL / 'D2a_empates_por_cluster.csv', index=False)
    res['paso2a_empates'] = dict(global_=glob, por_cluster_csv='D2a_empates_por_cluster.csv')
    print(tabla_cl.to_string(index=False), glob, flush=True)

    r2b = paso_2b_ruido(X, lab)
    pd.DataFrame([{k: v_ for k, v_ in r.items() if k != 'valores'} for r in r2b]).to_csv(
        SAL / 'D2b_dbcv_ruido_resumen.csv', index=False)
    pd.DataFrame([dict(etiqueta=r['etiqueta'], permutacion=i, dbcv=x)
                  for r in r2b for i, x in enumerate(r['valores'])]).to_csv(
        SAL / 'D2b_dbcv_ruido_permutaciones.csv', index=False)
    res['paso2b_ruido'] = r2b
    for r in r2b:
        print(r['etiqueta'], 'media', round(r['media'], 5), 'desv', round(r['desv'], 5),
              'min', round(r['minimo'], 5), 'max', round(r['maximo'], 5), flush=True)

    t3 = paso_3_arí(X, lab, p)
    t3.to_csv(SAL / 'D3_ari_relative_validity_permutaciones.csv', index=False)
    res['paso3_ari'] = 'D3_ari_relative_validity_permutaciones.csv'
    print(t3.to_string(index=False), flush=True)

    (SAL / 'diagnostico_dbcv.json').write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))


if __name__ == '__main__':
    main()
