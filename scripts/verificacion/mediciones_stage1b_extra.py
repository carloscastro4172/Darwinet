"""Mediciones complementarias de la etapa 1b (no entrenan, no exportan). Escribe en results/stage1b_mediciones/."""
import json
import sys
from pathlib import Path

import hdbscan
import numpy as np
from sklearn.decomposition import PCA

RAIZ = Path('/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos')
sys.path.insert(0, str(RAIZ / 'src'))
sys.path.insert(0, str(RAIZ / 'scripts/verificacion'))
SAL = RAIZ / 'results/stage1b_mediciones'

import verificacion_stage1b_v2 as v  # noqa: E402
from galapagos_fewshot import discovery, split  # noqa: E402
from galapagos_fewshot.data import coastal_zone, load_scene, valid_mask  # noqa: E402


def dbcv_y_relativa_permutaciones():
    sc, refl, std, ref, bloque, cand = v.cargar()
    disc = np.load(v.REF / 'indices_reejecucion.npz')['disc']
    X = std(refl[disc]).astype(np.float64)
    p = discovery.HDBParams(**json.loads((v.OFICIAL / 'metrics.json').read_text())['discovery']['chosen'])
    cl = discovery.fit_hdbscan(X, p)
    lab = cl.labels_
    rv0 = float(cl.relative_validity_)
    dbcv0 = float(hdbscan.validity.validity_index(X, lab))
    dbcv_p, rv_p = [], []
    for s in range(10):
        perm = np.random.default_rng(100 + s).permutation(len(X))
        dbcv_p.append(float(hdbscan.validity.validity_index(X[perm], lab[perm])))
        rv_p.append(float(discovery.fit_hdbscan(X[perm], p).relative_validity_))
    out = dict(orden_original=dict(validity_index=dbcv0, relative_validity=rv0),
               permutaciones_semillas_100_109=dict(validity_index=dbcv_p, relative_validity=rv_p),
               resumen=dict(validity_media=float(np.mean(dbcv_p)), validity_desv=float(np.std(dbcv_p)),
                            relative_media=float(np.mean(rv_p)), relative_desv=float(np.std(rv_p))))
    (SAL / 'M2b_dbcv_relative_validity_permutaciones.json').write_text(json.dumps(out, indent=2))
    print(json.dumps(out['resumen'], indent=2), flush=True)


def bloques_6km():
    sc = load_scene(v.ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    out = {}
    part, bid = split.partition_map(sc.shape, sc.transform, 6000.0, v.SEMILLA)
    for pp, nom in ((0, 'entrenamiento'), (1, 'validacion'), (2, 'prueba')):
        out[nom] = int(len(np.unique(bid[zona & (part == pp)])))
    out['nota'] = 'bloques que tocan la zona costera de 300 m; semilla de la etapa 1 (v.SEMILLA)'
    (SAL / 'M5b_bloques_6km_sc.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(out, flush=True)


def pca_proxy():
    sc = load_scene(v.ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    rr, cc = np.nonzero(zona)
    Z = sc.refl[:, rr, cc].T.astype(np.float64)
    Z = (Z - Z.mean(0)) / Z.std(0)
    acum = np.cumsum(PCA().fit(Z).explained_variance_ratio_)
    out = dict(variables=6, varianza_acumulada=[round(float(a), 4) for a in acum],
               componentes_para_95pct=int(np.searchsorted(acum, 0.95) + 1),
               nota='proxy con 6 bandas de un compuesto local; no es el valor para 12 variables')
    (SAL / 'M5c_pca_proxy_6_bandas.json').write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(out, flush=True)


if __name__ == '__main__':
    for paso in (dbcv_y_relativa_permutaciones, bloques_6km, pca_proxy):
        print('==', paso.__name__, flush=True)
        paso()
