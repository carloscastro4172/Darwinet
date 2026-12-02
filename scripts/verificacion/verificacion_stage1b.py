"""Etapa 1b: verificación de la etapa 1 oficial. Solo lee results/stage1_sc y escribe en
results/stage1b_verificacion.

Uso:  python verificacion_stage1b.py        -> puntos 1-4, 5a, 5b y 6
      python verificacion_stage1b.py 20k   -> punto 5c (muestra de 20 000 píxeles)
WorldCover no entra en la búsqueda (5b, 5c): solo se usa de forma descriptiva en 1, 3 y 6.
"""
import json
import sys
import time
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from sklearn.neighbors import NearestNeighbors

from galapagos_fewshot import BANDS, CLASSES, discovery, mlp, split
from galapagos_fewshot.data import coastal_zone, load_scene, reference_labels, valid_mask

RAIZ = Path('/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos')
OFICIAL = RAIZ / 'results/stage1_sc'
SAL = RAIZ / 'results/stage1b_verificacion'
SAL.mkdir(parents=True, exist_ok=True)
TRAIN = split.TRAIN
SEMILLA, POP, GENS, MIN_CL = 0, 24, 15, 3
AGUA = 2
NOMBRE_CL = {-1: 'ruido'}

# Configuraciones de la tabla de sensibilidad (idénticas a scratchpad/sensibilidad_hdbscan.py)
CONFIGS = [
    ('oficial', 15, 15, 0.412, 'leaf'),
    ('leaf mcs5', 5, 5, 0.0, 'leaf'),
    ('leaf mcs10', 10, 10, 0.0, 'leaf'),
    ('leaf mcs30', 30, 15, 0.0, 'leaf'),
    ('eom mcs15', 15, 15, 0.0, 'eom'),
    ('eom mcs30', 30, 15, 0.0, 'eom'),
    ('eom mcs60', 60, 30, 0.0, 'eom'),
    ('eom mcs100', 100, 50, 0.0, 'eom'),
]


def cargar():
    sc = load_scene(RAIZ / 'data/interim/san_cristobal_landsat30.tif')
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    ref = reference_labels(sc, 0.9).ravel()
    part, bloque = split.partition_map(sc.shape, sc.transform, 1920.0, SEMILLA)
    fz, fp = zona.ravel(), part.ravel()
    cand = {p: np.flatnonzero(fz & (fp == p)) for p in (0, 1, 2)}
    refl = sc.refl.reshape(len(BANDS), -1).T
    std = mlp.Standardizer.fit(refl[cand[TRAIN]])
    return refl, std, ref, bloque.ravel(), cand


def composicion(idx, ref):
    r = ref[idx]
    fila = dict(n=len(idx))
    for c in (0, 1, 2):
        fila[f'{CLASSES[c]}_n'] = int((r == c).sum())
        fila[f'{CLASSES[c]}_pct'] = round(100 * float((r == c).mean()), 3)
    fila['mixto_o_sin_clase_n'] = int((r < 0).sum())
    return fila


def por_bloque(cand, bloque, ref, disc):
    tc = cand[TRAIN]
    c = pd.DataFrame({'bloque': bloque[tc], 'agua': ref[tc] == AGUA}).groupby('bloque').agg(
        n_candidatos=('agua', 'size'), agua_candidatos=('agua', 'sum'))
    d = pd.DataFrame({'bloque': bloque[disc], 'agua': ref[disc] == AGUA}).groupby('bloque').agg(
        n_muestra=('agua', 'size'), agua_muestra=('agua', 'sum'))
    t = c.join(d, how='left').fillna(0).astype(int).reset_index()
    t['agua_esperada_proporcional'] = (t.n_muestra * t.agua_candidatos / t.n_candidatos).round(3)
    return t


def resumen_grupo(det, nombre, m):
    d = det[m]
    agrup = d.probabilidad[d.cluster >= 0]
    return dict(grupo=nombre, n=len(d), n_ruido=int((d.cluster < 0).sum()),
                fraccion_ruido=round(float((d.cluster < 0).mean()), 3) if len(d) else np.nan,
                probabilidad_mediana_agrupados=round(float(agrup.median()), 3) if len(agrup) else np.nan,
                distancia_nucleo_p25=round(float(d.distancia_nucleo.quantile(.25)), 4),
                distancia_nucleo_mediana=round(float(d.distancia_nucleo.median()), 4),
                distancia_nucleo_p75=round(float(d.distancia_nucleo.quantile(.75)), 4),
                outlier_mediana=round(float(d.outlier.median()), 3))


def sensibilidad(X, y):
    filas = []
    for nombre, mcs, ms, eps, metodo in CONFIGS:
        p = discovery.HDBParams(mcs, min(ms, mcs), eps, metodo)
        lab = discovery.fit_hdbscan(X, p).labels_
        fila = dict(config=nombre, min_cluster_size=mcs, min_samples=min(ms, mcs), eps=eps, metodo=metodo,
                    n_clusters=int(lab.max() + 1), ruido=round(float(np.mean(lab < 0)), 4))
        for c in (0, 1, 2):
            m = y == c
            cub = int((lab[m] >= 0).sum())
            fila[f'{CLASSES[c]}_cubiertos'] = cub
            fila[f'{CLASSES[c]}_N'] = int(m.sum())
            fila[f'{CLASSES[c]}_cobertura'] = round(cub / m.sum(), 4) if m.sum() else np.nan
        filas.append(fila)
    return pd.DataFrame(filas)


def principal():
    refl, std, ref, bloque, cand = cargar()
    rng = np.random.default_rng(SEMILLA)
    disc = split.stratified_by_block(cand[TRAIN], bloque, 4000, rng)   # misma secuencia que run_stage1
    tr = rng.choice(cand[TRAIN], size=30000, replace=False)
    disc20 = split.stratified_by_block(cand[TRAIN], bloque, 20000, np.random.default_rng(SEMILLA))
    oficial = json.loads((OFICIAL / 'metrics.json').read_text())
    ch = oficial['discovery']['chosen']
    chosen = discovery.HDBParams(ch['min_cluster_size'], ch['min_samples'],
                                 ch['cluster_selection_epsilon'], ch['cluster_selection_method'])
    mapa = json.loads((OFICIAL / 'mapping.json').read_text())['mapping']
    res = {}

    # ---------- punto 1: composición de la muestra frente a candidatos ----------
    filas = [dict(conjunto=nombre, **composicion(idx, ref)) for nombre, idx in [
        ('candidatos_entrenamiento', cand[TRAIN]),
        ('muestra_descubrimiento_4000', disc),
        ('muestra_entrenamiento_30000', tr),
        ('muestra_descubrimiento_20000 (solo diagnostico de diseno)', disc20)]]
    comp = pd.DataFrame(filas)
    p_cand = comp.loc[0, f'{CLASSES[AGUA]}_pct'] / 100
    comp['agua_esperada_si_proporcional'] = (comp.n * p_cand).round(2)
    comp['agua_observada_entre_esperada'] = (comp[f'{CLASSES[AGUA]}_n'] / comp.agua_esperada_si_proporcional).round(2)
    comp.to_csv(SAL / '1_composicion_muestras.csv', index=False)
    print(comp.to_string(index=False), flush=True)

    bl = por_bloque(cand, bloque, ref, disc)
    bl.to_csv(SAL / '1_muestreo_por_bloque.csv', index=False)
    con_agua = bl[bl.agua_candidatos > 0]
    res['punto1'] = dict(
        bloques_entrenamiento=int(len(bl)), bloques_con_agua=int(len(con_agua)),
        agua_muestra_en_bloques_con_agua=int(con_agua.agua_muestra.sum()),
        agua_muestra_total=int(comp.loc[1, f'{CLASSES[AGUA]}_n']),
        agua_esperada_proporcional_descubrimiento=round(float(bl.agua_esperada_proporcional.sum()), 2),
        agua_pct_candidatos=round(float(p_cand * 100), 4))

    # ---------- punto 2: hiperparámetros oficiales ----------
    fijados = dict(min_cluster_size=chosen.min_cluster_size, min_samples=chosen.min_samples,
                   cluster_selection_epsilon=chosen.cluster_selection_epsilon,
                   cluster_selection_method=chosen.cluster_selection_method,
                   gen_min_span_tree=True, core_dist_n_jobs=1,
                   prediction_data='True solo en el ajuste final (False en las evaluaciones NSGA-II)')
    filas = [dict(parametro=k, valor=fijados.get(k, v),
                  origen='fijado o elegido por NSGA-II' if k in fijados else 'defecto de hdbscan')
             for k, v in hdbscan.HDBSCAN().get_params().items()]
    filas += [dict(parametro='nsga2_pop_size', valor=POP, origen='run_stage1 (--pop)'),
              dict(parametro='nsga2_n_gen', valor=GENS, origen='run_stage1 (--gens)'),
              dict(parametro='nsga2_seed', valor=SEMILLA, origen='run_stage1 (--seed)'),
              dict(parametro='min_clusters', valor=MIN_CL, origen='run_stage1 (--min-clusters)'),
              dict(parametro='espacio_mcs', valor='15-400', origen='discovery.SearchSpace'),
              dict(parametro='espacio_min_samples', valor='1-60 (acotado a min_cluster_size)', origen='discovery.SearchSpace'),
              dict(parametro='espacio_eps', valor='0-0.5', origen='discovery.SearchSpace'),
              dict(parametro='muestra_descubrimiento', valor=4000, origen='run_stage1 (--n-discovery)')]
    pd.DataFrame(filas).to_csv(SAL / '2_hiperparametros_oficiales.csv', index=False)

    # Reproducción de la etapa 1 oficial
    X = std(refl[disc])
    clus = discovery.fit_hdbscan(X, chosen, prediction_data=True)
    lab = clus.labels_
    res['reproduccion_descubrimiento'] = dict(
        clusters=int(lab.max() + 1), oficial_clusters=oficial['discovery']['n_clusters'],
        ruido=round(float(np.mean(lab < 0)), 5), oficial_ruido=round(oficial['discovery']['noise_fraction'], 5))
    Xtr = std(refl[tr])
    lab_tr, _ = hdbscan.approximate_predict(clus, Xtr)
    kept = lab_tr >= 0
    agua_tr = ref[tr] == AGUA
    res['entrenamiento'] = dict(
        n=int(len(tr)), agua=int(agua_tr.sum()), agua_pct=round(100 * float(agua_tr.mean()), 4),
        kept_lab_ge_0=int(kept.sum()), oficial_train_used=oficial['pixels']['train_used'],
        agua_en_kept=int((agua_tr & kept).sum()))
    pd.DataFrame(dict(cluster=range(int(lab.max() + 1)),
                      n_train_asignados=[int(np.sum(lab_tr == c)) for c in range(int(lab.max() + 1))])
                 ).to_csv(SAL / '2_reproduccion_entrenamiento.csv', index=False)

    # ---------- punto 3: destino de los píxeles de agua en la muestra de descubrimiento ----------
    core = NearestNeighbors(n_neighbors=chosen.min_samples).fit(X).kneighbors(X)[0][:, -1]
    det = pd.DataFrame(dict(bloque=bloque[disc], clase_ref=ref[disc], cluster=lab,
                            probabilidad=clus.probabilities_, outlier=clus.outlier_scores_,
                            distancia_nucleo=core))
    det['destino'] = [NOMBRE_CL[-1] if c < 0 else f'cluster {c} -> {CLASSES[mapa[c]]}' for c in lab]
    det[det.clase_ref == AGUA].to_csv(SAL / '3_agua_muestra_descubrimiento.csv', index_label='indice_muestra')
    agua = det.clase_ref == AGUA
    pd.DataFrame([
        resumen_grupo(det, 'agua', agua),
        resumen_grupo(det, 'resto (no agua)', ~agua),
        resumen_grupo(det, 'agua en ruido', agua & (det.cluster < 0)),
        resumen_grupo(det, 'resto en ruido', ~agua & (det.cluster < 0)),
    ]).to_csv(SAL / '3_agua_frente_resto.csv', index=False)
    res['punto3_destino_agua'] = det[agua].destino.value_counts().to_dict()

    # ---------- punto 4: frente de Pareto oficial ----------
    ev = pd.read_csv(OFICIAL / 'nsga2_evaluations.csv')
    f = ev[ev.feasible]
    F = np.c_[-f.dbcv_rel.values, f.noise.values]
    recalc = discovery.pareto_mask(F)
    frente = f[f.pareto.values]
    vistos = f.duplicated(['noise', 'dbcv_rel'], keep=False)
    res['punto4'] = dict(
        evaluaciones=len(ev), factibles=len(f), no_factibles=int((~ev.feasible).sum()),
        no_dominadas_archivo=int(ev.pareto.sum()), no_dominadas_recalculadas=int(recalc.sum()),
        coincide_con_archivo=bool(np.array_equal(recalc, f.pareto.values)),
        puntos_unicos_en_frente=int(frente[['noise', 'dbcv_rel']].drop_duplicates().shape[0]),
        pares_empatados_en_frente=int(frente.duplicated(['noise', 'dbcv_rel'], keep=False).sum()),
        pares_empatados_en_factibles=int(vistos.sum()),
        codo_elegido=ev[ev.chosen][['min_cluster_size', 'min_samples', 'cluster_selection_epsilon',
                                    'cluster_selection_method', 'noise', 'dbcv_rel']].to_dict('records'))
    frente.sort_values('noise')[['min_cluster_size', 'min_samples', 'cluster_selection_epsilon',
                                 'cluster_selection_method', 'n_clusters', 'noise', 'dbcv_rel', 'chosen']
                                ].to_csv(SAL / '4_frente_pareto_oficial.csv', index=False)

    # ---------- punto 5a: DBCV completo sobre la muestra de 4000 ----------
    m = lab >= 0
    completo = float(hdbscan.validity.validity_index(X[m].astype(np.float64), lab[m]))
    res['punto5a'] = dict(
        relative_validity_aproximado=round(float(clus.relative_validity_), 4),
        dbcv_completo_sin_ruido=round(completo, 4),
        dbcv_exacto_submuestra_3000=round(discovery.exact_dbcv(X, lab, 3000, SEMILLA), 4),
        oficial_dbcv_rel=round(oficial['discovery']['dbcv_rel'], 4),
        oficial_dbcv_exacto_submuestra=round(oficial['discovery']['dbcv_exact_subsample'], 4))
    pd.DataFrame([dict(medida=k, valor=v) for k, v in res['punto5a'].items()]).to_csv(
        SAL / '5a_dbcv_comparacion.csv', index=False)

    # ---------- punto 5b: NSGA-II con varias semillas (misma muestra) ----------
    filas = []
    for s in range(5):
        try:
            ev_s, ch_s = discovery.run_nsga2(X, POP, GENS, s, min_clusters=MIN_CL)
        except RuntimeError:
            prob = discovery.HDBSCANProblem(X, discovery.SearchSpace(), MIN_CL)
            minimize(prob, NSGA2(pop_size=POP), ("n_gen", GENS), seed=s, verbose=False)
            d = pd.DataFrame(prob.log)
            filas.append(dict(semilla=s, estado='sin ajuste factible (ninguno con >=3 clusters)',
                              n_evaluaciones=len(d), n_factibles=0, max_clusters=int(d.n_clusters.max())))
            print(filas[-1], flush=True)
            continue
        cl_s = discovery.fit_hdbscan(X, ch_s)
        l_s = cl_s.labels_
        ms = l_s >= 0
        filas.append(dict(
            semilla=s, estado='ok', n_evaluaciones=len(ev_s),
            n_no_dominadas=int(ev_s.pareto.sum()), n_factibles=int(ev_s.feasible.sum()),
            mcs=ch_s.min_cluster_size, ms=ch_s.min_samples, eps=ch_s.cluster_selection_epsilon,
            metodo=ch_s.cluster_selection_method, n_clusters=int(l_s.max() + 1),
            ruido=round(float(np.mean(l_s < 0)), 4), dbcv_relativo=round(float(cl_s.relative_validity_), 4),
            dbcv_completo_sin_ruido=round(float(hdbscan.validity.validity_index(
                X[ms].astype(np.float64), l_s[ms])), 4)))
        print(filas[-1], flush=True)
    pd.DataFrame(filas).to_csv(SAL / '5b_robustez_semillas_4000.csv', index=False)

    # ---------- punto 6: contingencia cluster x WorldCover (descriptiva) y sensibilidad con conteos ----------
    r_disc = ref[disc]
    filas = []
    for c in sorted(set(lab.tolist())):
        mm = lab == c
        r = r_disc[mm]
        pura = r[r >= 0]
        cnt = [int((pura == k).sum()) for k in (0, 1, 2)]
        filas.append(dict(
            grupo='ruido' if c < 0 else f'cluster {c}',
            clase_asignada_oficial='-' if c < 0 else CLASSES[mapa[c]],
            n_total=int(mm.sum()), **{f'n_{CLASSES[k]}': cnt[k] for k in (0, 1, 2)},
            n_mixto_o_sin_clase=int((r < 0).sum()),
            pureza=round(max(cnt) / len(pura), 3) if len(pura) else np.nan,
            clase_dominante=CLASSES[int(np.argmax(cnt))] if len(pura) else '-'))
    pd.DataFrame(filas).to_csv(SAL / '6_contingencia_cluster_worldcover.csv', index=False)
    sens = sensibilidad(X, r_disc)
    sens.to_csv(SAL / '6_sensibilidad_con_conteos.csv', index=False)
    oficial_cob = pd.read_csv(RAIZ / 'results/stage1b_exploracion/sensibilidad_hdbscan.csv')
    res['punto6_sensibilidad_coincide_con_csv_previo'] = bool(np.allclose(
        sens[[f'{CLASSES[c]}_cobertura' for c in (0, 1, 2)]].fillna(-1).values,
        oficial_cob[[f'cobertura_{n}' for n in ('suelo_roca', 'vegetacion', 'agua')]].fillna(-1).values,
        atol=1e-3))

    (SAL / 'resumen_principal.json').write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float))
    print(json.dumps(res, indent=2, ensure_ascii=False, default=float), flush=True)


def robustez_20k():
    refl, std, ref, bloque, cand = cargar()
    disc = split.stratified_by_block(cand[TRAIN], bloque, 20000, np.random.default_rng(SEMILLA))
    X = std(refl[disc])
    t0 = time.perf_counter()
    ev, ch = discovery.run_nsga2(X, POP, GENS, SEMILLA, min_clusters=MIN_CL)
    seg = time.perf_counter() - t0
    cl = discovery.fit_hdbscan(X, ch)
    fila = dict(muestra=len(disc), semilla=SEMILLA, n_no_dominadas=int(ev.pareto.sum()),
                n_evaluaciones=len(ev), mcs=ch.min_cluster_size, ms=ch.min_samples,
                eps=ch.cluster_selection_epsilon, metodo=ch.cluster_selection_method,
                n_clusters=int(cl.labels_.max() + 1), ruido=round(float(np.mean(cl.labels_ < 0)), 4),
                dbcv_relativo=round(float(cl.relative_validity_), 4),
                dbcv_exacto_submuestra_3000=round(discovery.exact_dbcv(X, cl.labels_, 3000, SEMILLA), 4),
                segundos_nsga2=round(seg, 1))
    pd.DataFrame([fila]).to_csv(SAL / '5c_robustez_20000.csv', index=False)
    print(fila, flush=True)


if __name__ == '__main__':
    robustez_20k() if sys.argv[1:] == ['20k'] else principal()
