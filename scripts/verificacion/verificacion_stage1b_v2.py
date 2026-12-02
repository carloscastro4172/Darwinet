"""Etapa 1b, segunda versión: reproducción, DBCV corregido, robustez por muestra y tablas WorldCover.

Modos:
  python scripts/verificacion/verificacion_stage1b_v2.py principal  -> puerta, puntos 2, 3, 4, 5b y 6 (4 000)
  python scripts/verificacion/verificacion_stage1b_v2.py 20k        -> punto 5c (20 000), exploratorio

Lee results/stage1_sc (solo lectura). Escribe en results/stage1b_verificacion/ y en
results/stage1b_reproduccion/ (re-ejecución de src/run_stage1.py sin cambios, mismos argumentos).
Nunca escribe en results/stage1_sc/ ni modifica src/.

CRITERIO DE REPRODUCCIÓN (puerta). Si una comprobación falla, el script termina con código 1
y no ejecuta los pasos siguientes. La re-ejecución sin cambios de run_stage1.py se considera igual
a la etapa 1 oficial si, y solo si:
  a) SHA-256 de los índices de descubrimiento (4 000) reconstruidos con semilla 0 = SHA-256 de los
     usados en la re-ejecución (y lo mismo para entrenamiento y validación);
  b) configuración HDBSCAN elegida idéntica (min_cluster_size, min_samples, eps, método);
  c) número de clústeres idéntico;
  d) fracción de ruido idéntica;
  e) |DBCV_rel(re-ejecución) - DBCV_rel(oficial)| <= 1e-6;
  f) NSGA-II con registro por generación reproduce la tabla de evaluaciones oficial (mismo número
     de filas, objetivos a 1e-6, mismo número de no dominadas y misma configuración elegida);
  g) tamaños de descubrimiento, entrenamiento, validación y prueba iguales a metrics.json.
Limitación: la etapa 1 oficial no guardó sus índices, así que el SHA-256 no se compara con los
índices oficiales directamente. Las comprobaciones (a)-(g) son la evidencia de que la re-ejecución
coincide con la oficial.
"""
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.callback import Callback
from pymoo.optimize import minimize
from sklearn.metrics import adjusted_rand_score

RAIZ = Path('/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos')
sys.path.insert(0, str(RAIZ / 'src'))

from galapagos_fewshot import BANDS, CLASSES, discovery, mlp, split  # noqa: E402
from galapagos_fewshot.data import coastal_zone, load_scene, reference_labels, valid_mask  # noqa: E402

OFICIAL = RAIZ / 'results/stage1_sc'
REF = RAIZ / 'results/stage1b_reproduccion'
SAL = RAIZ / 'results/stage1b_verificacion'
ESCENA = RAIZ / 'data/interim/san_cristobal_landsat30.tif'
TRAIN, VAL = split.TRAIN, split.VAL
POP, GENS, MIN_CL, SEMILLA = 24, 15, 3, 0
N_DESC, N_TR, N_VA = 4000, 30000, 10000
AGUA = 2

# Configuraciones de sensibilidad (idénticas a scratchpad/sensibilidad_hdbscan.py)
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

# Leyenda de WorldCover v200 (nombres oficiales en inglés) y agrupación de la escena
LEYENDA = {0: 'no_data', 10: 'tree_cover', 20: 'shrubland', 30: 'grassland', 40: 'cropland',
           50: 'built_up', 60: 'bare_sparse_vegetation', 70: 'snow_ice', 80: 'permanent_water',
           90: 'herbaceous_wetland', 95: 'mangroves', 100: 'moss_lichen'}


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.int64)).tobytes()).hexdigest()


def sha_archivo(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()


def dbcv(X, labels):
    """validity_index con etiquetas completas (-1 = ruido). d = X.shape[1] por defecto (6 bandas)."""
    return float(hdbscan.validity.validity_index(np.asarray(X, dtype=np.float64), np.asarray(labels)))


def cargar():
    sc = load_scene(ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    ref = reference_labels(sc, 0.9).ravel()
    part, bloque = split.partition_map(sc.shape, sc.transform, 1920.0, SEMILLA)
    fz, fp = zona.ravel(), part.ravel()
    cand = {p: np.flatnonzero(fz & (fp == p)) for p in (0, 1, 2)}
    refl = sc.refl.reshape(len(BANDS), -1).T
    std = mlp.Standardizer.fit(refl[cand[TRAIN]])
    return sc, refl, std, ref, bloque.ravel(), cand


def muestras_oficiales(cand, bloque):
    """Reconstrucción de la secuencia del run_stage1 oficial (semilla 0)."""
    rng = np.random.default_rng(SEMILLA)
    disc = split.stratified_by_block(cand[TRAIN], bloque, N_DESC, rng)
    tr = rng.choice(cand[TRAIN], size=min(N_TR, cand[TRAIN].size), replace=False)
    va = rng.choice(cand[VAL], size=min(N_VA, cand[VAL].size), replace=False)
    return disc, tr, va


class _RecGen:
    def __init__(self, generador, registro):
        self.g, self.registro = generador, registro

    def choice(self, *a, **k):
        salida = self.g.choice(*a, **k)
        self.registro.append(salida)
        return salida

    def permutation(self, *a, **k):
        return self.g.permutation(*a, **k)

    def __getattr__(self, nombre):
        # Cualquier otro método (p. ej. random en split._block_uniform) va al generador real.
        return getattr(self.g, nombre)


def referencia():
    """Re-ejecuta src/run_stage1.py sin cambios y guarda los índices que usa."""
    import run_stage1
    registro, disc_reg = [], []
    rng_orig, strat_orig = np.random.default_rng, split.stratified_by_block

    def rng_nuevo(seed=None):
        # Solo el generador creado por run_stage1 (no el de discovery.exact_dbcv ni el de split).
        generador = rng_orig(seed)
        if sys._getframe(1).f_globals.get('__name__') == 'run_stage1':
            return _RecGen(generador, registro)
        return generador

    def strat_nuevo(*a, **k):
        salida = strat_orig(*a, **k)
        disc_reg.append(salida)
        return salida

    np.random.default_rng, split.stratified_by_block = rng_nuevo, strat_nuevo
    sys.argv = ['run_stage1.py', '--scene', str(ESCENA), '--out', str(REF)]
    try:
        run_stage1.main()
    finally:
        np.random.default_rng, split.stratified_by_block = rng_orig, strat_orig
    np.savez(REF / 'indices_reejecucion.npz', disc=disc_reg[0], tr=registro[0], va=registro[1])


def nsga_con_registro(X, seed, carpeta=None):
    """Mismo procedimiento que discovery.run_nsga2, con registro por generación."""
    log = logging.getLogger('nsga')
    problem = discovery.HDBSCANProblem(X, discovery.SearchSpace(), MIN_CL)

    class Registro(Callback):
        def notify(self, algorithm):
            df_gen = pd.DataFrame(problem.log)
            log.info('generacion %d: evaluaciones %d, factibles %d',
                     algorithm.n_gen, len(df_gen), int(df_gen.feasible.sum()) if len(df_gen) else 0)
            if carpeta is not None:
                df_gen.to_csv(carpeta / f'generacion_{algorithm.n_gen:02d}.csv', index=False)

    minimize(problem, NSGA2(pop_size=POP), ('n_gen', GENS), seed=seed, verbose=False, callback=Registro())
    df = pd.DataFrame(problem.log)
    feas = df[df.feasible].copy()
    if feas.empty:
        return df, None
    F = np.c_[-feas.dbcv_rel.values, feas.noise.values]
    pm = discovery.pareto_mask(F)
    df['pareto'] = False
    df.loc[feas.index[pm], 'pareto'] = True
    frente = feas[pm]
    k = discovery.knee_point(np.c_[-frente.dbcv_rel.values, frente.noise.values])
    df['chosen'] = False
    df.loc[frente.index[k], 'chosen'] = True
    fila = frente.iloc[k]
    chosen = discovery.HDBParams(int(fila.min_cluster_size), int(fila.min_samples),
                                 float(fila.cluster_selection_epsilon), str(fila.cluster_selection_method))
    return df, chosen


def puerta(refl, std, cand, bloque):
    rep = json.loads((REF / 'metrics.json').read_text())
    ofi = json.loads((OFICIAL / 'metrics.json').read_text())
    evo = pd.read_csv(OFICIAL / 'nsga2_evaluations.csv')
    re_ = np.load(REF / 'indices_reejecucion.npz')
    disc, tr, va = muestras_oficiales(cand, bloque)
    X = std(refl[disc])
    df, chosen = nsga_con_registro(X, SEMILLA)
    ch_ofi = ofi['discovery']['chosen']
    ch_rep = rep['discovery']['chosen']
    pares = ['min_cluster_size', 'min_samples']
    comprobaciones = {
        'a_hash_descubrimiento': sha(disc) == sha(re_['disc']),
        'a_hash_entrenamiento': sha(tr) == sha(re_['tr']),
        'a_hash_validacion': sha(va) == sha(re_['va']),
        'b_configuracion_igual': ch_rep == ch_ofi,
        'c_clusteres_iguales': rep['discovery']['n_clusters'] == ofi['discovery']['n_clusters'],
        'd_ruido_igual': rep['discovery']['noise_fraction'] == ofi['discovery']['noise_fraction'],
        'e_dbcv_tolerancia_1e-6': abs(rep['discovery']['dbcv_rel'] - ofi['discovery']['dbcv_rel']) <= 1e-6,
        'f_tabla_evaluaciones_igual': (len(df) == len(evo)
                                       and np.allclose(df[['noise', 'dbcv_rel']].values,
                                                       evo[['noise', 'dbcv_rel']].values, atol=1e-6, rtol=0)
                                       and bool((df[pares].values == evo[pares].values).all())),
        'f_frente_y_elegida_iguales': (chosen is not None and int(df.pareto.sum()) == int(evo.pareto.sum())
                                       and chosen == discovery.HDBParams(**{k: ch_ofi[k] for k in ch_ofi})),
        'g_tamanos_iguales': (all(rep['pixels'][k] == ofi['pixels'][k]
                                  for k in ('discovery', 'train_used', 'val_used', 'test'))
                              and rep['pixels']['zone_by_partition'] == ofi['pixels']['zone_by_partition']),
    }
    salida = dict(comprobaciones=comprobaciones, superada=all(comprobaciones.values()),
                  hash_vs_oficial='no verificable: la etapa 1 oficial no guardó sus índices',
                  sha_descubrimiento=sha(disc), sha_entrenamiento=sha(tr), sha_validacion=sha(va))
    (SAL / '0_puerta_reproduccion.json').write_text(json.dumps(salida, indent=2, ensure_ascii=False))
    print('PUERTA', 'SUPERADA' if salida['superada'] else 'NO SUPERADA', comprobaciones, flush=True)
    if not salida['superada']:
        sys.exit(1)


def revision_dbcv(X, lab):
    """Compara las formas de calcular DBCV y explica la diferencia (puntos 2)."""
    n, m = len(lab), lab >= 0
    completo_ruido = dbcv(X, lab)
    completo_sin_ruido = dbcv(X[m], lab[m])
    idx = np.random.default_rng(0).choice(n, size=min(3000, n), replace=False)   # mismo sorteo que exact_dbcv
    sub_ruido = dbcv(X[idx], lab[idx])
    sub_sin_ruido = discovery.exact_dbcv(X, lab, 3000, 0)                       # forma usada en la etapa 1
    _, por_cl = hdbscan.validity.validity_index(np.asarray(X, dtype=np.float64), lab, per_cluster_scores=True)
    _, por_cl_sub = hdbscan.validity.validity_index(np.asarray(X[idx], dtype=np.float64), lab[idx],
                                                    per_cluster_scores=True)
    filas_cl = []
    for c in sorted(set(lab[m].tolist())):
        filas_cl.append(dict(cluster=c, n_completo=int(np.sum(lab == c)), validez_completo=round(float(por_cl[c]), 4),
                             n_submuestra=int(np.sum(lab[idx] == c)),
                             validez_submuestra=round(float(por_cl_sub[c]), 4) if np.sum(lab[idx] == c) else np.nan))
    pd.DataFrame(filas_cl).to_csv(SAL / '2_dbcv_por_cluster.csv', index=False)
    curva = []
    for tam in (1000, 2000, 3000, 4000):
        valores = []
        for s in range(5):
            ii = np.random.default_rng(100 + s).choice(n, size=tam, replace=False)
            if len(np.unique(lab[ii][lab[ii] >= 0])) >= 2:
                valores.append(dbcv(X[ii], lab[ii]))
        curva.append(dict(tamano=tam, repeticiones=len(valores), media=round(float(np.mean(valores)), 4),
                          desv=round(float(np.std(valores)), 4), minimo=round(float(np.min(valores)), 4),
                          maximo=round(float(np.max(valores)), 4)))
    pd.DataFrame(curva).to_csv(SAL / '2_dbcv_curva_tamano.csv', index=False)
    comparacion = [
        dict(medida='completo, ruido incluido en n (forma correcta segun validity_index)', valor=completo_ruido,
             puntos_usados=n),
        dict(medida='completo, ruido eliminado antes de llamar (forma anterior, incorrecta)',
             valor=completo_sin_ruido, puntos_usados=int(m.sum())),
        dict(medida='submuestra 3000, ruido incluido en n (corregida)', valor=sub_ruido,
             puntos_usados=int(len(idx))),
        dict(medida='submuestra 3000, ruido eliminado (exact_dbcv, forma anterior)', valor=sub_sin_ruido,
             puntos_usados=int(np.sum(lab[idx] >= 0))),
        dict(medida='relative_validity_ de HDBSCAN (aproximación)', valor=None, puntos_usados=n),
    ]
    pd.DataFrame(comparacion).to_csv(SAL / '2_dbcv_revision.csv', index=False)
    return dict(completo_ruido_incluido=completo_ruido, completo_sin_ruido=completo_sin_ruido,
                submuestra_ruido_incluido=sub_ruido, submuestra_sin_ruido=sub_sin_ruido,
                factor_ponderacion_ok=bool(np.isclose(completo_ruido, completo_sin_ruido * m.sum() / n,
                                                      rtol=1e-6, atol=1e-9)),
                puntos_submuestra_agrupados=int(np.sum(lab[idx] >= 0)), curva=curva)


def sensibilidad(X, y):
    filas = []
    for nombre, mcs, ms, eps, metodo in CONFIGS:
        p = discovery.HDBParams(mcs, min(ms, mcs), eps, metodo)
        lab = discovery.fit_hdbscan(X, p).labels_
        fila = dict(config=nombre, n_clusters=int(lab.max() + 1), ruido=round(float(np.mean(lab < 0)), 4))
        for c in (0, 1, 2):
            m = y == c
            fila[f'{CLASSES[c]}_N'] = int(m.sum())
            fila[f'{CLASSES[c]}_cobertura'] = round(float((lab[m] >= 0).mean()), 4) if m.sum() else np.nan
        filas.append(fila)
    return pd.DataFrame(filas)


def chequeo_sensibilidad(X, y):
    """Punto 3: recalcula la sensibilidad y la compara con el CSV que alimenta la figura."""
    nuevo = sensibilidad(X, y)
    csv = pd.read_csv(RAIZ / 'results/stage1b_exploracion/sensibilidad_hdbscan.csv')
    nombres = {'soil_rock': 'suelo_roca', 'vegetation': 'vegetacion', 'water': 'agua'}
    filas = []
    for _, r in nuevo.iterrows():
        o = csv[csv.config == r.config].iloc[0]
        fila = dict(config=r.config, clusters_iguales=int(o.n_clusters) == int(r.n_clusters),
                    ruido_igual=abs(float(o.ruido) - float(r.ruido)) < 1e-4)
        for c in ('soil_rock', 'vegetation', 'water'):
            fila[f'N_{c}_igual'] = int(o[f'n_{nombres[c]}']) == int(r[f'{c}_N'])
            fila[f'cobertura_{c}_igual'] = abs(float(o[f'cobertura_{nombres[c]}']) - float(r[f'{c}_cobertura'])) < 1e-4
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SAL / '3_sensibilidad_chequeo.csv', index=False)
    columnas = [c for c in tabla.columns if c != 'config']
    return dict(todas_iguales=bool(tabla[columnas].values.all()), figura_cambia=not bool(tabla[columnas].values.all()))


def ari_frente(X):
    """Punto 4: ¿producen las configuraciones del frente la misma partición? ARI sobre la muestra de 4 000."""
    ev = pd.read_csv(OFICIAL / 'nsga2_evaluations.csv')
    fr = ev[ev.feasible & ev.pareto].reset_index(drop=True)
    etiquetas = []
    for r in fr.itertuples():
        p = discovery.HDBParams(int(r.min_cluster_size), int(r.min_samples),
                                float(r.cluster_selection_epsilon), str(r.cluster_selection_method))
        etiquetas.append(discovery.fit_hdbscan(X, p).labels_)
    k = len(fr)
    M = np.array([[adjusted_rand_score(etiquetas[i], etiquetas[j]) for j in range(k)] for i in range(k)])
    Mc = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            ambos = (etiquetas[i] >= 0) & (etiquetas[j] >= 0)
            if ambos.sum() > 1:
                Mc[i, j] = adjusted_rand_score(etiquetas[i][ambos], etiquetas[j][ambos])
    grupo = fr.groupby(['noise', 'dbcv_rel']).ngroup().values
    particion = np.full(k, -1)
    n_part = 0
    for i in range(k):
        if particion[i] < 0:
            particion[(np.isclose(M[i], 1.0)) & (particion < 0)] = n_part
            n_part += 1
    pd.DataFrame(M).to_csv(SAL / '4_ari_matriz.csv', index=False)
    fr.assign(grupo_objetivo=grupo, particion=particion)[
        ['min_cluster_size', 'min_samples', 'cluster_selection_epsilon', 'cluster_selection_method',
         'n_clusters', 'noise', 'dbcv_rel', 'chosen', 'grupo_objetivo', 'particion']
    ].to_csv(SAL / '4_frente_con_particion.csv', index=False)
    dentro = [M[np.ix_(grupo == g, grupo == g)].min() for g in np.unique(grupo)]
    dentro_c = [np.nanmin(Mc[np.ix_(grupo == g, grupo == g)]) for g in np.unique(grupo)]
    entre = M[grupo[:, None] != grupo[None, :]]
    return dict(filas_frente=k, grupos_objetivo=int(len(np.unique(grupo))),
                tamanos_grupos=[int(np.sum(grupo == g)) for g in np.unique(grupo)],
                particiones_distintas=int(n_part), ari_minimo_dentro_grupo=[round(float(v), 4) for v in dentro],
                ari_minimo_dentro_grupo_sin_ruido=[round(float(v), 4) for v in dentro_c],
                ari_maximo_entre_grupos=round(float(entre.max()), 4) if entre.size else None)


def contingencia_3(lab, ref_sub):
    filas = []
    for c in sorted(set(lab.tolist())):
        mm = lab == c
        r = ref_sub[mm]
        pura = r[r >= 0]
        cnt = [int((pura == k).sum()) for k in (0, 1, 2)]
        filas.append(dict(grupo='ruido' if c < 0 else f'cluster {c}', n_total=int(mm.sum()),
                          **{f'n_{CLASSES[k]}': cnt[k] for k in (0, 1, 2)},
                          n_mixto_o_sin_clase=int((r < 0).sum()),
                          pureza=round(max(cnt) / len(pura), 3) if len(pura) else np.nan,
                          clase_dominante=CLASSES[int(np.argmax(cnt))] if len(pura) else '-'))
    return pd.DataFrame(filas)


def legenda_worldcover(sc, idx):
    """Clase original de WorldCover v200 por píxel de 30 m (fracciones de las 12 clases), vía GEE.
    Replica la rejilla de exportar_gee.construir_imagen: 10 m alineado, media, 30 m."""
    import ee
    from pyproj import Transformer
    from darwinet.inventario_gee import inicializar
    inicializar()
    t = sc.transform
    crs = sc.crs.to_string()
    tr10 = [t.a / 3, 0, t.c, 0, t.e / 3, t.f]
    claves = sorted(LEYENDA)
    wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map').unmask(0)
    imagen = ee.Image.cat([wc.eq(k).rename(f'k{k}') for k in claves])
    fracciones = (imagen.reproject(crs=crs, crsTransform=tr10)
                  .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=1024)
                  .reproject(crs=crs, crsTransform=[t.a, 0, t.c, 0, t.e, t.f]))
    filas, cols = np.unravel_index(idx, sc.shape)
    x = t.c + (cols + 0.5) * t.a
    y = t.f + (filas + 0.5) * t.e
    lon, lat = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform(x, y)
    salida = []
    for ini in range(0, len(idx), 5000):
        fin = min(ini + 5000, len(idx))
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(lon[i]), float(lat[i])]), {'i': int(i)})
                                   for i in range(ini, fin)])
        resp = fracciones.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=30, crs=crs).getInfo()
        salida += [f['properties'] for f in resp['features']]
    salida.sort(key=lambda p: p['i'])
    # reduceResolution(mean) sobre máscaras 0/1 da fracciones en [0, 1]; no dividir entre 100.
    return np.array([[p[f'k{k}'] for k in claves] for p in salida], dtype=float), claves


def chequeo_macro(M, claves, sc, idx):
    """Las fracciones de GEE agrupadas deben coincidir con las de la escena (tolerancia de 1 %)."""
    col = {k: i for i, k in enumerate(claves)}
    gee = np.c_[M[:, col[60]], M[:, [col[k] for k in (10, 20, 30, 40, 95)]].sum(1), M[:, col[80]]]
    esc = sc.frac.reshape(3, -1)[:, idx].T
    dif = np.nanmax(np.abs(gee - esc), axis=1)
    return dict(dif_max=round(float(np.nanmax(dif)), 4), fraccion_mayor_1pct=round(float(np.mean(dif > 0.011)), 4),
                coincide=bool(np.nanmax(dif) <= 0.011))


def contingencia_legenda(M, claves, lab):
    dom = M.argmax(1)
    mx = M.max(1)
    filas = []
    for c in sorted(set(lab.tolist())):
        mm = lab == c
        cnt = np.bincount(dom[mm], minlength=len(claves))
        filas.append(dict(grupo='ruido' if c < 0 else f'cluster {c}', n_total=int(mm.sum()),
                          **{LEYENDA[k]: int(cnt[i]) for i, k in enumerate(claves)},
                          n_mixto_max_menor_0_9=int((mx[mm] < 0.9).sum()),
                          pureza=round(float(cnt.max()) / float(mm.sum()), 3),
                          clase_dominante=LEYENDA[claves[int(np.argmax(cnt))]]))
    return pd.DataFrame(filas)


def robustez_muestra(refl, std, cand, bloque, tr_ref, va_ref):
    """Punto 5b: cambia la muestra de descubrimiento; semilla NSGA fija; tr/va fijos (no se vuelven a sortear)."""
    h_tr, h_va = sha(tr_ref), sha(va_ref)
    disc_ref = np.load(REF / 'indices_reejecucion.npz')['disc']
    filas = []
    for s in range(5):
        disc_s = split.stratified_by_block(cand[TRAIN], bloque, N_DESC, np.random.default_rng(s))
        X = std(refl[disc_s])
        df, ch = nsga_con_registro(X, SEMILLA)
        fila = dict(semilla_muestra=s, sha_muestra=sha(disc_s), solape_con_oficial=round(
            len(np.intersect1d(disc_s, disc_ref)) / N_DESC, 4), semilla_nsga=SEMILLA,
            sha_entrenamiento=h_tr, sha_validacion=h_va, n_evaluaciones=len(df))
        if ch is None:
            fila.update(estado='sin ajuste factible', max_clusters=int(df.n_clusters.max()))
        else:
            clus = discovery.fit_hdbscan(X, ch)
            lab = clus.labels_
            fila.update(estado='ok', n_no_dominadas=int(df.pareto.sum()), mcs=ch.min_cluster_size,
                        ms=ch.min_samples, eps=ch.cluster_selection_epsilon, metodo=ch.cluster_selection_method,
                        n_clusters=int(lab.max() + 1), ruido=round(float(np.mean(lab < 0)), 4),
                        dbcv_rel=round(float(clus.relative_validity_), 4),
                        dbcv_completo_ruido_incluido=round(dbcv(X, lab), 4) if lab.max() >= 1 else np.nan)
        filas.append(fila)
        print(fila, flush=True)
    pd.DataFrame(filas).to_csv(SAL / '5b_muestra_descubrimiento.csv', index=False)
    return filas


def principal(sc, refl, std, ref, bloque, cand):
    re_ = np.load(REF / 'indices_reejecucion.npz')
    disc, tr, va = re_['disc'], re_['tr'], re_['va']
    ofi = json.loads((OFICIAL / 'metrics.json').read_text())
    ch = discovery.HDBParams(**{k: ofi['discovery']['chosen'][k] for k in ofi['discovery']['chosen']})
    X = std(refl[disc])
    clus = discovery.fit_hdbscan(X, ch, prediction_data=True)
    lab = clus.labels_
    resumen = dict(punto2=revision_dbcv(X, lab))
    resumen['punto3'] = chequeo_sensibilidad(X, ref[disc])
    resumen['punto4'] = ari_frente(X)
    print('punto 2:', resumen['punto2']['completo_ruido_incluido'], flush=True)
    previo = SAL / '5b_robustez_semillas_4000.csv'
    if previo.exists():
        previo.rename(SAL / '5b_previo_solo_semilla_NSGA.csv')
    resumen['punto5b'] = robustez_muestra(refl, std, cand, bloque, tr, va)
    m = contingencia_3(lab, ref[disc])
    m.to_csv(SAL / '6_contingencia_3clases_4000.csv', index=False)
    M, claves = legenda_worldcover(sc, disc)
    resumen['punto6_chequeo_macro'] = chequeo_macro(M, claves, sc, disc)
    contingencia_legenda(M, claves, lab).to_csv(SAL / '6b_contingencia_legenda_4000.csv', index=False)
    return resumen


def robustez_20k(sc, refl, std, ref, bloque, cand):
    """Punto 5c (exploratorio). No se usa para elegir el teacher."""
    disc = split.stratified_by_block(cand[TRAIN], bloque, 20000, np.random.default_rng(SEMILLA))
    X = std(refl[disc])
    carpeta = SAL / '5c_nsga_parcial_20000'
    carpeta.mkdir(parents=True, exist_ok=True)
    df, ch = nsga_con_registro(X, SEMILLA, carpeta)
    df.to_csv(SAL / '5c_nsga_evaluaciones_20000.csv', index=False)
    if ch is None:
        return dict(estado='sin ajuste factible', max_clusters=int(df.n_clusters.max()))
    clus = discovery.fit_hdbscan(X, ch, prediction_data=True)
    lab = clus.labels_
    resumen = dict(
        estatus='EXPLORATORIO: no se usa para elegir el teacher. Solo describe la corrida de 20 000.',
        n_no_dominadas=int(df.pareto.sum()), chosen=ch.__dict__, n_clusters=int(lab.max() + 1),
        ruido=round(float(np.mean(lab < 0)), 4), dbcv_rel=round(float(clus.relative_validity_), 4),
        submuestra_3000_ruido_incluido=round(dbcv(X[np.random.default_rng(0).choice(len(X), 3000, replace=False)],
                                                  lab[np.random.default_rng(0).choice(len(X), 3000, replace=False)]), 4),
        nota_dbcv_completo='no calculado: validity_index sobre 20 000 puntos requiere matrices n x n por clúster')
    contingencia_3(lab, ref[disc]).to_csv(SAL / 'EXPLORATORIA_5c_contingencia_3clases_20000.csv', index=False)
    M, claves = legenda_worldcover(sc, disc)
    resumen['chequeo_macro'] = chequeo_macro(M, claves, sc, disc)
    contingencia_legenda(M, claves, lab).to_csv(SAL / 'EXPLORATORIA_5c_contingencia_legenda_20000.csv', index=False)
    return resumen


def manifiesto(nombre):
    m = {str(p.relative_to(RAIZ)): sha_archivo(p) for p in sorted(OFICIAL.rglob('*')) if p.is_file()}
    (SAL / f'stage1_sc_manifiesto_{nombre}.json').write_text(json.dumps(m, indent=1))
    return m


def procedencia():
    def git(*args):
        r = subprocess.run(['git', '-C', str(RAIZ), *args], capture_output=True, text=True)
        return (r.stdout.strip() or r.stderr.strip())
    datos = dict(
        script=str(Path(__file__).relative_to(RAIZ)), script_sha256=sha_archivo(Path(__file__)),
        run_stage1_sha256=sha_archivo(RAIZ / 'src/run_stage1.py'),
        codigo_galapagos_fewshot={p.name: sha_archivo(p) for p in sorted((RAIZ / 'src/galapagos_fewshot').glob('*.py'))},
        escena_sha256=sha_archivo(ESCENA),
        escena_sha256_en_metrics_oficiales=json.loads((OFICIAL / 'metrics.json').read_text())['scene']['sha256'],
        git_head=git('rev-parse', 'HEAD'),
        git_estado_resumen=f"{len(git('status', '--porcelain').splitlines())} rutas sin confirmar",
        nota='No se ha hecho commit. Los resultados se generan con el árbol de trabajo actual (sin confirmar).')
    (SAL / 'PROCEDENCIA.json').write_text(json.dumps(datos, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    SAL.mkdir(parents=True, exist_ok=True)
    modo = sys.argv[1] if len(sys.argv) > 1 else 'principal'
    if modo == '20k':
        logging.basicConfig(filename=SAL / '5c_log.txt', filemode='w', level=logging.INFO,
                            format='%(asctime)s %(message)s')
    antes = manifiesto('antes')
    sc, refl, std, ref, bloque, cand = cargar()
    if not (REF / 'indices_reejecucion.npz').exists():
        referencia()
    puerta(refl, std, cand, bloque)
    if modo == 'principal':
        resumen = principal(sc, refl, std, ref, bloque, cand)
    elif modo == '20k':
        resumen = robustez_20k(sc, refl, std, ref, bloque, cand)
    else:
        raise SystemExit(f'modo desconocido: {modo}')
    (SAL / f'resumen_{modo}.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False, default=float))
    despues = manifiesto('despues')
    print('stage1_sc sin cambios:', antes == despues, flush=True)
    procedencia()
