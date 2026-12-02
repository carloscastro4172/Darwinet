"""Mediciones pendientes de la etapa 1b (§14 del borrador). No entrena, no exporta compuestos.

Uso: python mediciones_stage1b.py local | gee
  local: tiempos NSGA-II, determinismo de DBCV, variograma, bloques, máscara MNDWI (datos locales).
  gee:   disponibilidad Esri (Planetary Computer), inicio Landsat 9 y cobertura de observaciones (GEE).
Escribe en results/stage1b_mediciones/. No modifica results/stage1_sc/ ni configs/.
"""
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

RAIZ = Path('/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos')
sys.path.insert(0, str(RAIZ / 'src'))
sys.path.insert(0, str(RAIZ / 'scripts/verificacion'))
SAL = RAIZ / 'results/stage1b_mediciones'
SAL.mkdir(parents=True, exist_ok=True)
RES_M = 30.0


def m2_tiempos_dbcv():
    """Tiempo de una evaluación de NSGA-II (fit + DBCV) y determinismo de DBCV. Un proceso."""
    import hdbscan
    import verificacion_stage1b_v2 as v
    from galapagos_fewshot import discovery
    sc, refl, std, ref, bloque, cand = v.cargar()
    disc = np.load(v.REF / 'indices_reejecucion.npz')['disc']
    X = std(refl[disc])
    p = discovery.HDBParams(**json.loads((v.OFICIAL / 'metrics.json').read_text())['discovery']['chosen'])
    filas, lab = [], None
    for r in range(5):
        t = time.perf_counter()
        cl = discovery.fit_hdbscan(X, p, prediction_data=False)
        t_fit = time.perf_counter() - t
        lab = cl.labels_
        t = time.perf_counter()
        d = v.dbcv(X, lab)
        t_dbcv = time.perf_counter() - t
        filas.append(dict(repeticion=r, fit_s=round(t_fit, 3), dbcv_s=round(t_dbcv, 3), dbcv=d))
    # Determinismo: mismo conjunto, otro orden de filas (debe dar el mismo valor)
    perm = np.random.default_rng(1).permutation(len(lab))
    d_perm = v.dbcv(X[perm], lab[perm])
    d_mismo = v.dbcv(X, lab)
    # Costo del bootstrap de estabilidad (cambio A): remuestreo con reemplazo y ajuste HDBSCAN
    rng = np.random.default_rng(2)
    t = time.perf_counter()
    for _ in range(5):
        discovery.fit_hdbscan(X[rng.integers(0, len(X), len(X))], p)
    t_boot = (time.perf_counter() - t) / 5
    persistencia = getattr(cl, 'cluster_persistence_', None)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SAL / 'M2_tiempos_nsga_evaluacion.csv', index=False)
    resumen = dict(
        n_puntos=int(len(X)), hdbscan_version=importlib.metadata.version('hdbscan'),
        fit_s_media=round(float(tabla.fit_s.mean()), 3), dbcv_s_media=round(float(tabla.dbcv_s.mean()), 3),
        evaluacion_s=round(float(tabla.fit_s.mean() + tabla.dbcv_s.mean()), 3),
        bootstrap_refit_s=round(t_boot, 3), bootstrap_100_remuestreos_s=round(100 * t_boot, 1),
        dbcv_repeticiones=[float(x) for x in tabla.dbcv], dbcv_mismo_orden=d_mismo,
        dbcv_orden_permutado=d_perm,
        cluster_persistence_disponible=persistencia is not None,
        cluster_persistence=[round(float(x), 4) for x in persistencia] if persistencia is not None else None,
        n_clusters=int(lab.max() + 1), ruido=round(float(np.mean(lab < 0)), 4),
    )
    (SAL / 'M2_tiempos_nsga_evaluacion.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, indent=2, ensure_ascii=False), flush=True)


def m4_variograma():
    """Autocorrelación espacial de las 6 bandas estandarizadas (sin etiquetas) sobre el compuesto local."""
    import verificacion_stage1b_v2 as v
    from galapagos_fewshot import split
    from galapagos_fewshot.data import coastal_zone, load_scene, valid_mask
    sc = load_scene(v.ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    rr, cc = np.nonzero(zona)
    vals = sc.refl[:, rr, cc].T.astype(np.float64)
    vals = (vals - vals.mean(0)) / vals.std(0)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(rr), size=min(4000, len(rr)), replace=False)
    r_, c_, z = rr[idx] * RES_M, cc[idx] * RES_M, vals[idx]
    d = np.hypot(r_[:, None] - r_[None, :], c_[:, None] - c_[None, :])
    iu = np.triu_indices(len(idx), k=1)
    dist = d[iu]
    bins = np.arange(0, 6001, 150)
    filas = []
    nombres = ('blue', 'green', 'red', 'nir', 'swir1', 'swir2')
    for b, nom in enumerate(nombres):
        dz = 0.5 * (z[iu[0], b] - z[iu[1], b]) ** 2
        gam = [dz[(dist >= lo) & (dist < hi)].mean() for lo, hi in zip(bins[:-1], bins[1:])]
        for lo, g in zip(bins[:-1], gam):
            filas.append(dict(banda=nom, distancia_m=lo + 75, semivarianza=round(float(g), 4)))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SAL / 'M4_variograma.csv', index=False)
    # Alcance práctico: primera distancia donde la semivarianza llega al 95 % de la varianza (=1 estandarizada)
    alcance = {}
    for nom, g in tabla.groupby('banda'):
        ok = g[g.semivarianza >= 0.95]
        alcance[nom] = int(ok.distancia_m.iloc[0]) if len(ok) else None
    resumen = dict(n_pixeles=int(len(idx)), pares=int(len(dist)), alcance_95pct_m=alcance,
                   alcance_maximo_m=max(v for v in alcance.values() if v is not None) if all(alcance.values()) else None,
                   nota='compuesto local: año no verificado (README dice 2021; exportar_gee dice feb-may 2023)')
    (SAL / 'M4_variograma.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, indent=2, ensure_ascii=False), flush=True)


def m5_bloques_y_franja():
    """Bloques por partición (San Cristóbal, 1.920 m y 1.000 m) y franja de amortiguamiento de 300 m."""
    import verificacion_stage1b_v2 as v
    from galapagos_fewshot import split
    from galapagos_fewshot.data import coastal_zone, load_scene, valid_mask
    sc = load_scene(v.ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    filas, franja = [], []
    nombres = {0: 'entrenamiento', 1: 'validacion', 2: 'prueba'}
    for bm in (1920.0, 1000.0):
        part, bid = split.partition_map(sc.shape, sc.transform, bm, v.SEMILLA)
        for p, nom in nombres.items():
            m = zona & (part == p)
            filas.append(dict(bloque_m=int(bm), particion=nom, bloques=int(len(np.unique(bid[m]))),
                              pixeles=int(m.sum())))
        if bm == 1920.0:
            paso = 300.0 / sc.res
            for p_obj, p_vec in ((0, 2), (0, 1)):   # entrenamiento frente a prueba y validación
                lejos = ndimage.distance_transform_edt(part != p_vec) <= paso
                quitados = zona & (part == p_obj) & lejos
                franja.append(dict(bloque_m=1920, franja_m=300, entrenamiento_quitado_por_cercania_a=nombres[p_vec],
                                   pixeles_quitados=int(quitados.sum()),
                                   pct_entrenamiento=round(100 * quitados.sum() / (zona & (part == p_obj)).sum(), 2)))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SAL / 'M5_bloques_sc.csv', index=False)
    pd.DataFrame(franja).to_csv(SAL / 'M5_franja_300m.csv', index=False)
    print(tabla.to_string(index=False), flush=True)
    print(pd.DataFrame(franja).to_string(index=False), flush=True)


def m5_isabela():
    """Bloques de 1.920 m que tocan el polígono de Isabela (cota superior: incluye mar; sin máscara)."""
    from pyproj import Transformer
    from shapely.geometry import box, shape
    from shapely.ops import transform as shp_transform
    geo = json.loads((RAIZ / 'data/reference/aoi_isabela.geojson').read_text())
    poligono = shape(geo['geometry'] if 'geometry' in geo else geo['features'][0]['geometry'])
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:32716', always_xy=True)
    p_m = shp_transform(tr.transform, poligono)
    x0, y0, x1, y1 = p_m.bounds
    tam = 1920.0
    celdas = [box(x, y, x + tam, y + tam) for x in np.arange(np.floor(x0 / tam) * tam, x1, tam)
              for y in np.arange(np.floor(y0 / tam) * tam, y1, tam)]
    tocan = [c for c in celdas if c.intersects(p_m)]
    mitad = [c for c in tocan if c.intersection(p_m).area >= 0.5 * c.area]
    resumen = dict(bloques_1920m_que_tocan_aoi=len(tocan), bloques_con_mas_de_50pct_en_aoi=len(mitad),
                   area_aoi_km2=round(p_m.area / 1e6, 1),
                   propuesta_60_40=dict(adaptacion=round(0.6 * len(mitad)), evaluacion=len(mitad) - round(0.6 * len(mitad))),
                   nota='cota con mar incluido; sin raster de Isabela en data/interim')
    (SAL / 'M5_bloques_isabela.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, indent=2, ensure_ascii=False), flush=True)


def m7_mndwi():
    """Fracción de píxeles con MNDWI > 0 en el compuesto local (sin referencia)."""
    import verificacion_stage1b_v2 as v
    from galapagos_fewshot.data import coastal_zone, load_scene, valid_mask
    sc = load_scene(v.ESCENA)
    valido = valid_mask(sc)
    verde, swir1 = sc.refl[1], sc.refl[4]
    con_datos = np.isfinite(verde) & np.isfinite(swir1) & ((verde + swir1) != 0)
    mndwi = np.where(con_datos, (verde - swir1) / np.where(con_datos, verde + swir1, 1), np.nan)
    resumen = {}
    for nom, m in (('todos_validos', valido), ('tierra', valido & sc.land),
                   ('zona_costera_300m', coastal_zone(sc.land, sc.res, 300.0) & valido)):
        vals = mndwi[m & np.isfinite(mndwi)]
        resumen[nom] = dict(n=int(vals.size), fraccion_mndwi_mayor_0=round(float(np.mean(vals > 0)), 4))
    (SAL / 'M7_mndwi_mayor_0.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, indent=2, ensure_ascii=False), flush=True)


def _ee():
    import ee
    from dotenv import load_dotenv
    load_dotenv(RAIZ / '.env')
    ee.Initialize(project=os.environ['EE_PROJECT'])
    return ee


def _regiones():
    from shapely.geometry import mapping, shape
    out = {}
    for isla in ('san_cristobal', 'isabela'):
        geo = json.loads((RAIZ / f'data/reference/aoi_{isla}.geojson').read_text())
        out[isla] = shape(geo['geometry'] if 'geometry' in geo else geo['features'][0]['geometry'])
    return out, mapping


def g1_landsat9_y_esri():
    """Primera escena de Landsat 9 en GEE y disponibilidad de Esri io-lulc-annual-v02 en Planetary Computer."""
    import yaml
    from pystac_client import Client
    import planetary_computer
    ee = _ee()
    fechas = {}
    for col in ('LANDSAT/LC08/C02/T1_L2', 'LANDSAT/LC09/C02/T1_L2'):
        ms = ee.ImageCollection(col).aggregate_min('system:time_start').getInfo()
        fechas[col] = time.strftime('%Y-%m-%d', time.gmtime(ms / 1000))
    cfg = yaml.safe_load((RAIZ / 'configs/base.yaml').read_text(encoding='utf-8'))
    cliente = Client.open(cfg['referencias']['stac_url'])
    regiones, _ = _regiones()
    filas = []
    for isla, geom in regiones.items():
        bbox = list(geom.bounds)
        for anio in range(2017, 2026):
            items = list(cliente.search(collections=[cfg['referencias']['esri']['coleccion']], bbox=bbox,
                                        datetime=f'{anio}-01-01/{anio}-12-31').items())
            leyenda = None
            if items:
                activo = items[0].assets.get('data') or next(iter(items[0].assets.values()))
                clases = activo.extra_fields.get('classification:classes')
                leyenda = sorted(c.get('value') for c in clases) if clases else sorted(activo.extra_fields.keys())
            filas.append(dict(isla=isla, anio=anio, teselas=len(items), leyenda_o_campos=str(leyenda)))
    tabla = pd.DataFrame(filas)
    tabla.to_csv(SAL / 'G1_esri_planetary_computer.csv', index=False)
    resumen = dict(landsat_primera_escena_gee=fechas, esri_coleccion=cfg['referencias']['esri']['coleccion'])
    (SAL / 'G1_landsat9_esri.json').write_text(json.dumps(resumen, indent=2, ensure_ascii=False))
    print(json.dumps(resumen, indent=2, ensure_ascii=False), flush=True)
    print(tabla.to_string(index=False), flush=True)


def g3_cobertura():
    """Observaciones válidas por píxel (máscara de la etapa 1) por isla, año y temporada. Estadísticas a 90 m."""
    ee = _ee()
    regiones, mapping = _regiones()
    temporadas = {'calida_ene_may': (1, 5), 'garua_jun_dic': (6, 12)}
    filas = []
    for isla, geom in regiones.items():
        region = ee.Geometry(mapping(geom))
        for anio in range(2017, 2026):
            for nombre, (m0, m1) in temporadas.items():
                fin = 31 if m1 in (1, 3, 5, 7, 8, 10, 12) else 30
                col = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
                       .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
                       .filterBounds(region)
                       .filterDate(f'{anio}-{m0:02d}-01', f'{anio}-{m1:02d}-{fin:02d}'))

                def clara(img):
                    qa = img.select('QA_PIXEL')
                    ok = qa.bitwiseAnd(31).eq(0).And(img.select('QA_RADSAT').eq(0))
                    return img.select('SR_B2').updateMask(ok).rename('obs')
                conteo = col.map(clara).count().rename('n')
                n_esc = col.size().getInfo()
                red = conteo.reduceRegion(reducer=ee.Reducer.percentile([10, 50, 90]), geometry=region,
                                          scale=90, maxPixels=1e9, bestEffort=True).getInfo()
                f3 = conteo.gte(3).reduceRegion(ee.Reducer.mean(), region, 90, maxPixels=1e9, bestEffort=True).getInfo()
                f5 = conteo.gte(5).reduceRegion(ee.Reducer.mean(), region, 90, maxPixels=1e9, bestEffort=True).getInfo()
                filas.append(dict(isla=isla, anio=anio, temporada=nombre, escenas=n_esc,
                                  obs_p10=red.get('n_p10'), obs_p50=red.get('n_p50'), obs_p90=red.get('n_p90'),
                                  frac_px_ge3=round(list(f3.values())[0], 4) if f3 and list(f3.values())[0] is not None else None,
                                  frac_px_ge5=round(list(f5.values())[0], 4) if f5 and list(f5.values())[0] is not None else None))
                print(filas[-1], flush=True)
    pd.DataFrame(filas).to_csv(SAL / 'G3_cobertura_observaciones.csv', index=False)


if __name__ == '__main__':
    modo = sys.argv[1] if len(sys.argv) > 1 else 'local'
    if modo == 'local':
        for paso in (m2_tiempos_dbcv, m4_variograma, m5_bloques_y_franja, m5_isabela, m7_mndwi):
            print('==', paso.__name__, flush=True)
            paso()
    elif modo == 'gee':
        for paso in (g1_landsat9_y_esri, g3_cobertura):
            print('==', paso.__name__, flush=True)
            paso()
