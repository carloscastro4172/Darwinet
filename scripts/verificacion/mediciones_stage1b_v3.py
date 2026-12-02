"""Mediciones de la v3 del borrador de la etapa 1b. No entrena, no exporta compuestos completos.

Solo muestreo puntual (sampleRegions) y reducciones a polígonos pequeños en GEE. Escribe en results/stage1b_mediciones/.
Uso: python mediciones_stage1b_v3.py anio | tierra | pca | isabela | elevacion
  anio:      ¿qué año tiene el compuesto local? (compara con la mediana GEE de 2021 y 2023, misma ventana feb-may)
  tierra:    observaciones válidas sobre tierra (DEM > 0), por isla, año y temporada (ventanas de G3)
  pca:       PCA de las 12 variables (6 bandas × 2 temporadas) en píxeles de entrenamiento de San Cristóbal
  isabela:   bloques de 1.920 m de Isabela según fracción de tierra
  elevacion: residuos del variograma tras quitar la tendencia de altitud (mismos 4.000 píxeles que M4)
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import yaml
from dotenv import load_dotenv
from pyproj import Transformer
from scipy import ndimage
from shapely.geometry import box, mapping, shape
from shapely.ops import transform as shp_transform

RAIZ = Path('/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos')
sys.path.insert(0, str(RAIZ / 'src'))
sys.path.insert(0, str(RAIZ / 'scripts/verificacion'))
SAL = RAIZ / 'results/stage1b_mediciones'
ESCENA = RAIZ / 'data/interim/san_cristobal_landsat30.tif'
NOMBRES = ['blue', 'green', 'red', 'nir', 'swir1', 'swir2']
CFG = yaml.safe_load((RAIZ / 'configs/base.yaml').read_text(encoding='utf-8'))
BANDAS_L = CFG['bandas']['landsat']
TEMPORADAS = {'calida': ('01-01', '06-01'), 'garua': ('06-01', '01-01')}   # garúa termina el 31 dic (fin exclusivo)
TRANS = Transformer.from_crs('EPSG:32716', 'EPSG:4326', always_xy=True)


def ee_init():
    import ee
    load_dotenv(RAIZ / '.env')
    ee.Initialize(project=os.environ['EE_PROJECT'])
    return ee


def fechas(anio, temporada):
    ini, fin = TEMPORADAS[temporada]
    f_fin = f'{anio + 1}-01-01' if temporada == 'garua' else f'{anio}-{fin}'
    return f'{anio}-{ini}', f_fin


def coleccion_limpia(ee, geom, ini, fin):
    from darwinet.exportar_gee import mascara_qa

    def prep(img):
        m = mascara_qa(img.select('QA_PIXEL'), img.select('QA_RADSAT'))
        return img.select(BANDAS_L, NOMBRES).multiply(0.0000275).add(-0.2).updateMask(m)
    return (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
            .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
            .filterBounds(geom).filterDate(ini, fin).map(prep))


def tierra_img(ee):
    return (ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().unmask(0)
            .gt(CFG['referencias']['dem']['elevacion_mar_m']).rename('land'))


def geometria_aoi(isla):
    geo = json.loads((RAIZ / f'data/reference/aoi_{isla}.geojson').read_text())
    return shape(geo['geometry'] if 'geometry' in geo else geo['features'][0]['geometry'])


def puntos_pixeles(sc_transform, filas, cols):
    xs, ys = sc_transform * (cols + 0.5, filas + 0.5)
    lon, lat = TRANS.transform(np.asarray(xs), np.asarray(ys))
    return np.asarray(lon), np.asarray(lat)


def muestrear(ee, imagen, lon, lat, escala=30):
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(a), float(b)]), {'i': i})
                               for i, (a, b) in enumerate(zip(lon, lat))])
    feats = imagen.sampleRegions(collection=fc, scale=escala, geometries=False, tileScale=4).getInfo()['features']
    filas = [f['properties'] for f in feats]
    return pd.DataFrame(filas).set_index('i').sort_index()


def m_anio():
    """¿El compuesto local es 2021 o 2023? Compara píxel a píxel con la mediana GEE (ventana feb–may)."""
    ee = ee_init()
    from galapagos_fewshot.data import coastal_zone, load_scene, valid_mask
    with rasterio.open(ESCENA) as src:
        crudo = src.read()            # 11 bandas int16: 6 reflectancias ×10000, n_obs, tierra, 3 fracciones
        transform, crs = src.transform, src.crs
    sc = load_scene(ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    rng = np.random.default_rng(11)
    rr, cc = np.nonzero(zona)
    sel = rng.choice(len(rr), size=400, replace=False)
    filas, cols = rr[sel], cc[sel]
    lon, lat = puntos_pixeles(transform, filas, cols)
    geom = ee.Geometry.Rectangle([float(lon.min()) - 0.01, float(lat.min()) - 0.01,
                                  float(lon.max()) + 0.01, float(lat.max()) + 0.01])
    tr6 = list(transform)[:6]
    resultados = {}
    for anio in (2021, 2023):
        ini, fin = '%d-02-01' % anio, '%d-06-01' % anio
        col = coleccion_limpia(ee, geom, ini, fin)
        med = col.median().multiply(10000).round().toInt16().rename(NOMBRES)
        nobs = col.select('red').count().unmask(0).rename('n_obs')
        img = ee.Image.cat([med, nobs]).reproject(crs=str(crs), crsTransform=tr6)
        df = muestrear(ee, img, lon, lat).reindex(range(len(lon)))
        local = crudo[:6, filas, cols].T.astype(np.int64)
        loc_nobs = crudo[6, filas, cols].astype(np.int64)
        con_dato = df[NOMBRES + ['n_obs']].notna().all(axis=1).to_numpy()
        gee = df.loc[con_dato, NOMBRES].to_numpy().astype(np.int64)
        gee_nobs = df.loc[con_dato, 'n_obs'].to_numpy().astype(np.int64)
        loc_v, loc_n = local[con_dato], loc_nobs[con_dato]
        coincide_banda = np.all(np.abs(gee - loc_v) <= 1, axis=1)
        resultados[str(anio)] = dict(
            ventana=f'{ini}..{fin}', puntos=int(len(lon)), puntos_sin_dato_gee=int((~con_dato).sum()),
            fraccion_puntos_bandas_iguales_tolerancia_1=round(float(coincide_banda.mean()), 4),
            fraccion_exactamente_iguales=round(float(np.all(gee == loc_v, axis=1).mean()), 4),
            fraccion_n_obs_iguales=round(float(np.mean(gee_nobs == loc_n)), 4),
            diferencia_mediana_absoluta=float(np.median(np.abs(gee - loc_v))))
    res = dict(compuesto_local=str(ESCENA.name), anios=resultados,
               nota='el año con mayor coincidencia exacta es el del compuesto local')
    (SAL / 'G5_anio_compuesto_local.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


def m_tierra():
    """Observaciones válidas sobre tierra por isla, año y temporada (estadísticas a 90 m)."""
    ee = ee_init()
    filas = []
    for isla in ('san_cristobal', 'isabela'):
        geo = geometria_aoi(isla)
        region = ee.Geometry(mapping(geo))
        tierra = tierra_img(ee)
        for anio in range(2017, 2026):
            for temp in ('calida', 'garua'):
                ini, fin = fechas(anio, temp)
                col = coleccion_limpia(ee, region, ini, fin)
                cnt = col.select('red').count().unmask(0).rename('n').updateMask(tierra)
                red = cnt.reduceRegion(ee.Reducer.percentile([10, 50, 90]), region, 90, maxPixels=1e9,
                                       bestEffort=True).getInfo()
                f3 = cnt.gte(3).reduceRegion(ee.Reducer.mean(), region, 90, maxPixels=1e9, bestEffort=True).getInfo()
                f5 = cnt.gte(5).reduceRegion(ee.Reducer.mean(), region, 90, maxPixels=1e9, bestEffort=True).getInfo()
                valor = lambda d: (list(d.values())[0] if d and list(d.values())[0] is not None else None)  # noqa: E731
                f3v, f5v = valor(f3), valor(f5)
                filas.append(dict(isla=isla, anio=anio, temporada=temp, escenas=col.size().getInfo(),
                                  obs_p10_tierra=red.get('n_p10'), obs_p50_tierra=red.get('n_p50'),
                                  obs_p90_tierra=red.get('n_p90'),
                                  frac_tierra_ge3=round(f3v, 4) if f3v is not None else None,
                                  frac_tierra_ge5=round(f5v, 4) if f5v is not None else None,
                                  frac_perdida_regla_ge3=round(1 - f3v, 4) if f3v is not None else None))
                print(filas[-1], flush=True)
    pd.DataFrame(filas).to_csv(SAL / 'G4_obs_tierra_isla_anio_temporada.csv', index=False)


def m_pca():
    """PCA de las 12 variables en píxeles de entrenamiento de San Cristóbal (años 2017–2022)."""
    ee = ee_init()
    from galapagos_fewshot import split
    from galapagos_fewshot.data import coastal_zone, load_scene, valid_mask
    from sklearn.decomposition import PCA
    sc = load_scene(ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    part, _ = split.partition_map(sc.shape, sc.transform, 1920.0, 0)
    filas, cols = np.nonzero(zona & (part == split.TRAIN))
    rng = np.random.default_rng(7)
    sel = rng.choice(len(filas), size=min(1000, len(filas)), replace=False)
    filas, cols = filas[sel], cols[sel]
    lon, lat = puntos_pixeles(sc.transform, filas, cols)
    geom = ee.Geometry.Rectangle([float(lon.min()) - 0.02, float(lat.min()) - 0.02,
                                  float(lon.max()) + 0.02, float(lat.max()) + 0.02])
    registros, faltantes = [], {}
    for anio in range(2017, 2023):
        partes = {}
        for temp in ('calida', 'garua'):
            ini, fin = fechas(anio, temp)
            col = coleccion_limpia(ee, geom, ini, fin)
            med = col.median()
            cnt = col.select('red').count().unmask(0)
            for n in NOMBRES:
                partes[f'{temp}_{n}'] = med.select(n).rename(f'{temp}_{n}')
            partes[f'{temp}_ok'] = cnt.gte(3).rename(f'{temp}_ok')
        img = ee.Image.cat(list(partes.values())).reproject(crs='EPSG:32716', crsTransform=list(sc.transform)[:6])
        df = muestrear(ee, img, lon, lat)
        ok = df[['calida_ok', 'garua_ok']].to_numpy().all(axis=1)
        faltantes[str(anio)] = round(float(1 - ok.mean()), 4)
        cols12 = [f'{t}_{n}' for t in ('calida', 'garua') for n in NOMBRES]
        for _, fila in df[ok].iterrows():
            registros.append([fila[c] for c in cols12])
    X = np.asarray(registros, dtype=np.float64)
    Z = (X - X.mean(0)) / X.std(0)
    acum = np.cumsum(PCA().fit(Z).explained_variance_ratio_)
    res = dict(filas_entrenamiento=int(len(X)), puntos_muestreados=int(len(sel)),
               fraccion_faltante_por_anio=faltantes,
               varianza_acumulada=[round(float(a), 4) for a in acum],
               componentes_para_95pct=int(np.searchsorted(acum, 0.95) + 1),
               nota='filas = píxel × año con ≥3 observaciones en ambas temporadas; muestra de 1.000 píxeles')
    (SAL / 'G6_pca_12_variables.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


def m_isabela():
    """Bloques de 1.920 m (grid de la etapa 1) que tocan el polígono de Isabela, con fracción de tierra."""
    ee = ee_init()
    geo = geometria_aoi('isabela')
    tr = Transformer.from_crs('EPSG:4326', 'EPSG:32716', always_xy=True)
    p_m = shp_transform(tr.transform, geo)
    x0, y0, x1, y1 = p_m.bounds
    tam = 1920.0
    celdas = [box(x, y, x + tam, y + tam) for x in np.arange(np.floor(x0 / tam) * tam, x1, tam)
              for y in np.arange(np.floor(y0 / tam) * tam, y1, tam)]
    tocan = [c for c in celdas if c.intersects(p_m)]
    inv = Transformer.from_crs('EPSG:32716', 'EPSG:4326', always_xy=True)
    tierra = tierra_img(ee).toFloat()
    fracs = []
    for lote in range(0, len(tocan), 400):
        feats = []
        for i, c in enumerate(tocan[lote:lote + 400]):
            coords = [inv.transform(x, y) for x, y in c.exterior.coords]
            feats.append(ee.Feature(ee.Geometry.Polygon([list(map(list, coords))]), {'i': lote + i}))
        out = tierra.reduceRegions(collection=ee.FeatureCollection(feats), reducer=ee.Reducer.mean(),
                                   scale=30, tileScale=4).getInfo()
        fracs += [(f['properties']['i'], f['properties'].get('mean')) for f in out['features']]
    f = pd.DataFrame(fracs, columns=['i', 'frac_tierra']).sort_values('i')
    res = dict(bloques_tocan_aoi=len(tocan),
               bloques_con_tierra=int((f.frac_tierra > 0).sum()),
               bloques_tierra_ge_50pct=int((f.frac_tierra >= 0.5).sum()),
               area_aoi_km2=round(p_m.area / 1e6, 1),
               propuesta_60_40_sobre_tierra_ge_50pct=dict(
                   adaptacion=round(0.6 * int((f.frac_tierra >= 0.5).sum())),
                   evaluacion=int((f.frac_tierra >= 0.5).sum()) - round(0.6 * int((f.frac_tierra >= 0.5).sum()))))
    pd.DataFrame(fracs, columns=['bloque', 'frac_tierra']).to_csv(SAL / 'G7_isabela_bloques_frac_tierra.csv',
                                                                  index=False)
    (SAL / 'G7_isabela_bloques_tierra.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


def m_elevacion():
    """Variograma de residuos tras regresar cada banda sobre altitud (GLO30) y, como sensibilidad, sobre distancia a costa."""
    ee = ee_init()
    from galapagos_fewshot.data import coastal_zone, load_scene, valid_mask
    sc = load_scene(ESCENA)
    zona = coastal_zone(sc.land, sc.res, 300.0) & valid_mask(sc)
    rr, cc = np.nonzero(zona)
    rng = np.random.default_rng(0)                         # mismos 4.000 píxeles que M4
    idx = rng.choice(len(rr), size=min(4000, len(rr)), replace=False)
    filas, cols = rr[idx], cc[idx]
    lon, lat = puntos_pixeles(sc.transform, filas, cols)
    geom = ee.Geometry.Rectangle([float(lon.min()) - 0.01, float(lat.min()) - 0.01,
                                  float(lon.max()) + 0.01, float(lat.max()) + 0.01])
    dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().rename('elev')
    df = muestrear(ee, dem, lon, lat, escala=30)
    elev = df['elev'].to_numpy().astype(np.float64)
    dist_costa = ndimage.distance_transform_edt(~sc.land) * sc.res
    dc = dist_costa[filas, cols]
    Y = sc.refl[:, filas, cols].T.astype(np.float64)
    Y = (Y - Y.mean(0)) / Y.std(0)
    r_ = (filas * sc.res).astype(np.float64)
    c_ = (cols * sc.res).astype(np.float64)
    dist = np.hypot(r_[:, None] - r_[None, :], c_[:, None] - c_[None, :])
    iu = np.triu_indices(len(filas), k=1)
    dd = dist[iu]
    bins = np.arange(0, 6001, 150)
    salida = {}
    for nombre, X_cov in (('altitud', np.column_stack([np.ones_like(elev), elev])),
                          ('altitud_y_costa', np.column_stack([np.ones_like(elev), elev, dc]))):
        R = np.empty_like(Y)
        for b in range(Y.shape[1]):
            beta, *_ = np.linalg.lstsq(X_cov, Y[:, b], rcond=None)
            R[:, b] = Y[:, b] - X_cov @ beta
        R = R / R.std(0)
        alc = {}
        for b, nom in enumerate(NOMBRES):
            dz = 0.5 * (R[iu[0], b] - R[iu[1], b]) ** 2
            gam = np.array([dz[(dd >= lo) & (dd < hi)].mean() for lo, hi in zip(bins[:-1], bins[1:])])
            ok = np.flatnonzero(gam >= 0.95)
            alc[nom] = int(bins[ok[0]] + 75) if ok.size else None
            pd.DataFrame(dict(distancia_m=bins[:-1] + 75, semivarianza=gam)).to_csv(
                SAL / f'G8_variograma_residuos_{nombre}_{nom}.csv', index=False)
        salida[nombre] = alc
    res = dict(pixeles=int(len(filas)),
               alcance_95pct_residuos_m=salida,
               alcance_sin_quitar_tendencia_m=dict(blue=675, green=1575, red=3375, nir=None, swir1=None, swir2=None),
               nota='alcance sin quitar tendencia tomado de M4; None = no alcanza 95 % dentro de 6 km')
    (SAL / 'G8_variograma_residuos_altitud.json').write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    modo = sys.argv[1]
    {'anio': m_anio, 'tierra': m_tierra, 'pca': m_pca, 'isabela': m_isabela, 'elevacion': m_elevacion}[modo]()
