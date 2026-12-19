from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import argparse
import csv
import json
import os
from pathlib import Path
import time
import yaml

RAIZ = Path(__file__).resolve().parents[2]

def _aoi_ee(isla):
    import ee
    from shapely.geometry import mapping
    from darwinet.aoi import leer_aoi
    geometria = leer_aoi(RAIZ / f"data/reference/aoi_{isla}.geojson")
    return ee.Geometry(mapping(geometria))

@dataclass(frozen=True)
class Ventana:
    tipo: str
    indice: int
    inicio: tuple[int, int]
    fin: tuple[int, int]
    anios_tocados: tuple[int, ...]

def _ventana(tipo, indice, y, m0, n):
    start = y * 12 + m0 - 1
    end = start + n - 1
    sy, sm = divmod(start, 12); ey, em = divmod(end, 12)
    years = tuple(range(sy, ey + 1))
    return Ventana(tipo, indice, (sy, sm + 1), (ey, em + 1), years)

def ventanas_del_anio(anio):
    return ([ _ventana('mes', m, anio, m, 1) for m in range(1, 13)] +
            [_ventana('trimestre', q, anio, 3*q-2, 3) for q in range(1, 5)] +
            [_ventana('anio', 0, anio, 1, 12)] +
            [_ventana('movil12', m, anio, m-11, 12) for m in range(1, 13)])

def cargar_config():
    cfg = yaml.safe_load((RAIZ / 'configs/resolucion_temporal.yaml').read_text())
    cfg['salida'] = str((RAIZ / cfg['salida']).resolve())
    return cfg

def consulta_ee(aoi, ventana, escala_m, tile_scale):
    import ee
    from darwinet.exportar_gee import mascara_qa
    sy, sm = ventana.inicio; ey, em = ventana.fin
    end_y, end_m = (ey + 1, 1) if em == 12 else (ey, em + 1)
    col = (ee.ImageCollection('LANDSAT/LC08/C02/T1_L2').merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')).filterBounds(aoi).filterDate(f'{sy:04d}-{sm:02d}-01', f'{end_y:04d}-{end_m:02d}-01'))
    n = col.size().getInfo()
    if not n: return dict(escenas=0, frac_ge1=0., frac_ge3=0., obs_media=0.)
    valido = col.map(lambda im: mascara_qa(im.select('QA_PIXEL'), im.select('QA_RADSAT')).rename('v').toInt())
    cnt = valido.sum(); tierra = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().gt(0)
    r = ee.Image.cat(cnt.gte(1).rename('o1'), cnt.gte(3).rename('o3'), cnt.rename('n')).updateMask(tierra).reduceRegion(ee.Reducer.mean(), aoi, scale=escala_m, maxPixels=1e10, tileScale=tile_scale).getInfo()
    if 'o1' not in r: raise ValueError('AOI sin tierra')
    return dict(escenas=n, frac_ge1=r['o1'], frac_ge3=r['o3'], obs_media=r['n'])

def consultar_con_reintentos(consulta, aoi, ventana, cfg, dormir=time.sleep):
    error = None
    for i in range(cfg.get('reintentos', 5)):
        try:
            r = consulta(aoi, ventana, cfg.get('escala_m',120), cfg.get('tile_scale',4))
            return {**r, 'error': None, 'intentos': i+1}
        except Exception as exc:
            error = str(exc)
            if i + 1 < cfg.get('reintentos', 5): dormir(cfg.get('espera_s',2) * 2**i)
    return dict(escenas=None, frac_ge1=None, frac_ge3=None, obs_media=None, error=error, intentos=cfg.get('reintentos',5))

def _guardar_atomico(path, data):
    temporal = path.with_suffix(path.suffix + '.tmp')
    temporal.write_text(json.dumps(data, indent=2))
    os.replace(temporal, path)

def diagnosticar_isla(isla, consulta=consulta_ee, aoi=None, cfg=None, construir_aoi=_aoi_ee):
    cfg = cfg or cargar_config()
    if aoi is None:
        aoi = construir_aoi(isla)
    path = Path(cfg['salida']) / f'disponibilidad_{isla}.json'
    data = json.loads(path.read_text()) if path.exists() else {isla: {}}
    data.setdefault(isla, {})
    ventanas = [(anio, ventana) for anio in cfg['anios'][isla] for ventana in ventanas_del_anio(anio)]
    completadas = 0
    def procesar(item):
        anio, ventana = item
        anterior = data[isla].get(str(anio), {}).get(ventana.tipo, {}).get(str(ventana.indice))
        if anterior and anterior.get('error') is None:
            return anio, ventana, anterior
        registro = consultar_con_reintentos(consulta, aoi, ventana, cfg)
        registro['anios_tocados'] = list(ventana.anios_tocados)
        return anio, ventana, registro
    with ThreadPoolExecutor(max_workers=cfg.get('hilos', 8)) as pool:
        for anio, ventana, registro in pool.map(procesar, ventanas):
            data[isla].setdefault(str(anio), {}).setdefault(ventana.tipo, {})[str(ventana.indice)] = registro
            completadas += 1
            if completadas % 25 == 0:
                path.parent.mkdir(parents=True, exist_ok=True)
                _guardar_atomico(path, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    _guardar_atomico(path, data)
    return data

def cargar_resultados(cfg):
    salida = Path(cfg['salida'])
    resultados = {}
    for archivo in salida.glob('disponibilidad_*.json'):
        datos = json.loads(archivo.read_text())
        resultados.update(datos)
    return resultados

def veredicto_g1(resultados, cfg):
    g = cfg['g1']; rows=[]
    targets = list(resultados)
    for isla in targets:
        years = cfg['anios_piloto']['entrenamiento'] if isla == 'san_cristobal' else ([2024] if isla in ('isabela','fernandina') else [])
        for year in years:
            for tipo, required, minimum in [('mes',12, g['meses_minimos_entrenamiento'] if isla=='san_cristobal' else g['meses_minimos_islas_2024']), ('trimestre',4,g['trimestres_minimos_entrenamiento'] if isla=='san_cristobal' else 99)]:
                if tipo=='trimestre' and isla!='san_cristobal': continue
                records=resultados[isla].get(str(year),{}).get(tipo,{})
                recs=[records.get(str(i),{}) for i in range(1,required+1)]
                ok=sum(r.get('error') is None and r.get('frac_ge1') is not None and r['frac_ge1'] >= g['fraccion_minima'] for r in recs)
                missing=sum(r.get('error') is not None or r.get('frac_ge1') is None for r in recs)
                rows.append(dict(configuracion='mensual' if tipo=='mes' else 'trimestral', isla=isla, anio=year, ventanas_que_cumplen=ok, ventanas_requeridas=minimum, cumple=ok>=minimum, ventanas_sin_dato=missing))
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', choices=['san_cristobal', 'isabela', 'fernandina'])
    parser.add_argument('--veredicto', action='store_true')
    args = parser.parse_args()
    if not args.isla and not args.veredicto:
        parser.error('--isla es obligatorio salvo con --veredicto')
    cfg = cargar_config()
    if args.isla:
        import ee
        ee.Initialize(project=os.environ['EE_PROJECT'])
        diagnosticar_isla(args.isla, cfg=cfg)
    if args.veredicto:
        filas = veredicto_g1(cargar_resultados(cfg), cfg)
        salida = Path(cfg['salida']) / 'veredicto_g1.csv'
        salida.parent.mkdir(parents=True, exist_ok=True)
        with salida.open('w', newline='') as archivo:
            escritor = csv.DictWriter(archivo, fieldnames=filas[0].keys())
            escritor.writeheader()
            escritor.writerows(filas)

if __name__ == '__main__':
    main()
