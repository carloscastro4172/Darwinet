"""Predicciones de nueve clases sobre la población y puntos ya muestreados."""
import json
from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio
import yaml
from affine import Affine

from .dw_cubo import RAIZ, a_tres_clases, mascara_terrestre, moda_anual
from .mlp import Standardizer
from .validacion_preparar import predecir_rejilla, seleccionar_modelo


def generar_modelo9(isla):
    if isla not in ('isabela', 'fernandina'):
        raise ValueError('Isla inválida')
    base = RAIZ / 'data/reference/validacion'
    maestra = pd.read_csv(base / f'tabla_maestra_{isla}.csv')
    anterior = json.loads((base / f'muestreo_{isla}.json').read_text())
    cfg = yaml.safe_load((RAIZ / 'configs/validacion_puntos.yaml').read_text())
    protocolo = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    modelo, ruta, semilla = seleccionar_modelo(cfg, nueve_clases=True)
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer_9c.json')
    anio = cfg['anio']
    rutas = [RAIZ / f'data/interim/1b/{isla}_{anio}_{t}.tif' for t in ('calida', 'garua')]
    rutas += [RAIZ / f'data/interim/dem30/{isla}_{d}.tif' for d in ('elevacion', 'pendiente')]
    with ExitStack() as stack:
        fuentes = [stack.enter_context(rasterio.open(r)) for r in rutas]
        src = fuentes[0]
        if any((f.shape, f.transform, f.crs) != (src.shape, src.transform, src.crs) for f in fuentes[1:]):
            raise ValueError('Rejillas incompatibles')
        with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo:
            if (cubo['meses_validos'].shape, Affine(*cubo['transform']), str(cubo['crs'])) != (src.shape, src.transform, str(src.crs)):
                raise ValueError('Cubo DW desalineado')
            dw = moda_anual(cubo['conteos'])
            tierra = mascara_terrestre(RAIZ / protocolo['islas']['aoi'][isla], src.shape, src.transform, src.crs) & cubo['tierra']
        pred = predecir_rejilla(fuentes, tierra, dw, protocolo, modelo, normalizador, nueve_clases=True)
    valido = pred < 9
    if int(valido.sum()) != sum(v['N_h'] for v in anterior['estratos'].values()):
        raise ValueError('La población válida no coincide con el muestreo original')
    filas, columnas = maestra.fila.to_numpy(), maestra.columna.to_numpy()
    if not valido[filas, columnas].all():
        raise ValueError('Hay puntos fuera de la población válida')
    if not np.array_equal(a_tres_clases(dw[filas, columnas]), maestra.clase_dw.to_numpy()):
        raise ValueError('DW no coincide con los puntos del muestreo original')
    area_dw = np.bincount(a_tres_clases(dw[valido]), minlength=4)[1:].tolist()
    if area_dw != anterior['area_mapeada_pixeles']['dw']:
        raise ValueError('Área DW no coincide con la población original')
    tabla = pd.DataFrame({'point_id': maestra.point_id, 'clase_modelo9': pred[filas, columnas], 'clase_dw9': dw[filas, columnas]})
    info = {'isla': isla, 'anio': anio, 'modelo': str(ruta.relative_to(RAIZ)), 'semilla_modelo': semilla,
            'regla_modelo': cfg['modelo']['seleccion_semilla'],
            'area_mapeada_pixeles': {'modelo': np.bincount(pred[valido], minlength=9).tolist(), 'dw': np.bincount(dw[valido], minlength=9).tolist()},
            'nota': 'Mismos puntos y estratos E1–E4b definidos con v2; los pesos W_h del diseño no cambian.'}
    tabla.to_csv(base / f'tabla_modelo9_{isla}.csv', index=False)
    (base / f'muestreo_{isla}_9c.json').write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')
    return info
