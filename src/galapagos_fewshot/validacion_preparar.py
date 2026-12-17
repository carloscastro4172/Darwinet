"""Construcción local de mapas y muestra ciega del protocolo de validación."""
import json
import pickle
from pathlib import Path

import numpy as np
import rasterio
from affine import Affine
from rasterio.windows import Window
import torch
import yaml

from .dw_cubo import RAIZ, a_tres_clases, moda_anual, mascara_terrestre
from .dw_transferencia import zero_shot
from .mlp import Standardizer
from .validacion_exportar import exportar
from .validacion_muestreo import estratificar, muestrear


def seleccionar_modelo(cfg, nueve_clases=False):
    semillas = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())['estudiante']['semillas']
    variante = cfg['modelo']['variante']
    sufijo = '_9c' if nueve_clases else ''
    ranking = sorted((json.loads((RAIZ / f'results/metrics/dw_student_{variante}_{s}{sufijo}.json').read_text())['mejor_f1_validacion'], s) for s in semillas)
    semilla = ranking[len(ranking) // 2][1]
    ruta = RAIZ / f'results/models/dw_student_{variante}_{semilla}{sufijo}.pkl'
    with ruta.open('rb') as f:
        modelo = pickle.load(f)
    return modelo, ruta, semilla


def predecir_rejilla(fuentes, tierra, dw9, protocolo, modelo, normalizador, nueve_clases=False):
    src = fuentes[0]
    pred = np.full(src.shape, 255 if nueve_clases else 0, dtype='uint8')
    minimo = protocolo['composicion']['min_observaciones_por_pixel_temporada_anio']
    torch.set_num_threads(2)
    for fila in range(0, src.height, 128):
        ventana = Window(0, fila, src.width, min(128, src.height-fila))
        capas = [f.read(list(range(1, 8)), window=ventana, masked=True).astype('float32').filled(np.nan) for f in fuentes[:2]]
        dem = [f.read(1, window=ventana, masked=True).astype('float32').filled(np.nan) for f in fuentes[2:]]
        sl = slice(fila, fila + int(ventana.height))
        valido = tierra[sl] & (dw9[sl] < 9) & np.isfinite(dem[0]) & np.isfinite(dem[1])
        for capa in capas:
            valido &= np.isfinite(capa[:6]).all(axis=0) & (capa[6] >= minimo)
        if valido.any():
            x = np.column_stack([capa[i][valido] / 10000 for capa in capas for i in range(6)] + [d[valido] for d in dem]).astype('float32')
            x[:, :12] = normalizador(x[:, :12])
            pred[sl][valido] = zero_shot(modelo, x, clases_dw=nueve_clases)
    return pred


def preparar_isla(isla):
    if isla not in ('isabela', 'fernandina'):
        raise ValueError('Isla inválida')
    cfg = yaml.safe_load((RAIZ / 'configs/validacion_puntos.yaml').read_text())
    protocolo = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    modelo, modelo_path, semilla_modelo = seleccionar_modelo(cfg)
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')
    anio = cfg['anio']
    salida = RAIZ / 'data/interim/validacion'
    referencia = RAIZ / 'data/reference/validacion'
    if list(referencia.glob('*_etiquetado.*')):
        raise FileExistsError('Existe un archivo etiquetado; se aborta la exportación')
    salida.mkdir(parents=True, exist_ok=True)
    rutas = [RAIZ / f'data/interim/1b/{isla}_{anio}_{t}.tif' for t in ('calida', 'garua')]
    rutas += [RAIZ / f'data/interim/dem30/{isla}_{d}.tif' for d in ('elevacion', 'pendiente')]
    fuentes = [rasterio.open(ruta) for ruta in rutas]
    try:
        src = fuentes[0]
        metadatos = (src.shape, src.transform, src.crs)
        for f in fuentes[1:]:
            if (f.shape, f.transform, f.crs) != metadatos:
                raise ValueError(f'Rejilla incompatible: {f.name}')
        with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo:
            if (cubo['meses_validos'].shape, Affine(*cubo['transform']), str(cubo['crs'])) != (src.shape, src.transform, str(src.crs)):
                raise ValueError('Cubo DW desalineado')
            dw9 = moda_anual(cubo['conteos'])
            dw = a_tres_clases(dw9)
            tierra_cubo = cubo['tierra']
        tierra = mascara_terrestre(RAIZ / protocolo['islas']['aoi'][isla], src.shape, src.transform, src.crs) & tierra_cubo
        pred = predecir_rejilla(fuentes, tierra, dw9, protocolo, modelo, normalizador)
        dw[pred == 0] = 0
        perfil = src.profile.copy()
        perfil.update(count=1, dtype='uint8', nodata=0, compress='deflate')
        for nombre, mapa in (('dw_crudo', dw), ('modelo', pred)):
            with rasterio.open(salida / f'{isla}_{anio}_{nombre}.tif', 'w', **perfil) as dst:
                dst.write(mapa, 1)
        mapa_estratos = estratificar(dw, pred)
        puntos, resumen = muestrear(mapa_estratos, src.transform, cfg['cuotas'], cfg['distancia_minima_m'], cfg['semilla'])
        # Solo se leen los valores en los puntos; las bandas completas no se almacenan.
        forma = src.shape
        elevacion, pendiente = (np.full(forma, np.nan, dtype='float32') for _ in range(2))
        reflectancia = {f'{temporada}_{nombre}': np.full(forma, np.nan, dtype='float32') for temporada in ('calida', 'garua') for nombre in ('blue', 'green', 'red', 'nir', 'swir1', 'swir2')}
        for fila, col, _, x, y in puntos:
            for nombre, f in zip(('elevacion', 'pendiente'), fuentes[2:]):
                valor = next(f.sample([(x, y)]))[0]
                (elevacion if nombre == 'elevacion' else pendiente)[fila, col] = valor
            for temporada, f in zip(('calida', 'garua'), fuentes[:2]):
                valores = next(f.sample([(x, y)]))[:6] / 10000.0
                for banda, valor in zip(('blue', 'green', 'red', 'nir', 'swir1', 'swir2'), valores):
                    reflectancia[f'{temporada}_{banda}'][fila, col] = valor
        exportar(isla, puntos, resumen, dw, pred, pendiente, elevacion, reflectancia, src.crs, referencia, cfg['semilla'])
        info = {'isla': isla, 'anio': anio, 'estratos': resumen, 'modelo': str(modelo_path.relative_to(RAIZ)),
                'semilla_modelo': semilla_modelo, 'regla_modelo': cfg['modelo']['seleccion_semilla'],
                'area_mapeada_pixeles': {'dw': np.bincount(dw.ravel(), minlength=4)[1:].tolist(), 'modelo': np.bincount(pred.ravel(), minlength=4)[1:].tolist()},
                'fuente_dw': f'data/processed/dw_cubo/{isla}_{anio}.npz', 'distancia_minima_m': cfg['distancia_minima_m'],
                'ic_aproximado_por_distancia_minima': True}
        (referencia / f'muestreo_{isla}.json').write_text(json.dumps(info, indent=2, ensure_ascii=False) + '\n')
        return info
    finally:
        for f in fuentes:
            f.close()


def main():
    for isla in ('isabela', 'fernandina'):
        print(json.dumps(preparar_isla(isla), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
