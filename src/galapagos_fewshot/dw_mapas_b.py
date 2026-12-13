"""Datos para mapas de transferencia, derivados de resultados ya guardados."""
import json
import pickle

import numpy as np
import rasterio
import yaml

from .dw_cubo import RAIZ
from .dw_datos import cargar_isla
from .dw_transferencia import few_shot, zero_shot
from .mlp import Standardizer


def main():
    isla = 'fernandina'
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    orden = sorted((json.loads((RAIZ / f'results/metrics/dw_student_limpio_sce_{s}.json').read_text())['mejor_f1_validacion'], s)
                   for s in cfg['estudiante']['semillas'])
    semilla = orden[len(orden) // 2][1]
    k = max(cfg['transferencia']['few_shot']['k'])
    nombre = f'few_shot_{k}_{semilla}'
    mejor = RAIZ / f'results/metrics/dw_transferencia_{isla}_{nombre}.json'
    if not mejor.is_file():
        raise FileNotFoundError(f'Falta resultado del escenario fijado: {mejor}')
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')
    adapt = cargar_isla(isla, [2022], 'adaptacion', normalizador)
    ev = cargar_isla(isla, [2024], 'evaluacion', normalizador)
    with (RAIZ / f'results/models/dw_student_limpio_sce_{semilla}.pkl').open('rb') as f:
        modelo = pickle.load(f)
    cero = zero_shot(modelo, ev['x'])
    p = cfg['transferencia']['few_shot']
    ajustado, _ = few_shot(modelo, adapt['x'], adapt['referencia'], np.ones(len(adapt['x']), dtype=bool),
                            k, semilla, p['lr'], p['epocas'], p['lote'])
    pred = zero_shot(ajustado, ev['x'])
    with rasterio.open(RAIZ / f'data/interim/1b/{isla}_2024_calida.tif') as f:
        forma = f.shape
    mapas = {}
    for nombre_capa, valores in [('reference', ev['referencia']), ('raw_dw', ev['cruda']),
                                  ('zero_shot', cero), ('adapted', pred)]:
        mapa = np.zeros(forma, dtype='uint8')
        mapa[ev['fila'], ev['columna']] = valores
        mapas[nombre_capa] = mapa
    np.savez_compressed(RAIZ / 'results/metrics/dw_fernandina_mapas.npz', **mapas)
    salida = {'escenario_seleccionado': nombre, 'fuente': str(mejor.relative_to(RAIZ)),
              'seleccion': 'k máximo fijado; semilla mediana por F1 de validación de San Cristóbal'}
    (RAIZ / 'results/metrics/dw_fernandina_mapas.json').write_text(json.dumps(salida, indent=2, ensure_ascii=False) + '\n')
    print(salida)


if __name__ == '__main__':
    main()
