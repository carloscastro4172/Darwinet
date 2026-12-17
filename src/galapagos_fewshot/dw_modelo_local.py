"""Ejecuta el modelo oficial de Dynamic World (google/dynamicworld, Apache-2.0) sobre Sentinel-2 L1C en los puntos ciegos.

Se corre con un entorno aparte que tenga tensorflow, earthengine-api, numpy y pandas (data/interim/tf_venv).
Sigue single_image_runner.ipynb: 9 bandas L1C, normalización log+sigmoide y softmax del modelo forward.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
BANDAS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'B12']
NORMA = np.array([[1.7417268007636313, 2.023298706048351], [1.7261204997060209, 2.038905204308012],
                  [1.6798346251414997, 2.179592821212937], [1.7734969472909623, 2.2890068333026603],
                  [2.289154079164943, 2.6171674549378166], [2.382939712192371, 2.773418590375327],
                  [2.3828939530384052, 2.7578332604178284], [2.1952484264967844, 2.789092484314204],
                  [1.554812948247501, 2.4140534947492487]])
COLECCION = 'COPERNICUS/S2_HARMONIZED'  # L1C sin el desplazamiento de +1000 DN de la línea base 04.00 (2022+); COPERNICUS/S2 lo conserva
UMBRAL_NUBE = 40  # %, umbral habitual de s2cloudless; fijado a priori
A_TRES = np.array([3, 2, 2, 2, 2, 2, 1, 1, 1])  # mismo agrupamiento que a_tres_clases: agua=3, vegetación=2, suelo/roca=1


def normalizar(imagen):
    x = np.log(imagen * 0.005 + 1)
    x = (x - NORMA[:, 0]) / NORMA[:, 1]
    x = np.exp(x * 5 - 1)
    return x / (x + 1)


def escenas(punto, anio, nube_max, n):
    import ee
    s2 = (ee.ImageCollection(COLECCION).filterBounds(punto).filterDate(f'{anio}-01-01', f'{anio + 1}-01-01')
          .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', nube_max)).sort('CLOUDY_PIXEL_PERCENTAGE').limit(n))
    return s2.aggregate_array('system:index').getInfo()


def ventana(indice, punto, lado_m):
    import ee
    imagen = ee.Image(f'{COLECCION}/{indice}')
    base = imagen.select('B2').projection()
    bandas = imagen.select(BANDAS).toFloat().resample('bilinear').reproject(base)
    nube = ee.Image(f'COPERNICUS/S2_CLOUD_PROBABILITY/{indice}').select('probability').toFloat().reproject(base)
    muestra = bandas.addBands(nube).toArray().sampleRectangle(punto.buffer(lado_m / 2), defaultValue=0)
    a = np.array(muestra.getInfo()['properties']['array'], dtype='float32')
    return a[:, :, :9], a[:, :, 9]


def punto_probabilidades(modelo, fila, anio, nube_max, n, lado_m):
    import ee
    import tensorflow as tf
    punto = ee.Geometry.Point([float(fila.lon), float(fila.lat)])
    probs, usadas = [], 0
    for indice in escenas(punto, anio, nube_max, n):
        imagen, nube = ventana(indice, punto, lado_m)
        h, w = imagen.shape[:2]
        if nube[h // 2, w // 2] > UMBRAL_NUBE:  # probabilidad de nube s2cloudless en el píxel del punto
            continue
        p = tf.nn.softmax(modelo(tf.expand_dims(tf.cast(normalizar(imagen), tf.float32), 0)))[0].numpy()
        probs.append(p[h // 2, w // 2])
        usadas += 1
    if not probs:
        return None
    return np.mean(probs, axis=0), usadas, np.bincount(np.argmax(probs, axis=1), minlength=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', choices=['isabela', 'fernandina'], required=True)
    parser.add_argument('--anio', type=int, default=2024)
    parser.add_argument('--nube-max', type=float, default=20)
    parser.add_argument('--escenas', type=int, default=8)
    parser.add_argument('--lado-m', type=float, default=640)
    parser.add_argument('--hilos', type=int, default=8)
    parser.add_argument('--limite', type=int, default=None, help='solo los primeros N puntos (prueba)')
    args = parser.parse_args()
    import ee
    import tensorflow as tf
    ee.Initialize(project=os.environ['EE_PROJECT'])
    modelo = tf.saved_model.load(str(RAIZ / 'results/models/pretrained/dynamicworld/forward'))
    maestra = pd.read_csv(RAIZ / f'data/reference/validacion/tabla_maestra_{args.isla}.csv')[['point_id', 'lon', 'lat']]
    if args.limite:
        maestra = maestra.head(args.limite)
    salida = RAIZ / f'results/metrics/dw_modelo_local/puntos_{args.isla}_{args.anio}.csv'
    hechos = pd.read_csv(salida) if salida.exists() else pd.DataFrame()
    pendientes = maestra[~maestra.point_id.isin(hechos.get('point_id', []))]

    def trabajo(fila):
        for intento in range(4):
            try:
                return fila.point_id, punto_probabilidades(modelo, fila, args.anio, args.nube_max, args.escenas, args.lado_m)
            except Exception as error:  # EE limita la tasa; reintentar y, si persiste, dejar el punto sin resultado
                time.sleep(2 ** intento)
                ultimo = error
        print(fila.point_id, 'falló:', repr(ultimo)[:120], file=sys.stderr, flush=True)
        return fila.point_id, 'error'

    filas, lote = [], 0
    with ThreadPoolExecutor(max_workers=args.hilos) as ejecutor:
        for point_id, r in ejecutor.map(trabajo, pendientes.itertuples()):
            if r == 'error':
                continue
            if r is None:
                filas.append({'point_id': point_id, 'n_escenas': 0})
            else:
                p, n, votos = r
                filas.append({'point_id': point_id, 'n_escenas': n, **{f'p{i}': float(p[i]) for i in range(9)},
                              'clase9_prob_media': int(p.argmax()), 'clase9_voto_modal': int(votos.argmax()),
                              'clase3_prob_media': int(A_TRES[p.argmax()]), 'clase3_voto_modal': int(A_TRES[votos.argmax()])})
            lote += 1
            if lote % 25 == 0:
                pd.concat([hechos, pd.DataFrame(filas)]).to_csv(salida, index=False)
                print(args.isla, lote, '/', len(pendientes), flush=True)
    pd.concat([hechos, pd.DataFrame(filas)]).to_csv(salida, index=False)
    print(args.isla, 'listo', len(filas), flush=True)


if __name__ == '__main__':
    main()
