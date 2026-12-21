"""U-Net sobre parches de ventanas temporales: el protocolo del anual (`rivales_cnn`) con las 8 variables de cada ventana."""
import argparse

import numpy as np
import torch

from . import resolucion_modelos as rm
from . import resolucion_piloto as rp
from .mlp import Standardizer
from .rivales_clasicos import configuracion
from .rivales_cnn import LADO, NOMBRES, ajustar_cnn, armar, crear

ENTRADAS = 8
LOTE_PREDICCION = 64


def clave_de_pixel(anio, ventana, fila, columna):
    return ((np.asarray(anio, dtype=np.int64) * 100 + ventana) * 100000 + fila) * 100000 + columna


def parches_de_ventanas(isla, anio, ventanas, grupo, estandarizador, marcados=None):
    """Parches densos por (ventana, bloque): entran todos los píxeles con entrada válida del grupo y Y vale la etiqueta de Dynamic World
    solo donde esa ventana tuvo votos y, si se da `marcados(indice_de_ventana, fila, columna) -> booleano`, solo en los píxeles marcados."""
    parches = []
    for franja_de_filas in rp.franjas_de_ventanas(isla, anio, ventanas, grupo, alineadas=True):
        for indice, (_, franja) in enumerate(franja_de_filas['ventanas']):
            dentro = franja['en_grupo']
            if not dentro.any():
                continue
            d = {'x': rp.estandarizar(estandarizador, franja['x'][dentro], 6), 'bloque': franja['bloque'][dentro], 'fila': franja['fila'][dentro],
                 'columna': franja['columna'][dentro], 'anio': np.zeros(int(dentro.sum()), dtype=np.int64)}
            armados = armar(d, franja['y'][dentro], None if marcados is None else marcados(indice, d['fila'], d['columna']))
            parches.append((armados['X'], armados['Y']))
    return {'X': np.concatenate([X for X, _ in parches]), 'Y': np.concatenate([Y for _, Y in parches])}


def parches_de_entrenamiento(nombre, estandarizador, detalle):
    """Parches de entrenamiento; la pérdida solo cuenta en los píxeles de la muestra (`detalle` de `datos_de_entrenamiento`)."""
    muestra = clave_de_pixel(detalle['anio'], detalle['ventana'], detalle['fila'], detalle['columna'])
    parches = [parches_de_ventanas('san_cristobal', anio, rp.ventanas_de_configuracion(nombre, anio), 'entrenamiento', estandarizador,
                                   lambda indice, fila, columna, anio=anio: np.isin(clave_de_pixel(anio, indice, fila, columna), muestra))
               for anio in rp.ANIOS_ENTRENAMIENTO]
    return {clave: np.concatenate([p[clave] for p in parches]) for clave in ('X', 'Y')}


def entrenar_cnn(nombre, semilla, modelos):
    """Entrena las U-Net con los mismos píxeles de pérdida que los modelos de píxel de esa semilla; devuelve estados de pesos."""
    cfg = configuracion()[0]
    x, _, muestreo, detalle = rp.datos_de_entrenamiento(nombre, semilla, detalle=True)
    estandarizador = Standardizer.fit(x[:, :6])
    tr = parches_de_entrenamiento(nombre, estandarizador, detalle)
    va = parches_de_ventanas('san_cristobal', rp.ANIO_VALIDACION, rp.ventanas_de_configuracion(nombre, rp.ANIO_VALIDACION), 'validacion', estandarizador)
    entrenados = {modelo: ajustar_cnn(modelo, semilla, tr, va, cfg, ENTRADAS) for modelo in modelos}
    return entrenados, estandarizador, {'n_entrenamiento': int(len(x)), 'muestreo': muestreo}


def predictor_cnn(red, estandarizador, dispositivo):
    """`f(franja) -> (n, 3)`: probabilidades de la U-Net en cada píxel, con los parches armados con los píxeles de la franja."""
    red = red.to(dispositivo).eval()

    def predecir(franja):
        n = len(franja['bloque'])
        d = {'x': rp.estandarizar(estandarizador, franja['x'], 6), 'bloque': franja['bloque'], 'fila': franja['fila'], 'columna': franja['columna'],
             'anio': np.zeros(n, dtype=np.int64)}
        parches = armar(d)
        probabilidades = np.empty((len(parches['X']), 3, LADO, LADO), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(probabilidades), LOTE_PREDICCION):
                lote = torch.as_tensor(parches['X'][i:i + LOTE_PREDICCION]).to(dispositivo)
                probabilidades[i:i + LOTE_PREDICCION] = torch.softmax(red(lote), 1).cpu().numpy()
        return probabilidades[parches['parche'], :, parches['r'], parches['c']]
    return predecir


def correr(nombre, semillas, modelos=NOMBRES):
    """Entrena las U-Net pendientes de una configuración y las evalúa con un recorrido por isla (franjas alineadas a los bloques)."""
    pendientes = [(m, s) for s in semillas for m in modelos if not rm.ruta_resultado(m, nombre, s).exists()]
    if not pendientes:
        return
    cfg = configuracion()[0]
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    rm.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    predictores, entrenamiento = {}, {}
    for semilla in sorted({s for _, s in pendientes}):
        entrenados, estandarizador, informe = entrenar_cnn(nombre, semilla, [m for m, s in pendientes if s == semilla])
        estandarizador.to_json(rm.CARPETA_MODELOS / f'{nombre}_s{semilla}_estandarizador.json')
        for modelo, (estado, info) in entrenados.items():
            torch.save(estado, rm.CARPETA_MODELOS / f'{modelo}_{nombre}_s{semilla}.pt')
            red = crear(modelo, cfg, ENTRADAS)
            red.load_state_dict(estado)
            predictores[(modelo, semilla)] = predictor_cnn(red, estandarizador, dispositivo)
            entrenamiento[(modelo, semilla)] = {**informe, **info}
    rm.evaluar_y_escribir(nombre, predictores, entrenamiento, alineadas=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, choices=rm.CONFIGURACIONES_TEMPORALES)
    parser.add_argument('--semillas', type=int, nargs='+', default=configuracion()[0]['cnn']['semillas'])
    parser.add_argument('--modelos', nargs='+', choices=NOMBRES, default=list(NOMBRES))
    args = parser.parse_args()
    correr(args.config, args.semillas, args.modelos)


if __name__ == '__main__':
    main()
