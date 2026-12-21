"""Prithvi-EO-2.0-300M-TL en el protocolo anual de las U-Net (plan 92c): dos cuadros (cálida y garúa), encoder congelado y cabeza entrenable."""
import argparse
import json

import numpy as np
import torch

from . import rivales_cnn
from .dw_cubo import RAIZ
from .resolucion_prithvi import CabezaPrithvi, Codificador, normalizador_de
from .rivales_clasicos import configuracion
from .rivales_cnn import FamiliaCNN, ajustar_cnn, armar, few_shot_cnn

CUADROS = 2
NOMBRE = 'prithvi'


def ajustables_cabeza(cabeza):
    """Few-shot: la convolución de clasificación y la afinidad de las normalizaciones, como en el decoder de las U-Net."""
    return list(cabeza.red[-1].parameters()) + [p for m in cabeza.modules() if isinstance(m, torch.nn.BatchNorm2d) for p in m.parameters(recurse=False)]


def familia_prithvi(codificador, cfg):
    """Entrada anual: x[:, :6] cálida y x[:, 6:12] garúa en reflectancia (sin estandarizar); los rasgos del encoder sustituyen a los parches."""
    normalizador = normalizador_de(cfg)

    def armar_rasgos(d, etiqueta=None, seleccion=None):
        x = d['x'].copy()
        for banda in (slice(0, 6), slice(6, 12)):
            x[:, banda] = normalizador(x[:, banda])
        parches = armar({**d, 'x': x}, etiqueta, seleccion)
        parches['X'] = codificador(parches['X'])
        return parches

    def cargar(nombre, semilla):
        cabeza = CabezaPrithvi(codificador.canales, cfg['prithvi']['ancho_cabeza'])
        cabeza.load_state_dict(torch.load(RAIZ / cfg['salidas']['modelos'] / f'{nombre}_{semilla}.pt', map_location='cpu'))
        return cabeza.eval()

    def few_shot(modelo, parches, referencia, indices, c, semilla, dispositivo):
        return few_shot_cnn(modelo, parches, referencia, indices, c, semilla, dispositivo, ajustables_de=ajustables_cabeza)

    return FamiliaCNN(lambda: None, armar_rasgos, cargar, few_shot)


def entrenar(codificador, semillas=None):
    """Entrena la cabeza con los mismos píxeles de pérdida que las U-Net del anual; los parches se codifican una sola vez."""
    from .dw_datos import cargar_isla
    cfg, _, etapa = configuracion()
    semillas = semillas or cfg['cnn']['semillas']
    salida_m, salida_r = RAIZ / cfg['salidas']['modelos'], RAIZ / cfg['salidas']['metricas']
    salida_m.mkdir(parents=True, exist_ok=True)
    salida_r.mkdir(parents=True, exist_ok=True)
    pendientes = [s for s in semillas if not (salida_r / f'entrenamiento_{NOMBRE}_{s}.json').exists()]
    if not pendientes:
        return
    seleccionado = cargar_isla('san_cristobal', etapa['anios']['entrenamiento'], 'entrenamiento', None,
                               maximo_por_anio=etapa['muestreo']['px_entrenamiento_por_anio'])
    completo = cargar_isla('san_cristobal', etapa['anios']['entrenamiento'], 'entrenamiento', None)
    validacion = cargar_isla('san_cristobal', etapa['anios']['validacion'], 'validacion', None)
    clave = lambda d: (d['anio'].astype('int64') * 100000 + d['fila']) * 100000 + d['columna']
    armar_rasgos = familia_prithvi(codificador, cfg).armar
    tr = armar_rasgos(completo, completo['cruda'], np.isin(clave(completo), clave(seleccionado)))
    va = armar_rasgos(validacion, validacion['cruda'])
    for semilla in pendientes:
        estado, info = ajustar_cnn(NOMBRE, semilla, tr, va, cfg, modelo=CabezaPrithvi(codificador.canales, cfg['prithvi']['ancho_cabeza']), aumentando=False)
        torch.save(estado, salida_m / f'{NOMBRE}_{semilla}.pt')
        (salida_r / f'entrenamiento_{NOMBRE}_{semilla}.json').write_text(json.dumps({'modelo': NOMBRE, 'semilla': semilla, **info}, indent=2) + '\n')
        print(NOMBRE, semilla, f"{info['segundos']:.0f} s, F1 val {info['mejor_f1_validacion']:.3f}, época {info['mejor_epoca']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='orden', required=True)
    sub.add_parser('entrenar')
    v = sub.add_parser('evaluar')
    v.add_argument('--isla', choices=['isabela', 'fernandina'], required=True)
    sub.add_parser('puntos')
    args = parser.parse_args()
    cfg = configuracion()[0]
    codificador = Codificador(cfg, 'cuda' if torch.cuda.is_available() else 'cpu', CUADROS)
    if args.orden == 'entrenar':
        entrenar(codificador)
    elif args.orden == 'evaluar':
        rivales_cnn.evaluar(args.isla, [NOMBRE], familia_prithvi(codificador, cfg))
    else:
        rivales_cnn.puntos_ciegos([NOMBRE], familia_prithvi(codificador, cfg))


if __name__ == '__main__':
    main()
