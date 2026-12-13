"""Sensibilidad temporal de la destilación Dynamic World."""
import argparse
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import torch
import yaml

from .dw_cubo import RAIZ, entropia_votos, moda_anual
from .dw_datos import cargar_isla
from .dw_estudiante import entrenar
from .dw_evaluacion import metricas_bloques
from .dw_transferencia import zero_shot
from .metrics import accuracy_metrics
from .mlp import Standardizer


def mascara_tau_retenida(datos, umbrales, tau):
    """Reconstituye el filtro de entropía fijo y aplica la máscara temporal."""
    aceptada = np.zeros(len(datos['x']), dtype=bool)
    for anio in np.unique(datos['anio']):
        actual = datos['anio'] == anio
        with np.load(RAIZ / 'data/processed/dw_cubo' / f'san_cristobal_{anio}.npz') as cubo:
            votos = cubo['conteos']
            indices = datos['fila'][actual], datos['columna'][actual]
            moda = moda_anual(votos)[indices]
            entropia = entropia_votos(votos)[indices]
        limite = np.array([umbrales.get(str(c), -1) for c in moda])
        aceptada[actual] = entropia <= limite
    return aceptada & (datos['f_valid'] >= tau) & np.isin(datos['y'], [1, 2, 3])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', choices=['isabela', 'fernandina'], required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')
    umbrales = json.loads((RAIZ / 'results/metrics/dw_umbrales_entrenamiento.json').read_text())['umbrales']
    modelos = RAIZ / 'results/models'; metricas = RAIZ / 'results/metrics'
    archivos = [RAIZ / 'configs/dw_destilacion.yaml', RAIZ / 'configs/stage1b.yaml',
                RAIZ / 'results/models/dw_standardizer.json',
                RAIZ / 'results/metrics/dw_umbrales_entrenamiento.json',
                RAIZ / 'src/galapagos_fewshot/dw_sensibilidad.py']
    archivos += sorted(metricas.glob('dw_student_limpio_sce_*.json'))
    archivos += [RAIZ / f'results/stage1b_registro/particiones_{args.isla}.csv',
                 RAIZ / f'data/reference/referencias_{args.isla}_30m.tif',
                 RAIZ / f'data/reference/aoi_{args.isla}.geojson']
    for capa in ('elevacion', 'pendiente'):
        archivos.append(RAIZ / f'data/interim/dem30/{args.isla}_{capa}.tif')
    for carpeta in ('dw_cubo', 'dw_limpio'):
        archivos.append(RAIZ / f'data/processed/{carpeta}/{args.isla}_2024.npz')
    for temporada in ('calida', 'garua'):
        archivos.append(RAIZ / f'data/interim/1b/{args.isla}_2024_{temporada}.tif')
    h = hashlib.sha256()
    for ruta in archivos:
        if not ruta.is_file():
            raise FileNotFoundError(f'Falta entrada de sensibilidad: {ruta}')
        h.update(str(ruta.relative_to(RAIZ)).encode())
        with ruta.open('rb') as f:
            for trozo in iter(lambda: f.read(1024 * 1024), b''):
                h.update(trozo)
    huella = h.hexdigest()
    torch.set_num_threads(2)
    tr = cargar_isla('san_cristobal', etapa['anios']['entrenamiento'], 'entrenamiento', normalizador,
                     maximo_por_anio=etapa['muestreo']['px_entrenamiento_por_anio'])
    va = cargar_isla('san_cristobal', etapa['anios']['validacion'], 'validacion', normalizador)
    ev = cargar_isla(args.isla, [2024], 'evaluacion', normalizador)
    comun = np.isin(ev['referencia'], [1, 2, 3]) & np.isin(ev['cruda'], [1, 2, 3])
    if not comun.any():
        raise ValueError('Sin referencia común para sensibilidad')
    intervalo = etapa['evaluacion']['intervalos']
    for tau in cfg['escalera_tau']:
        mt = mascara_tau_retenida(tr, umbrales, tau)
        mv = mascara_tau_retenida(va, umbrales, tau)
        if not mt.any() or not mv.any():
            raise ValueError(f'Sin etiquetas para tau={tau}')
        for semilla in cfg['estudiante']['semillas'][:3]:
            nombre = f'dw_tau_{args.isla}_{int(round(tau * 100))}_{semilla}'
            salida = metricas / f'{nombre}.json'
            if salida.exists() and json.loads(salida.read_text()).get('hash') == huella:
                continue
            modelo, informe = entrenar(tr['x'][mt], tr['y'][mt], tr['peso'][mt],
                                       va['x'][mv], va['y'][mv], cfg['estudiante'], semilla, 'sce')
            with (modelos / f'{nombre}.pkl').open('wb') as f:
                pickle.dump(modelo, f)
            pred = zero_shot(modelo, ev['x'])
            met = metricas_bloques(ev['referencia'][comun], pred[comun], ev['bloque'][comun],
                                   intervalo['remuestreos'], intervalo['semilla'])
            estratos = {}
            corte = cfg['tau_principal']
            for nombre_estrato, mascara in (('bajo', ev['f_valid'] < corte), ('alto', ev['f_valid'] >= corte)):
                mascara &= np.isin(ev['referencia'], [1, 2, 3])
                if not mascara.any():
                    estratos[nombre_estrato] = None
                    continue
                valores = accuracy_metrics(ev['referencia'][mascara], pred[mascara], labels=[1, 2, 3])
                estratos[nombre_estrato] = {
                    'n': int(mascara.sum()), 'f1_macro': valores['f1_macro'],
                    'cobertura_dw_crudo': float(np.isin(ev['cruda'][mascara], [1, 2, 3]).mean()),
                    'cobertura_estudiante': 1.0}
            met.update(hash=huella, tau=tau, semilla=semilla, isla=args.isla,
                       cobertura_entrenamiento=float(mt.mean()), n_entrenamiento=int(mt.sum()),
                       n_validacion=int(mv.sum()), entrenamiento=informe, estratos=estratos)
            salida.write_text(json.dumps(met, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
            print(nombre, flush=True)


if __name__ == '__main__':
    main()
