"""Concordancia con Dynamic World en prueba y transferencia de 2024."""
import copy
import datetime
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import log_loss
from torch import nn

from .baselines import make_knn, make_xgb
from .entrenar_dw import (CLASES, cargar_datos, construir_muestras,
                          metricas_validacion, muestrear_estratificado)
from .mlp import CompactMLP, Standardizer, predict_proba


def resumir_semillas(resultados):
    resumen = {}
    for clave in resultados[0]:
        valores = [r[clave] for r in resultados]
        if all(isinstance(v, dict) for v in valores):
            resumen[clave] = resumir_semillas(valores)
        elif all(v is None for v in valores):
            resumen[clave] = None
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in valores):
            resumen[clave] = {'media': float(np.mean(valores)), 'desviacion_estandar': float(np.std(valores))}
    return resumen


def concordancia(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    if not len(y) or y.shape != pred.shape or not np.isin(y, CLASES).all() or not np.isin(pred, CLASES).all():
        raise ValueError('Se requieren etiquetas y predicciones válidas y no vacías')
    probabilidades = (pred[:, None] == np.asarray(CLASES)).astype(float)
    resultado = metricas_validacion(y, probabilidades)
    resultado.pop('log_loss')
    return resultado


def linea_base(y_entrenamiento, n):
    clases, conteos = np.unique(y_entrenamiento, return_counts=True)
    if not len(clases) or not np.isin(clases, CLASES).all():
        raise ValueError('Etiquetas de entrenamiento inválidas')
    return np.full(n, clases[np.argmax(conteos)], dtype=int)


def bootstrap_por_bloques(bloques, remuestreos, semilla):
    if not bloques or remuestreos <= 0 or not any(len(y) for y, _ in bloques):
        raise ValueError('Se requieren bloques con píxeles y remuestreos positivos')
    rng = np.random.default_rng(semilla)
    muestras = {'f1_macro': [], 'kappa': [], 'recall_por_clase': []}
    vacios = 0
    for _ in range(remuestreos):
        indices = rng.integers(len(bloques), size=len(bloques))
        y = np.concatenate([bloques[i][0] for i in indices])
        pred = np.concatenate([bloques[i][1] for i in indices])
        if not len(y):
            vacios += 1
            continue
        met = concordancia(y, pred)
        for clave in muestras:
            if met[clave] is not None:
                muestras[clave].append(met[clave])
    intervalos = {clave: (np.percentile(valores, [2.5, 97.5], axis=0).tolist() if valores else None)
                  for clave, valores in muestras.items()}
    intervalos['remuestreos_sin_pixeles'] = vacios
    intervalos['remuestreos_kappa_definida'] = len(muestras['kappa'])
    return intervalos


def evaluar_probabilidades(bloques, predecir, intervalos):
    pares = [(y, predecir(x) if len(y) else np.empty((0, len(CLASES)))) for x, y in bloques]
    y = np.concatenate([a for a, _ in pares])
    prob = np.concatenate([b for _, b in pares])
    resultado = metricas_validacion(y, prob)
    rng = np.random.default_rng(intervalos['semilla'])
    muestras = {k: [] for k in ('f1_macro', 'kappa', 'balanced_accuracy', 'auc_macro')}
    por_clase = {str(c): {k: [] for k in ('precision', 'recall', 'f1')} for c in CLASES}
    for _ in range(intervalos['remuestreos']):
        indices = rng.integers(len(pares), size=len(pares))
        seleccion = [pares[i] for i in indices if len(pares[i][0])]
        if not seleccion:
            continue
        yy = np.concatenate([b[0] for b in seleccion])
        pp = np.concatenate([b[1] for b in seleccion])
        met = metricas_validacion(yy, pp)
        for clave in muestras:
            if met[clave] is not None:
                muestras[clave].append(met[clave])
        for clase in por_clase:
            for metrica in por_clase[clase]:
                valor = met['por_clase'][clase][metrica]
                if valor is not None:
                    por_clase[clase][metrica].append(valor)
    resultado['intervalos_95'] = {k: np.percentile(v, [2.5, 97.5]).tolist() if v else None
                                  for k, v in muestras.items()}
    resultado['intervalos_95']['por_clase'] = {c: {k: np.percentile(v, [2.5, 97.5]).tolist() if v else None
                                                    for k, v in metricas.items()}
                                                  for c, metricas in por_clase.items()}
    for clase, metricas in por_clase.items():
        resultado['intervalos_95']['por_clase'][clase]['remuestreos_validos'] = len(metricas['f1'])
    return resultado


def guardar_artefactos_validacion(raiz, carpeta, modelos, intervalos, semilla):
    carpeta = Path(carpeta)
    destino = carpeta / 'validacion_2023'
    destino.mkdir(parents=True, exist_ok=True)
    bloques, ids, filas, columnas = [], [], [], []
    for ruta in sorted((Path(raiz) / 'validacion' / '2023').glob('bloque_*.npz')):
        with np.load(ruta, allow_pickle=False) as datos:
            if int(datos['anio']) != 2023:
                raise ValueError(f'Año incompatible en {ruta}')
            entradas, etiquetas = datos['entradas'], datos['etiquetas']
            x, y, _ = construir_muestras(entradas, etiquetas)
            mascara = (np.isin(etiquetas[0], CLASES) & (etiquetas[0] == etiquetas[1])
                       & np.isfinite(entradas).all(axis=(0, 1)))
            fila, columna = np.nonzero(mascara)
            bloques.append((x, y))
            ids.extend([ruta.stem] * len(y))
            filas.extend(fila)
            columnas.extend(columna)
    if not bloques or not any(len(y) for _, y in bloques):
        raise ValueError('Sin píxeles válidos de validación 2023')
    y = np.concatenate([yy for _, yy in bloques])
    metricas = {}
    for nombre, (predecir, tamano, entrenamiento_s, memoria_mb) in modelos.items():
        inicio = time.perf_counter()
        probabilidades = [predecir(x) if len(yy) else np.empty((0, len(CLASES))) for x, yy in bloques]
        inferencia = (time.perf_counter() - inicio) * 1e9 / len(y)
        proba = np.concatenate(probabilidades)
        pred = np.asarray(CLASES)[proba.argmax(axis=1)]
        np.savez_compressed(destino / f'{nombre}.npz', y_true=y, y_pred=pred, proba=proba,
                            bloque=np.asarray(ids), fila=np.asarray(filas), columna=np.asarray(columnas))
        pares = [(p, yy) for p, (_, yy) in zip(probabilidades, bloques)]
        resultado = evaluar_probabilidades(pares, lambda p: p, intervalos)
        resultado.update(accuracy=float(np.mean(y == pred)), inferencia_ms_millon=inferencia,
                         tamano_modelo_bytes=tamano, memoria_pico_mb=memoria_mb,
                         tiempo_entrenamiento_s=entrenamiento_s,
                         memoria_metodo='Pico acumulado RSS del proceso hasta terminar el entrenamiento, sin memoria GPU',
                         inferencia_metodo='Tiempo de predicción de los bloques de 2023, extrapolado a un millón de píxeles',
                         tamano_metodo='Bytes de pickle del modelo; MLP incluye el normalizador',
                         bootstrap=intervalos)
        metricas[nombre] = resultado
    with (carpeta / 'metricas_2023.json').open('w') as archivo:
        json.dump(metricas, archivo, indent=2, ensure_ascii=False, allow_nan=False)
    versiones = {}
    for paquete in ('torch', 'scikit-learn', 'xgboost', 'imbalanced-learn', 'SciencePlots'):
        try:
            versiones[paquete] = importlib.metadata.version(paquete)
        except importlib.metadata.PackageNotFoundError:
            versiones[paquete] = None
    entorno = {'python': platform.python_version(), **versiones, 'cpu': platform.processor() or platform.machine(),
               'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               'ram_bytes': os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'),
               'semilla': semilla, 'fecha': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with (carpeta / 'entorno.json').open('w') as archivo:
        json.dump(entorno, archivo, indent=2, ensure_ascii=False, allow_nan=False)


def evaluar_con_mascara_oceano(bloques, predecir, intervalos, mascara=None):
    suplemento = evaluar_probabilidades(bloques, predecir, intervalos)
    if mascara is None:
        return {'mascara_aplicada': False, 'principal_sin_oceano': None,
                'suplemento_con_oceano': suplemento}
    mascara = np.asarray(mascara)
    if mascara.dtype != np.bool_ or mascara.ndim != 1 or len(mascara) != sum(len(y) for _, y in bloques):
        raise ValueError('La máscara debe ser booleana y corresponder a los píxeles retenidos')
    filtrados, inicio = [], 0
    for x, y in bloques:
        conservar = ~mascara[inicio:inicio + len(y)]
        filtrados.append((x[conservar], y[conservar]))
        inicio += len(y)
    if not any(len(y) for _, y in filtrados):
        raise ValueError('La máscara excluye todos los píxeles')
    return {'mascara_aplicada': True,
            'principal_sin_oceano': evaluar_probabilidades(filtrados, predecir, intervalos),
            'suplemento_con_oceano': suplemento}


def cargar_bloques(ruta):
    rutas = sorted(Path(ruta).glob('bloque_*.npz'))
    if not rutas:
        raise FileNotFoundError(f'Sin bloques en {ruta}')
    bloques, total = [], 0
    for archivo in rutas:
        with np.load(archivo, allow_pickle=False) as datos:
            if int(datos['anio']) != 2024:
                raise ValueError(f'Año incompatible en {archivo}')
            x, y, _ = construir_muestras(datos['entradas'], datos['etiquetas'])
            total += datos['etiquetas'][0].size
            bloques.append((x, y))
    retenidos = sum(len(y) for _, y in bloques)
    if not retenidos:
        raise ValueError(f'Sin píxeles válidos en {ruta}')
    return bloques, retenidos / total


def entrenar_mlp(x, y, xv, yv, parametros, cfg, semilla):
    normalizador = Standardizer.fit(x)
    x, xv = normalizador(x), normalizador(xv)
    torch.manual_seed(semilla)
    modelo = CompactMLP(in_dim=x.shape[1], h1=parametros['capas'][0], h2=parametros['capas'][1],
                        n_classes=len(CLASES), act=cfg['activacion'], dropout=parametros['dropout'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    modelo.to(device)
    conteos = np.bincount(y - 1, minlength=len(CLASES))
    presentes = conteos > 0
    pesos = np.zeros(len(CLASES), dtype=np.float32)
    pesos[presentes] = np.minimum(len(y) / (presentes.sum() * conteos[presentes]), 10)
    perdida = nn.CrossEntropyLoss(weight=torch.tensor(pesos, device=device))
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=parametros['tasa_aprendizaje'], weight_decay=parametros['decaimiento'])
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    yt = torch.tensor(y - 1, dtype=torch.long, device=device)
    generador = torch.Generator().manual_seed(semilla)
    mejor, estado, malas = float('inf'), None, 0
    for _ in range(cfg['epocas_max']):
        modelo.train()
        for lote in torch.randperm(len(y), generator=generador).to(device).split(1024):
            optimizador.zero_grad()
            loss = perdida(modelo(xt[lote]), yt[lote])
            loss.backward()
            optimizador.step()
        val = log_loss(yv, predict_proba(modelo, xv, device=device), labels=CLASES)
        if val < mejor:
            mejor, estado, malas = val, copy.deepcopy(modelo.state_dict()), 0
        else:
            malas += 1
            if malas >= cfg['paciencia']:
                break
    modelo.load_state_dict(estado)
    return lambda datos: np.asarray(CLASES)[predict_proba(modelo, normalizador(datos), device=device).argmax(axis=1)]


def entrenar_modelos(x, y, xv, yv, configuraciones, cfg):
    semilla = cfg['semilla_base']
    p = configuraciones['mlp']
    modelos = {'mlp': entrenar_mlp(x, y, xv, yv, p, cfg['mlp'], semilla)}
    p = configuraciones['knn']
    knn = make_knn(p['k'])
    knn[-1].set_params(weights=p['pesos'])
    knn.fit(x, y)
    modelos['knn'] = knn.predict
    p = configuraciones['xgboost']
    xgb = make_xgb(seed=semilla, n_estimators=p['arboles'], max_depth=p['profundidad'], learning_rate=p['tasa_aprendizaje'])
    xgb.fit(x, y)
    modelos['xgboost'] = xgb.predict
    return modelos


def evaluar(bloques, predecir, intervalos):
    pares = [(y, predecir(x) if len(y) else np.empty(0, dtype=int)) for x, y in bloques]
    y = np.concatenate([a for a, _ in pares])
    pred = np.concatenate([b for _, b in pares])
    return {**concordancia(y, pred), 'intervalos_95': bootstrap_por_bloques(pares, intervalos['remuestreos'], intervalos['semilla'])}


def guardar_figuras(escenarios, carpeta):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    for nombre, escenario in escenarios.items():
        fig, axs = plt.subplots(1, 3, figsize=(12, 4))
        for ax, (modelo, resultado) in zip(axs, escenario['modelos'].items()):
            matriz = np.asarray(resultado['matriz_confusion'])
            ax.imshow(matriz, cmap='Blues')
            for (i, j), valor in np.ndenumerate(matriz):
                ax.text(j, i, str(valor), ha='center', va='center', color='white' if valor > matriz.max() / 2 else 'black')
            ax.set(title=modelo, xlabel='Predicción', ylabel='Dynamic World', xticks=range(len(CLASES)), yticks=range(len(CLASES)), xticklabels=CLASES, yticklabels=CLASES)
        fig.tight_layout()
        fig.savefig(carpeta / f'evaluacion_dw_matriz_{nombre}.png')
        plt.close(fig)
    fig, ax = plt.subplots()
    posiciones = 0
    for escenario, datos in escenarios.items():
        for modelo, resultado in datos['modelos'].items():
            intervalo = resultado['intervalos_95']['f1_macro']
            if intervalo is not None:
                ax.plot([intervalo[0], intervalo[1]], [posiciones, posiciones], color='C0')
            ax.plot(resultado['f1_macro'], posiciones, 'o', color='C0')
            ax.text(0, posiciones, f'{escenario}: {modelo}', va='bottom')
            posiciones += 1
    ax.set(xlabel='F1 macro (intervalo 95 %)', yticks=[], xlim=(0, 1))
    fig.tight_layout()
    fig.savefig(carpeta / 'evaluacion_dw_f1_intervalos.png')
    plt.close(fig)


def main():
    import argparse
    import importlib.metadata
    import platform
    import time
    from .costo_modelos import costo_xgboost, flops_knn, flops_mlp, tiempo_inferencia
    from .entrenar_dw import _entrenar_mlp, _probabilidades
    from .mlp import n_params

    parser = argparse.ArgumentParser()
    parser.add_argument('--salida', type=Path, default=Path('results/preliminar'))
    parser.add_argument('--mascara-oceano', type=Path,
                        help='Archivo .npy booleano en el orden de los píxeles retenidos de Isabela')
    args = parser.parse_args()

    raiz = Path(__file__).resolve().parents[2]
    with (raiz / 'configs/stage1b.yaml').open() as archivo:
        cfg = yaml.safe_load(archivo)
    carpeta = args.salida
    with (carpeta / 'entrenamiento_multianio.json').open() as archivo:
        seleccion = json.load(archivo)
    parametros = {n: seleccion['modelos'][n]['seleccion']['parametros'] for n in ('mlp', 'knn', 'xgboost')}
    entrenamiento, validacion = cargar_datos(raiz / 'data/interim/entrenamiento', seleccion['anios_entrenamiento'])
    muestras = {nombre: muestrear_estratificado(entrenamiento[0], entrenamiento[1], entrenamiento[3],
                                               maximo=maximo, semilla=0)[:2]
                for nombre, maximo in cfg['muestreo']['maximo_por_modelo'].items()}
    x, y = muestras['mlp']
    xv, yv = validacion[:2]
    normalizador = Standardizer.fit(x)
    modelos, tiempos, mlps = {}, {}, []
    for semilla in cfg['mlp']['semillas_final']:
        inicio = time.perf_counter()
        _, _, modelo = _entrenar_mlp(normalizador(x), y, normalizador(xv), yv,
                                      parametros['mlp'], cfg['mlp'], semilla, devolver_modelo=True)
        tiempos.setdefault('mlp', []).append(time.perf_counter() - inicio)
        modelo.to('cpu')
        mlps.append(modelo)
    modelos['mlp'] = [lambda datos, m=m: predict_proba(m, normalizador(datos), device='cpu') for m in mlps]
    p = parametros['knn']
    knn = make_knn(p['k'])
    knn[-1].set_params(weights=p['pesos'])
    inicio = time.perf_counter()
    x_knn, y_knn = muestras['knn']
    knn.fit(x_knn, y_knn)
    tiempos['knn'] = time.perf_counter() - inicio
    modelos['knn'] = [lambda datos: _probabilidades(knn, datos, knn[-1].classes_)]
    p = parametros['xgboost']
    xgb = make_xgb(seed=cfg['semilla_base'], n_estimators=p['arboles'], max_depth=p['profundidad'], learning_rate=p['tasa_aprendizaje'])
    inicio = time.perf_counter()
    xgb.fit(*muestras['xgboost'])
    tiempos['xgboost'] = time.perf_counter() - inicio
    modelos['xgboost'] = [lambda datos: _probabilidades(xgb.model, datos, xgb.classes_)]
    rutas = {'san_cristobal_prueba_2024': 'san_cristobal/prueba/2024',
             'isabela_evaluacion_2024': 'isabela/evaluacion/2024'}
    escenarios, muestra_costo = {}, None
    mascara_oceano = np.load(args.mascara_oceano, allow_pickle=False) if args.mascara_oceano else None
    for nombre, ruta in rutas.items():
        bloques, fraccion = cargar_bloques(raiz / 'data/interim/evaluacion' / ruta)
        if muestra_costo is None:
            muestra_costo = np.concatenate([xx for xx, _ in bloques if len(xx)])
        resultados = {}
        for nombre_modelo, predictores in modelos.items():
            corridas = [(evaluar_con_mascara_oceano(bloques, pred, cfg['evaluacion']['intervalos'], mascara_oceano)
                         if nombre == 'isabela_evaluacion_2024' else
                         evaluar_probabilidades(bloques, pred, cfg['evaluacion']['intervalos'])) for pred in predictores]
            resultados[nombre_modelo] = ({'semillas': [{'semilla': semilla, **r} for semilla, r in zip(cfg['mlp']['semillas_final'], corridas)],
                                         'resumen_semillas': resumir_semillas(corridas)}
                                        if nombre_modelo == 'mlp' else corridas[0])
        clase = int(linea_base(y, 1)[0])
        base = lambda datos: np.tile(np.asarray(CLASES) == clase, (len(datos), 1)).astype(float)
        escenarios[nombre] = {'fraccion_retenida': fraccion, 'n_bloques': len(bloques),
                              'n_pixeles': sum(len(etiquetas) for _, etiquetas in bloques),
                              'modelos': resultados,
                              'linea_base': (evaluar_con_mascara_oceano(bloques, base, cfg['evaluacion']['intervalos'], mascara_oceano)
                                             if nombre == 'isabela_evaluacion_2024' else
                                             evaluar_probabilidades(bloques, base, cfg['evaluacion']['intervalos']))}
    costos = {'mlp': {'parametros': n_params(mlps[0]), 'flops_por_pixel': flops_mlp(mlps[0]), 'segundos_entrenamiento': tiempos['mlp']},
              'knn': {'muestras_almacenadas': len(y_knn), 'flops_por_pixel': flops_knn(len(y_knn), x_knn.shape[1]), 'segundos_entrenamiento': tiempos['knn']},
              'xgboost': {**costo_xgboost(xgb, parametros['xgboost']['profundidad']), 'segundos_entrenamiento': tiempos['xgboost']}}
    for nombre, predictores in modelos.items():
        costos[nombre]['inferencia_cpu'] = tiempo_inferencia(predictores[0], muestra_costo)
    hiper = {'mlp': {**parametros['mlp'], 'optimizador': 'AdamW', 'planificador': 'none',
                     'tamano_lote': 1024, 'epocas_maximas': cfg['mlp']['epocas_max'],
                     'paro_temprano_paciencia': cfg['mlp']['paciencia'], 'perdida': 'CrossEntropyLoss ponderada',
                     'tamano_entrada': x.shape[1], 'semillas': cfg['mlp']['semillas_final']},
             'knn': knn.get_params(), 'xgboost': xgb.model.get_params()}
    # Los parámetros de sklearn incluyen objetos; guardar su representación textual.
    hiper['knn'] = {k: v if isinstance(v, (str, int, float, bool, type(None))) else str(v) for k, v in hiper['knn'].items()}
    hiper['xgboost'] = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                           for k, v in hiper['xgboost'].items()}
    versiones = {}
    for paquete in ('torch', 'scikit-learn', 'xgboost', 'matplotlib', 'SciencePlots'):
        try:
            versiones[paquete] = importlib.metadata.version(paquete)
        except importlib.metadata.PackageNotFoundError:
            versiones[paquete] = None
    entorno = {'python': platform.python_version(), 'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, **versiones}
    salida = {'clases': list(CLASES), 'configuracion': parametros, 'anios_entrenamiento': seleccion['anios_entrenamiento'],
              'clase_mayoritaria_entrenamiento': int(linea_base(y, 1)[0]),
              'bootstrap': cfg['evaluacion']['intervalos'], 'escenarios': escenarios}
    for nombre, datos in [('evaluacion_multianio.json', salida), ('costos_modelos.json', costos),
                          ('hiperparametros.json', hiper), ('entorno_evaluacion.json', entorno)]:
        with (carpeta / nombre).open('x') as archivo:
            json.dump(datos, archivo, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    main()
