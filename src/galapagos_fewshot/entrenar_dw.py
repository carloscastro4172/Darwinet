"""Entrenamiento Landsat con etiquetas Dynamic World y validación temporal 2023."""
import copy
import csv
import itertools
import json
import pickle
import resource
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from sklearn.metrics import (log_loss, recall_score, precision_recall_fscore_support,
                             balanced_accuracy_score, roc_auc_score)
from torch import nn

from .baselines import make_knn, make_xgb
from .metrics import accuracy_metrics
from .mlp import CompactMLP, Standardizer, predict_proba

CLASES = (1, 2, 3)


def construir_muestras(entradas, etiquetas):
    entradas, etiquetas = np.asarray(entradas), np.asarray(etiquetas)
    if entradas.ndim != 4 or entradas.shape[:2] != (2, 6) or etiquetas.shape != (2, *entradas.shape[2:]):
        raise ValueError('Formas esperadas: entradas (2, 6, alto, ancho), etiquetas (2, alto, ancho)')
    x = entradas.reshape(12, -1).T
    y = etiquetas.reshape(2, -1)
    mascara = np.isin(y[0], CLASES) & (y[0] == y[1]) & np.isfinite(x).all(axis=1)
    return x[mascara].astype(np.float32), y[0, mascara].astype(int), float(mascara.mean())


def muestrear_estratificado(x, y, anios=None, maximo=None, semilla=0):
    x, y = np.asarray(x), np.asarray(y)
    if anios is None:
        raise ValueError('Se requiere el año de cada píxel')
    anios = np.asarray(anios)
    if anios.ndim != 1 or len(anios) != len(y) or len(x) != len(y):
        raise ValueError('El año debe corresponder a cada píxel')
    grupos = [(a, c, np.flatnonzero((anios == a) & (y == c)))
              for a in np.unique(anios) for c in np.unique(y[anios == a])]
    if maximo is not None and (not isinstance(maximo, int) or isinstance(maximo, bool) or maximo < len(grupos)):
        raise ValueError('El máximo debe permitir una muestra por clase y año')
    objetivo = len(y) if maximo is None else min(maximo, len(y))

    def repartir(conteos, minimo, total):
        cuotas = conteos * (total / conteos.sum())
        cantidades = np.maximum(minimo, np.floor(cuotas).astype(int))
        while cantidades.sum() < total:
            i = np.argmax(np.where(cantidades < conteos, cuotas - cantidades, -np.inf))
            cantidades[i] += 1
        while cantidades.sum() > total:
            i = np.argmax(np.where(cantidades > minimo, cantidades - cuotas, -np.inf))
            cantidades[i] -= 1
        return cantidades

    rng = np.random.default_rng(semilla)
    indices = []
    años = np.unique(anios)
    conteos = np.array([np.sum(anios == a) for a in años])
    minimos = np.array([sum(a == grupo[0] for grupo in grupos) for a in años])
    cantidades = repartir(conteos, minimos, objetivo) if len(y) else []
    registro = {}
    for anio, cantidad in zip(años, cantidades):
        estratos = [(c, idx) for a, c, idx in grupos if a == anio]
        cuotas = repartir(np.array([len(idx) for _, idx in estratos]), 1, cantidad)
        registro[str(anio)] = {}
        for (clase, idx), n in zip(estratos, cuotas):
            registro[str(anio)][str(clase)] = {'antes': len(idx), 'despues': int(n)}
            indices.extend(rng.choice(idx, n, replace=False))
    if objetivo == len(y):
        return x, y, registro
    indices = np.asarray(indices, dtype=int)
    rng.shuffle(indices)
    return x[indices], y[indices], registro


def construir_rejillas(cfg):
    m, k, x = cfg['mlp']['rejilla'], cfg['knn'], cfg['xgboost']
    return {
        'mlp': [dict(capas=c, dropout=d, tasa_aprendizaje=t, decaimiento=w)
                for c, d, t, w in itertools.product(m['capas'], m['dropout'], m['tasa_aprendizaje'], m['decaimiento'])],
        'knn': [dict(k=n, pesos=p) for n, p in itertools.product(k['k'], k['pesos'])],
        'xgboost': [dict(profundidad=p, tasa_aprendizaje=t, arboles=a)
                    for p, t, a in itertools.product(x['profundidad'], x['tasa_aprendizaje'], x['arboles'])],
    }


def seleccionar_mejor(resultados):
    return min(resultados, key=lambda r: r['log_loss'])


def metricas_validacion(y, probabilidades):
    pred = np.asarray(CLASES)[np.argmax(probabilidades, axis=1)]
    metricas = accuracy_metrics(y, pred, labels=CLASES)
    kappa = metricas['kappa']
    precision, recall, f1, soporte = precision_recall_fscore_support(y, pred, labels=CLASES, zero_division=0)
    faltantes = sorted(set(CLASES) - set(y))
    auc = None if faltantes else float(roc_auc_score(y, probabilidades, labels=CLASES, multi_class='ovr', average='macro'))
    return {'auc_macro': auc, 'auc_causa': f'Clases ausentes: {faltantes}' if faltantes else None,
            'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'por_clase': {str(c): {'precision': float(p) if n else None, 'recall': float(r) if n else None,
                                   'f1': float(f) if n else None, 'soporte': int(n),
                                   'causa': None if n else 'Clase ausente en la referencia'}
                          for c, p, r, f, n in zip(CLASES, precision, recall, f1, soporte)},
            'f1_macro': metricas['f1_macro'], 'kappa': kappa if np.isfinite(kappa) else None,
            'recall_por_clase': recall_score(y, pred, labels=CLASES, average=None, zero_division=0).tolist(),
            'matriz_confusion': metricas['confusion'],
            'log_loss': float(log_loss(y, probabilidades, labels=CLASES))}


def cargar_datos(raiz, anios=None):
    anios = (2017, 2019) if anios is None else tuple(anios)
    if not anios or any(a in {2015, 2021, 2023, 2024, 2025} for a in anios):
        raise ValueError(f'Año de entrenamiento prohibido o lista vacía: {anios}')
    raiz = Path(raiz)
    grupos = []
    for grupo, anios in [('entrenamiento', anios), ('validacion', (2023,))]:
        xs, ys, años_pixel, retenidos, total = [], [], [], 0, 0
        for anio in anios:
            rutas = sorted((raiz / grupo / str(anio)).glob('bloque_*.npz'))
            if not rutas:
                raise FileNotFoundError(f'Sin bloques de {grupo} para {anio}')
            for ruta in rutas:
                with np.load(ruta, allow_pickle=False) as datos:
                    if int(datos['anio']) != anio:
                        raise ValueError(f'Año incompatible en {ruta}')
                    entradas, etiquetas = datos['entradas'], datos['etiquetas']
                    x, y, _ = construir_muestras(entradas, etiquetas)
                    total += etiquetas[0].size
                    retenidos += len(y)
                    xs.append(x)
                    ys.append(y)
                años_pixel.append(np.full(len(y), anio))
        x, y = np.concatenate(xs), np.concatenate(ys)
        if not len(y):
            raise ValueError(f'Sin píxeles válidos en {grupo}')
        grupos.append((x, y, retenidos / total, np.concatenate(años_pixel)))
    return tuple(grupos)


def pesos_clase(y, ponderar=True):
    if not ponderar:
        return np.ones(len(CLASES), dtype=np.float32)
    conteos = np.bincount(y - 1, minlength=len(CLASES))
    presentes = conteos > 0
    pesos = np.zeros(len(CLASES), dtype=np.float32)
    pesos[presentes] = np.minimum(len(y) / (presentes.sum() * conteos[presentes]), 10)
    return pesos


def seleccionar_temporada(x, temporada):
    return x[:, {'calida': slice(0, 6), 'garua': slice(6, 12)}[temporada]]


def _entrenar_mlp(x, y, xv, yv, parametros, cfg, semilla, ponderar=True, devolver_modelo=False):
    torch.manual_seed(semilla)
    model = CompactMLP(in_dim=x.shape[1], h1=parametros['capas'][0], h2=parametros['capas'][1],
                       n_classes=len(CLASES), act=cfg['activacion'], dropout=parametros['dropout'])
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    pesos = pesos_clase(y, ponderar)
    perdida = nn.CrossEntropyLoss(weight=torch.tensor(pesos, device=device))
    optimizador = torch.optim.AdamW(model.parameters(), lr=parametros['tasa_aprendizaje'], weight_decay=parametros['decaimiento'])
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    yt = torch.tensor(y - 1, dtype=torch.long, device=device)
    generador = torch.Generator().manual_seed(semilla)
    historial, mejor, estado, malas = [], float('inf'), None, 0
    for epoca in range(cfg['epocas_max']):
        model.train()
        orden = torch.randperm(len(y), generator=generador).to(device)
        total = 0.0
        for lote in orden.split(1024):
            optimizador.zero_grad()
            loss = perdida(model(xt[lote]), yt[lote])
            loss.backward()
            optimizador.step()
            total += loss.item() * len(lote)
        probabilidades = predict_proba(model, xv, device=device)
        val = log_loss(yv, probabilidades, labels=CLASES)
        prob_train = predict_proba(model, x, device=device)
        historial.append({'epoca': epoca + 1, 'perdida_entrenamiento': total / len(y), 'log_loss_validacion': float(val),
                          'exactitud_entrenamiento': float(np.mean(np.asarray(CLASES)[prob_train.argmax(axis=1)] == y)),
                          'exactitud_validacion': float(np.mean(np.asarray(CLASES)[probabilidades.argmax(axis=1)] == yv))})
        if val < mejor:
            mejor, estado, malas = val, copy.deepcopy(model.state_dict()), 0
        else:
            malas += 1
            if malas >= cfg['paciencia']:
                break
    model.load_state_dict(estado)
    resultado = (predict_proba(model, xv, device=device), historial)
    return (*resultado, model) if devolver_modelo else resultado


def _probabilidades(modelo, x, clases):
    p = modelo.predict_proba(x)
    resultado = np.zeros((len(x), len(CLASES)))
    for i, clase in enumerate(clases):
        resultado[:, CLASES.index(int(clase))] = p[:, i]
    return resultado / resultado.sum(axis=1, keepdims=True)


def ejecutar_rejillas(x, y, xv, yv, cfg, muestras_por_modelo=None):
    if len(np.unique(y)) < 2:
        raise ValueError('Se requieren al menos dos clases de entrenamiento')
    semilla = cfg['semilla_base']
    resultados = {}
    for nombre, rejilla in construir_rejillas(cfg).items():
        x_modelo, y_modelo = muestras_por_modelo[nombre] if muestras_por_modelo is not None else (x, y)
        normalizador = Standardizer.fit(x_modelo)
        xn, xvn = normalizador(x_modelo), normalizador(xv)
        resultados[nombre] = []
        for parametros in rejilla:
            historia = None
            if nombre == 'mlp':
                probabilidades, historia = _entrenar_mlp(xn, y_modelo, xvn, yv, parametros, cfg['mlp'], semilla)
            elif nombre == 'knn':
                if parametros['k'] > len(y_modelo):
                    raise ValueError('Hay menos muestras de entrenamiento que vecinos solicitados')
                modelo = make_knn(parametros['k'])
                modelo[-1].set_params(weights=parametros['pesos'])
                modelo.fit(x_modelo, y_modelo)
                probabilidades = _probabilidades(modelo, xv, modelo[-1].classes_)
            else:
                modelo = make_xgb(seed=semilla, n_estimators=parametros['arboles'], max_depth=parametros['profundidad'], learning_rate=parametros['tasa_aprendizaje'])
                modelo.classes_ = np.unique(y_modelo)
                modelo.model.set_params(eval_metric='mlogloss' if len(modelo.classes_) > 2 else 'logloss')
                modelo.model.fit(x_modelo, np.searchsorted(modelo.classes_, y_modelo), eval_set=[(x_modelo, np.searchsorted(modelo.classes_, y_modelo)), (xv, np.searchsorted(modelo.classes_, yv))], verbose=False)
                historia = modelo.model.evals_result()
                probabilidades = _probabilidades(modelo.model, xv, modelo.classes_)
            met = metricas_validacion(yv, probabilidades)
            resultados[nombre].append({'parametros': parametros, **met, **({'historial': historia} if historia is not None else {})})
    return resultados


def guardar_figuras(resultados, carpeta):
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    mejor_mlp = seleccionar_mejor(resultados['mlp'])
    h = mejor_mlp['historial']
    fig, ax = plt.subplots()
    ax.plot([v['epoca'] for v in h], [v['perdida_entrenamiento'] for v in h], label='Entrenamiento ponderado')
    ax.plot([v['epoca'] for v in h], [v['log_loss_validacion'] for v in h], label='Validación 2023')
    ax.set(xlabel='Época', ylabel='Pérdida'); ax.legend(); fig.tight_layout()
    fig.savefig(carpeta / 'entrenamiento_dw_perdida_mlp.png'); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (nombre, filas) in zip(axs, resultados.items()):
        matriz = np.asarray(seleccionar_mejor(filas)['matriz_confusion'])
        ax.imshow(matriz, cmap='Blues')
        for (i, j), valor in np.ndenumerate(matriz):
            ax.text(j, i, str(valor), ha='center', va='center', color='white' if valor > matriz.max() / 2 else 'black')
        ax.set(title=nombre, xlabel='Predicción', ylabel='Dynamic World', xticks=range(3), yticks=range(3), xticklabels=CLASES, yticklabels=CLASES)
    fig.tight_layout(); fig.savefig(carpeta / 'entrenamiento_dw_matriz_confusion.png'); plt.close(fig)
    fig, axs = plt.subplots(3, 1, figsize=(10, 9), constrained_layout=True)
    for ax, (nombre, filas) in zip(axs, resultados.items()):
        ax.plot(range(1, len(filas) + 1), [r['f1_macro'] for r in filas], marker='.')
        ax.set(title=nombre, xlabel='Configuración (orden del JSON)', ylabel='F1 macro')
    fig.savefig(carpeta / 'entrenamiento_dw_f1_configuracion.png'); plt.close(fig)


def cargar_validacion_por_bloques(raiz):
    bloques = []
    for ruta in sorted((Path(raiz) / 'validacion' / '2023').glob('bloque_*.npz')):
        with np.load(ruta, allow_pickle=False) as datos:
            if int(datos['anio']) != 2023:
                raise ValueError(f'Año incompatible en {ruta}')
            x, y, _ = construir_muestras(datos['entradas'], datos['etiquetas'])
            bloques.append((x, y))
    if not bloques:
        raise FileNotFoundError('Sin bloques de validación para 2023')
    return bloques


def ejecutar_ablaciones(raiz, entrenamiento, validacion, parametros, cfg, bloques):
    from .evaluar_dw import evaluar_probabilidades
    anterior, _ = cargar_datos(raiz, [2017, 2019])
    resultados = {}
    for nombre, datos, ponderar, temporada in [
        ('A0', entrenamiento, True, None), ('A1', anterior, True, None),
        ('A2', entrenamiento, False, None), ('A3', entrenamiento, True, 'calida'),
        ('A4', entrenamiento, True, 'garua')]:
        x, y, _ = muestrear_estratificado(datos[0], datos[1], datos[3], maximo=cfg['muestreo']['maximo_por_modelo']['mlp'], semilla=0)
        xv, yv = validacion[:2]
        if temporada:
            x, xv = seleccionar_temporada(x, temporada), seleccionar_temporada(xv, temporada)
        normalizador = Standardizer.fit(x)
        _, historia, modelo = _entrenar_mlp(normalizador(x), y, normalizador(xv), yv,
                                            parametros, cfg['mlp'], 0, ponderar, devolver_modelo=True)
        bloques_temporada = [(seleccionar_temporada(xx, temporada), yy) for xx, yy in bloques] if temporada else bloques
        pred = lambda xx: predict_proba(modelo, normalizador(xx))
        resultados[nombre] = {**evaluar_probabilidades(bloques_temporada, pred, cfg['evaluacion']['intervalos']), 'historial': historia,
                              'ponderacion_clases': ponderar, 'temporada': temporada}
    return resultados


def main():
    import argparse
    parser = argparse.ArgumentParser()
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument('--multianio', action='store_true')
    grupo.add_argument('--anios', type=int, nargs='+')
    parser.add_argument('--salida', type=Path, default=Path('results/preliminar'))
    args = parser.parse_args()
    raiz = Path(__file__).resolve().parents[2]
    with (raiz / 'configs/stage1b.yaml').open() as archivo:
        cfg = yaml.safe_load(archivo)
    anios = cfg['anios']['entrenamiento_multianio'] if args.multianio else args.anios
    ruta_datos = raiz / 'data/interim/entrenamiento'
    entrenamiento, validacion = cargar_datos(ruta_datos, anios)
    muestras, registros = {}, {}
    for nombre, maximo in cfg['muestreo']['maximo_por_modelo'].items():
        xx, yy, registro = muestrear_estratificado(entrenamiento[0], entrenamiento[1], entrenamiento[3], maximo=maximo, semilla=0)
        muestras[nombre] = (xx, yy)
        registros[nombre] = {'maximo': maximo, 'por_anio_y_clase': registro}
    x, y = muestras['mlp']
    resultados = ejecutar_rejillas(x, y, validacion[0], validacion[1], cfg, muestras)
    salida = {'clases': list(CLASES), 'anios_entrenamiento': list(anios or (2017, 2019)),
              'fraccion_retenida': {'entrenamiento': entrenamiento[2], 'validacion_2023': validacion[2]},
              'muestras': {'entrenamiento_antes_muestreo': len(entrenamiento[1]), 'entrenamiento': len(y), 'validacion_2023': len(validacion[1])},
              'modelos': {nombre: {'rejilla': filas, 'seleccion': seleccionar_mejor(filas), 'muestreo': registros[nombre]} for nombre, filas in resultados.items()}}
    from .evaluar_dw import evaluar_probabilidades
    bloques = cargar_validacion_por_bloques(ruta_datos)
    normalizador = Standardizer.fit(x)
    corridas = []
    modelos_artefactos = {}
    for semilla in cfg['mlp']['semillas_final']:
        inicio = time.perf_counter()
        _, historia, modelo = _entrenar_mlp(normalizador(x), y, normalizador(validacion[0]), validacion[1],
                                            salida['modelos']['mlp']['seleccion']['parametros'], cfg['mlp'], semilla, devolver_modelo=True)
        tiempo = time.perf_counter() - inicio
        pred = lambda xx, m=modelo: predict_proba(m, normalizador(xx))
        if 'mlp' not in modelos_artefactos:
            modelos_artefactos['mlp'] = (pred, len(pickle.dumps((modelo, normalizador))), tiempo,
                                         resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
            carpeta_modelos = args.salida / 'modelos'
            carpeta_modelos.mkdir(parents=True, exist_ok=True)
            torch.save(modelo.state_dict(), carpeta_modelos / 'mlp.pt')
            np.savez_compressed(carpeta_modelos / 'normalizador.npz',
                                media=normalizador.mean, desviacion=normalizador.std)
            carpeta_validacion = args.salida / 'validacion_2023'
            carpeta_validacion.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(carpeta_validacion / 'X_validacion.npz',
                                X=normalizador(validacion[0]), y=validacion[1])
        corridas.append({'semilla': semilla, **evaluar_probabilidades(bloques, pred, cfg['evaluacion']['intervalos']), 'historial': historia})
    from .evaluar_dw import resumir_semillas
    for nombre in ('knn', 'xgboost'):
        x_modelo, y_modelo = muestras[nombre]
        p = salida['modelos'][nombre]['seleccion']['parametros']
        inicio = time.perf_counter()
        if nombre == 'knn':
            modelo = make_knn(p['k'])
            modelo[-1].set_params(weights=p['pesos'])
            modelo.fit(x_modelo, y_modelo)
            pred = lambda xx: _probabilidades(modelo, xx, modelo[-1].classes_)
        else:
            modelo = make_xgb(seed=cfg['semilla_base'], n_estimators=p['arboles'], max_depth=p['profundidad'], learning_rate=p['tasa_aprendizaje'])
            modelo.fit(x_modelo, y_modelo)
            pred = lambda xx: _probabilidades(modelo.model, xx, modelo.classes_)
        tiempo = time.perf_counter() - inicio
        # Fijar el modelo en el cierre: el bucle continúa con el siguiente estimador.
        if nombre == 'knn':
            pred = lambda xx, m=modelo: _probabilidades(m, xx, m[-1].classes_)
        else:
            pred = lambda xx, m=modelo: _probabilidades(m.model, xx, m.classes_)
        modelos_artefactos[nombre] = (pred, len(pickle.dumps(modelo)), tiempo,
                                     resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
        salida['modelos'][nombre]['validacion'] = evaluar_probabilidades(bloques, pred, cfg['evaluacion']['intervalos'])
    salida['modelos']['mlp']['semillas'] = corridas
    salida['modelos']['mlp']['resumen_semillas'] = resumir_semillas(corridas)
    carpeta = args.salida
    carpeta.mkdir(parents=True, exist_ok=True)
    from .evaluar_dw import guardar_artefactos_validacion
    guardar_artefactos_validacion(ruta_datos, carpeta, modelos_artefactos, cfg['evaluacion']['intervalos'], cfg['semilla_base'])
    carpeta_historial = carpeta / 'entrenamiento'
    carpeta_historial.mkdir(parents=True, exist_ok=True)
    historial = corridas[0]['historial']
    with (carpeta_historial / 'historial_mlp.csv').open('w', newline='') as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(['epoca', 'perdida_train', 'perdida_val'])
        escritor.writerows((h['epoca'], h['perdida_entrenamiento'], h['log_loss_validacion']) for h in historial)
    historial = seleccionar_mejor(resultados['xgboost'])['historial']
    train = next(iter(historial['validation_0'].values()))
    val = next(iter(historial['validation_1'].values()))
    with (carpeta_historial / 'historial_xgboost.csv').open('w', newline='') as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(['ronda', 'logloss_train', 'logloss_val'])
        escritor.writerows((i, a, b) for i, (a, b) in enumerate(zip(train, val), 1))
    multianio = list(anios or (2017, 2019)) == cfg['anios']['entrenamiento_multianio']
    sufijo = 'multianio' if multianio else '_'.join(map(str, anios or (2017, 2019)))
    with (carpeta / f'entrenamiento_{sufijo}.json').open('x') as archivo:
        json.dump(salida, archivo, indent=2, ensure_ascii=False, allow_nan=False)
    if not multianio:
        return
    ablaciones = ejecutar_ablaciones(ruta_datos, entrenamiento, validacion,
                                     salida['modelos']['mlp']['seleccion']['parametros'], cfg, bloques)
    with (carpeta / 'ablaciones_multianio.json').open('x') as archivo:
        json.dump(ablaciones, archivo, indent=2, ensure_ascii=False, allow_nan=False)
    filas_anios = []
    for anos, clave in [([2017, 2019], 'A1'), ([2016, 2017, 2018, 2019], None), (list(anios), 'A0')]:
        datos = entrenamiento if clave == 'A0' else cargar_datos(ruta_datos, anos)[0]
        x, y, _ = muestrear_estratificado(datos[0], datos[1], datos[3], maximo=cfg['muestreo']['maximo_por_modelo']['mlp'], semilla=0)
        if clave:
            metricas = ablaciones[clave]
        else:
            normalizador = Standardizer.fit(x)
            probabilidades, _ = _entrenar_mlp(normalizador(x), y, normalizador(validacion[0]), validacion[1],
                                               salida['modelos']['mlp']['seleccion']['parametros'], cfg['mlp'], 0)
            metricas = metricas_validacion(validacion[1], probabilidades)
        filas_anios.append({'N': len(anos), 'anios': anos, 'muestras_entrenamiento': len(y),
                            **{k: metricas[k] for k in ('log_loss', 'f1_macro', 'kappa')}})
    with (carpeta / 'ablaciones_anios_multianio.json').open('x') as archivo:
        json.dump(filas_anios, archivo, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == '__main__':
    main()
