"""PRELIMINAR (no es resultado final): MLP de 2 clases con los datos actuales.

Sirve para probar código y figuras. Exclusiones: píxeles con B2 > 0,2 en cualquier
temporada, clase agua y píxeles sin etiqueta válida. Leyenda: 1 = suelo, 2 = vegetación.
Entrenamiento 2016–2019, validación 2023; 2024 no se usa.
"""
import copy
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, log_loss
from torch import nn

from galapagos_fewshot.mlp import CompactMLP, predict_proba

CLASES = (1, 2)
B2_MAXIMO = 0.2
ANIOS = (2016, 2017, 2018, 2019)
HIPERPARAMETROS = {'capas': (64, 32), 'dropout': 0.1, 'tasa_aprendizaje': 1e-3,
                   'decaimiento': 1e-4, 'epocas_max': 30, 'paciencia': 8, 'semilla': 0}


def muestras_bloque(entradas, etiquetas):
    x = entradas.reshape(12, -1).T
    y = etiquetas.reshape(2, -1)
    b2_alto = (entradas[:, 0] > B2_MAXIMO).any(axis=0).reshape(-1)
    valida = np.isin(y[0], CLASES) & (y[0] == y[1]) & np.isfinite(x).all(axis=1)
    return x[valida & ~b2_alto], y[0, valida & ~b2_alto], int(valida.sum()), int((valida & b2_alto).sum())


def cargar(raiz, grupo, anios):
    xs, ys, retenidos, excluidos = [], [], 0, 0
    for anio in anios:
        for ruta in sorted((Path(raiz) / grupo / str(anio)).glob('bloque_*.npz')):
            with np.load(ruta) as d:
                x, y, valida, b2 = muestras_bloque(d['entradas'].astype(np.float32), d['etiquetas'])
            xs.append(x)
            ys.append(y)
            retenidos += len(y)
            excluidos += b2
    return np.concatenate(xs), np.concatenate(ys), retenidos, excluidos


def _pesos(y):
    conteos = np.bincount(y - 1, minlength=len(CLASES)).astype(float)
    pesos = np.minimum(conteos.sum() / (len(CLASES) * np.maximum(conteos, 1)), 10.0)
    return torch.tensor(pesos, dtype=torch.float32)


def entrenar(x, y, xv, yv, hp):
    torch.manual_seed(hp['semilla'])
    modelo = CompactMLP(in_dim=12, h1=hp['capas'][0], h2=hp['capas'][1], n_classes=len(CLASES), act='silu', dropout=hp['dropout'])
    perdida = nn.CrossEntropyLoss(weight=_pesos(y))
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=hp['tasa_aprendizaje'], weight_decay=hp['decaimiento'])
    xt, yt = torch.tensor(x), torch.tensor(y - 1, dtype=torch.long)
    gen = torch.Generator().manual_seed(hp['semilla'])
    mejor, estado, malas, historial = np.inf, None, 0, []
    for epoca in range(hp['epocas_max']):
        modelo.train()
        orden = torch.randperm(len(y), generator=gen)
        for lote in orden.split(1024):
            optimizador.zero_grad()
            perdida(modelo(xt[lote]), yt[lote]).backward()
            optimizador.step()
        val = log_loss(yv, predict_proba(modelo, xv, device='cpu'), labels=list(CLASES))
        historial.append({'epoca': epoca + 1, 'log_loss_validacion': float(val)})
        if val < mejor:
            mejor, estado, malas = val, copy.deepcopy(modelo.state_dict()), 0
        else:
            malas += 1
            if malas >= hp['paciencia']:
                break
    modelo.load_state_dict(estado)
    return modelo, historial


def main(raiz='.', salida='results/preliminar_2clases'):
    raiz = Path(raiz)
    x, y, n_train, b2_train = cargar(raiz / 'data/interim/entrenamiento', 'entrenamiento', ANIOS)
    xv, yv, n_val, b2_val = cargar(raiz / 'data/interim/entrenamiento', 'validacion', (2023,))
    media, desviacion = x.mean(axis=0), x.std(axis=0) + 1e-8
    x, xv = (x - media) / desviacion, (xv - media) / desviacion
    modelo, historial = entrenar(x, y, xv, yv, HIPERPARAMETROS)
    proba = predict_proba(modelo, xv, device='cpu')
    pred = np.asarray(CLASES)[proba.argmax(axis=1)]
    resultado = {
        'estado': 'PRELIMINAR: no es resultado final; sirve para probar código y figuras',
        'exclusiones': {'b2_mayor_0_2_en_cualquier_temporada': 'excluidos', 'clase_agua': 'excluida por leyenda 2 clases'},
        'leyenda': {'1': 'suelo', '2': 'vegetacion'},
        'anios_entrenamiento': list(ANIOS), 'anio_validacion': 2023,
        'pixeles': {'entrenamiento': int(len(y)), 'validacion_2023': int(len(yv)),
                    'excluidos_b2_entrenamiento': int(b2_train), 'excluidos_b2_validacion': int(b2_val)},
        'hiperparametros': HIPERPARAMETROS,
        'f1_macro': float(f1_score(yv, pred, labels=list(CLASES), average='macro', zero_division=0)),
        'f1_por_clase': {str(c): float(f) for c, f in zip(CLASES, f1_score(yv, pred, labels=list(CLASES), average=None, zero_division=0))},
        'soporte_por_clase': {str(c): int((yv == c).sum()) for c in CLASES},
        'matriz_confusion': confusion_matrix(yv, pred, labels=list(CLASES)).tolist(),
        'log_loss': float(log_loss(yv, proba, labels=list(CLASES))),
        'historial': historial,
    }
    carpeta = raiz / salida
    carpeta.mkdir(parents=True, exist_ok=True)
    with (carpeta / 'metricas_2023_PRELIMINAR.json').open('w') as archivo:
        json.dump(resultado, archivo, indent=2, ensure_ascii=False)
    return resultado


if __name__ == '__main__':
    print(json.dumps({k: v for k, v in main().items() if k != 'historial'}, indent=2, ensure_ascii=False))
