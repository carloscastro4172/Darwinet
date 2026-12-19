"""Rivales de ML clásico en 3 clases (RF, k-NN en GPU, LightGBM) y few-shot del MLP crudo_ce."""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .dw_cubo import RAIZ

CLASES = (1, 2, 3)
COLUMNAS_PUNTOS = [f'{t}_{b}' for t in ('calida', 'garua') for b in ('blue', 'green', 'red', 'nir', 'swir1', 'swir2')] + ['elevacion', 'pendiente']


class KNNGPU:
    """k-NN con pesos 1/d idéntico a sklearn (si hay distancia 0 solo votan esos vecinos); fuerza bruta por bloques."""

    def __init__(self, k, dispositivo=None):
        self.k = k
        self.dispositivo = dispositivo or ('cuda' if torch.cuda.is_available() else 'cpu')

    def _z(self, x):
        # elevación y pendiente (últimas 2 columnas) en unidades nativas dominarían la distancia: se estandarizan con estadísticos de entrenamiento
        x = np.array(x, dtype='float32')
        x[:, -2:] = (x[:, -2:] - self.media) / self.desv
        return x

    def fit(self, x, y):
        x = np.asarray(x, dtype='float32')
        self.media, self.desv = x[:, -2:].mean(0), x[:, -2:].std(0)
        self.x = torch.as_tensor(self._z(x))
        self.y = torch.as_tensor(np.asarray(y, dtype='int64'))
        return self

    def predict_proba(self, x, bloque=2048):
        """Votos ponderados normalizados, columnas en el orden de las clases 1, 2, 3."""
        xt, yt = self.x.to(self.dispositivo), self.y.to(self.dispositivo)
        x = torch.as_tensor(self._z(x))
        salida = np.empty((len(x), 3), dtype='float32')
        for i in range(0, len(x), bloque):
            d, idx = torch.cdist(x[i:i + bloque].to(self.dispositivo), xt).topk(self.k, largest=False)
            cero = (d == 0)
            w = torch.where(cero.any(1, keepdim=True), cero.float(), 1 / d.clamp_min(1e-30))
            votos = torch.zeros(len(d), 4, device=d.device).scatter_add_(1, yt[idx], w)[:, 1:]
            salida[i:i + bloque] = (votos / votos.sum(1, keepdim=True)).cpu().numpy()
        return salida

    def predict(self, x, bloque=2048):
        xt, yt = self.x.to(self.dispositivo), self.y.to(self.dispositivo)
        x = torch.as_tensor(self._z(x))
        salida = np.empty(len(x), dtype='int64')
        for i in range(0, len(x), bloque):
            d, idx = torch.cdist(x[i:i + bloque].to(self.dispositivo), xt).topk(self.k, largest=False)
            cero = (d == 0)
            w = torch.where(cero.any(1, keepdim=True), cero.float(), 1 / d.clamp_min(1e-30))
            votos = torch.zeros(len(d), 4, device=d.device).scatter_add_(1, yt[idx], w)
            salida[i:i + bloque] = votos[:, 1:].argmax(1).cpu().numpy() + 1
        return salida


def fabricar(modelo, semilla, cfg):
    if modelo == 'rf':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=cfg['rf']['n_estimators'], n_jobs=6, random_state=semilla)
    if modelo == 'lgbm':
        import lightgbm
        p = cfg['lgbm']
        return lightgbm.LGBMClassifier(n_estimators=p['n_estimators'], learning_rate=p['learning_rate'],
                                       num_leaves=p['num_leaves'], random_state=semilla, n_jobs=6, verbose=-1)
    if modelo == 'knn':
        return KNNGPU(cfg['knn']['k'])
    raise ValueError(f'Modelo desconocido: {modelo}')


def configuracion():
    cfg = yaml.safe_load((RAIZ / 'configs/rivales_3c.yaml').read_text())
    base = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    return cfg, base, etapa


def datos_san_cristobal(etapa):
    from .dw_datos import cargar_isla
    from .mlp import Standardizer
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')
    entrenamiento = cargar_isla('san_cristobal', etapa['anios']['entrenamiento'], 'entrenamiento',
                                normalizador, maximo_por_anio=etapa['muestreo']['px_entrenamiento_por_anio'])
    validacion = cargar_isla('san_cristobal', etapa['anios']['validacion'], 'validacion', normalizador)
    return entrenamiento, validacion, normalizador


def entrenar(modelo, semillas):
    from sklearn.metrics import f1_score
    cfg, base, etapa = configuracion()
    salida_m, salida_r = (RAIZ / cfg['salidas'][k] for k in ('modelos', 'metricas'))
    salida_m.mkdir(parents=True, exist_ok=True); salida_r.mkdir(parents=True, exist_ok=True)
    tr, va, _ = datos_san_cristobal(etapa)
    mt, mv = np.isin(tr['cruda'], CLASES), np.isin(va['cruda'], CLASES)
    x, y, xv, yv = tr['x'][mt], tr['cruda'][mt], va['x'][mv], va['cruda'][mv]
    for semilla in semillas:
        nombre = f'{modelo}_{semilla}'
        ruta_json = salida_r / f'entrenamiento_{nombre}.json'
        if ruta_json.exists():
            print(nombre, 'reanudado', flush=True)
            continue
        xs, ys = x, y
        if modelo == 'knn' and len(x) > cfg['knn']['maximo_entrenamiento']:
            idx = np.random.default_rng(semilla).choice(len(x), cfg['knn']['maximo_entrenamiento'], replace=False)
            xs, ys = x[idx], y[idx]
        m = fabricar(modelo, semilla, cfg)
        inicio = time.perf_counter()
        m.fit(xs, ys)
        segundos = time.perf_counter() - inicio
        f1 = float(f1_score(yv, m.predict(xv), labels=list(CLASES), average='macro', zero_division=0))
        with (salida_m / f'{nombre}.pkl').open('wb') as f:
            pickle.dump(m, f)
        ruta_json.write_text(json.dumps({'modelo': modelo, 'semilla': semilla, 'segundos': segundos,
                                         'dispositivo': 'cuda' if modelo == 'knn' and torch.cuda.is_available() else 'cpu',
                                         'mejor_f1_validacion': f1, 'muestras_entrenamiento': int(len(xs)),
                                         'muestras_validacion': int(len(xv)), 'anios_entrenamiento': etapa['anios']['entrenamiento'],
                                         'anios_validacion': etapa['anios']['validacion']}, indent=2) + '\n')
        print(nombre, f'{segundos:.1f} s, F1 val {f1:.3f}', flush=True)


def cargar_modelo(nombre):
    cfg = yaml.safe_load((RAIZ / 'configs/rivales_3c.yaml').read_text())
    with (RAIZ / cfg['salidas']['modelos'] / f'{nombre}.pkl').open('rb') as f:
        return pickle.load(f)


def cargar_mlp(semilla):
    with (RAIZ / f'results/models/dw_student_crudo_ce_{semilla}.pkl').open('rb') as f:
        return pickle.load(f)


def evaluar_isla(isla, modelos):
    from .dw_cubo import a_tres_clases  # noqa: F401  (mismo protocolo que dw_transferencia)
    from .dw_datos import cargar_isla
    from .dw_evaluacion import metricas_bloques
    from .dw_transferencia import few_shot, zero_shot
    from .mlp import Standardizer
    cfg, base, etapa = configuracion()
    salida = RAIZ / cfg['salidas']['metricas']; salida.mkdir(parents=True, exist_ok=True)
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')
    ev = cargar_isla(isla, [2024], 'evaluacion', normalizador)
    comun = np.isin(ev['referencia'], CLASES) & np.isin(ev['cruda'], CLASES)
    y, bloques, x = ev['referencia'][comun], ev['bloque'][comun], ev['x'][comun]
    intervalo = etapa['evaluacion']['intervalos']

    def guardar(nombre, pred, extra):
        ruta = salida / f'transferencia_{isla}_{nombre}.json'
        if ruta.exists():
            return
        met = metricas_bloques(y, pred, bloques, intervalo['remuestreos'], intervalo['semilla'])
        met.update(isla=isla, escenario=nombre, anio_evaluacion=2024, pixeles_comunes=int(len(y)), **extra)
        ruta.write_text(json.dumps(met, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        print(isla, nombre, flush=True)

    for modelo in (m for m in modelos if m != 'mlp_fewshot'):
        for semilla in base['estudiante']['semillas']:
            nombre = f'{modelo}_{semilla}'
            if (salida / f'transferencia_{isla}_{nombre}.json').exists():
                continue
            m = cargar_modelo(nombre)
            inicio = time.perf_counter()
            pred = m.predict(x)
            segundos = time.perf_counter() - inicio
            guardar(nombre, pred, {'segundos_inferencia': segundos,
                                   'segundos_por_millon_px': segundos / len(x) * 1e6})
    if 'mlp_fewshot' in modelos:
        adapt = cargar_isla(isla, [2022], 'adaptacion', normalizador)
        p = base['transferencia']['few_shot']
        for semilla in base['estudiante']['semillas']:
            mlp = cargar_mlp(semilla)
            for k in p['k']:
                if (salida / f'transferencia_{isla}_fsce_{k}_{semilla}.json').exists():
                    continue
                ajustado, cantidades = few_shot(mlp, adapt['x'], adapt['referencia'], np.ones(len(adapt['x']), dtype=bool),
                                                k, semilla, p['lr'], p['epocas'], p['lote'])
                guardar(f'fsce_{k}_{semilla}', zero_shot(ajustado, x), {'muestras_por_clase': cantidades})


def semilla_mediana(modelo, semillas):
    cfg = yaml.safe_load((RAIZ / 'configs/rivales_3c.yaml').read_text())
    if modelo == 'xgboost':
        ruta = lambda s: RAIZ / f'results/metrics/dw_student_xgboost_{s}.json'
    else:
        ruta = lambda s: RAIZ / cfg['salidas']['metricas'] / f'entrenamiento_{modelo}_{s}.json'
    ranking = sorted((json.loads(ruta(s).read_text()).get('mejor_f1_validacion', np.nan), s) for s in semillas)
    return ranking[len(ranking) // 2][1]


def puntos_ciegos(modelos):
    """Clase 3 clases de cada modelo (semilla mediana por F1 de validación) en los puntos ciegos, sin tocar etiquetas."""
    import pandas as pd
    from .mlp import Standardizer
    cfg, base, _ = configuracion()
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')
    salida = RAIZ / cfg['salidas']['metricas']
    for isla in ('isabela', 'fernandina'):
        maestra = pd.read_csv(RAIZ / f'data/reference/validacion/tabla_maestra_{isla}.csv')
        x = maestra[COLUMNAS_PUNTOS].to_numpy('float32')
        x[:, :12] = normalizador(x[:, :12])
        tabla = pd.DataFrame({'point_id': maestra.point_id, 'estrato': maestra.estrato})
        for modelo in modelos:
            semilla = semilla_mediana(modelo, base['estudiante']['semillas'])
            if modelo == 'xgboost':
                with (RAIZ / f'results/models/dw_student_xgboost_{semilla}.pkl').open('rb') as f:
                    m = pickle.load(f)
            else:
                m = cargar_modelo(f'{modelo}_{semilla}')
            tabla[f'clase_{modelo}'] = np.asarray(m.predict(x)).astype(int)
            tabla[f'semilla_{modelo}'] = semilla
        tabla.to_csv(salida / f'puntos_ciegos_{isla}.csv', index=False)
        print(isla, 'puntos ciegos', list(tabla.columns), flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='orden', required=True)
    e = sub.add_parser('entrenar'); e.add_argument('--modelo', choices=['rf', 'knn', 'lgbm'], required=True)
    v = sub.add_parser('evaluar'); v.add_argument('--isla', choices=['isabela', 'fernandina'], required=True)
    v.add_argument('--modelos', nargs='+', default=['rf', 'knn', 'lgbm', 'mlp_fewshot'])
    sub.add_parser('puntos')
    args = parser.parse_args()
    semillas = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())['estudiante']['semillas']
    if args.orden == 'entrenar':
        entrenar(args.modelo, semillas)
    elif args.orden == 'evaluar':
        evaluar_isla(args.isla, args.modelos)
    else:
        puntos_ciegos(['rf', 'knn', 'lgbm', 'xgboost'])


if __name__ == '__main__':
    main()
