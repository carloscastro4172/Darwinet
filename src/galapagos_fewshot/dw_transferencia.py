"""Herramientas para adaptación espacial sin fuga de etiquetas de evaluación."""
import copy

import numpy as np
import torch
from torch import nn

from .stage1b_registro import bloques_isabela


def probabilidades_macro(probabilidades):
    """Suma las probabilidades DW según el mapeo de la fase A."""
    from .dw_cubo import a_tres_clases
    from .dw_mensual import _clases
    n = len(_clases())
    if probabilidades.ndim != 2 or probabilidades.shape[1] != n:
        raise ValueError('Se requieren probabilidades de todas las clases DW')
    destinos = a_tres_clases(np.arange(n))
    return torch.stack([probabilidades[:, destinos == clase].sum(dim=1) for clase in (1, 2, 3)], dim=1)


def nll_macro(logits, referencia):
    """NLL de la probabilidad acumulada de la macroclase observada."""
    from .dw_cubo import a_tres_clases
    from .dw_mensual import _clases
    n = len(_clases())
    if logits.ndim != 2 or logits.shape[1] != n:
        raise ValueError('Se requieren logits de todas las clases DW')
    destino = torch.as_tensor(a_tres_clases(np.arange(n)), device=logits.device)
    if referencia.ndim != 1 or len(referencia) != len(logits) or not torch.isin(referencia, destino).all():
        raise ValueError('Referencia macroclase inválida')
    mascara = destino.unsqueeze(0) == referencia.unsqueeze(1)
    return (torch.logsumexp(logits, dim=1) - torch.logsumexp(logits.masked_fill(~mascara, -torch.inf), dim=1)).mean()


def particion_fernandina(aoi, bloque_m, semilla, fracciones, grupos, minimo):
    return bloques_isabela(aoi, bloque_m, semilla, fracciones, grupos, minimo)[0]


def seleccionar_few_shot(referencia, adaptacion, k, semilla):
    referencia = np.asarray(referencia)
    adaptacion = np.asarray(adaptacion, dtype=bool)
    if referencia.shape != adaptacion.shape or referencia.ndim != 1 or k < 0:
        raise ValueError('Referencia, máscara o tamaño de muestra inválidos')
    muestras, cantidades = [], {}
    for clase in (1, 2, 3):
        candidatos = np.flatnonzero(adaptacion & (referencia == clase))
        n = min(k, len(candidatos))
        rng = np.random.default_rng(np.random.SeedSequence([semilla, clase]))
        muestras.extend(rng.permutation(candidatos)[:n].tolist())
        cantidades[clase] = n
    return np.asarray(muestras, dtype=int), cantidades


def tta(modelo, x_adapt, lr, epocas, lote):
    """Tent: solo modifica los parámetros afines de LayerNorm; sin etiquetas."""
    x_adapt = np.asarray(x_adapt, dtype=np.float32)
    if x_adapt.ndim != 2 or not len(x_adapt) or not np.isfinite(x_adapt).all():
        raise ValueError('Se requieren entradas de adaptación finitas y no vacías')
    adaptado = copy.deepcopy(modelo).cpu().eval()
    for parametro in adaptado.parameters():
        parametro.requires_grad_(False)
    parametros = []
    for modulo in adaptado.modules():
        if isinstance(modulo, nn.LayerNorm):
            for parametro in modulo.parameters():
                parametro.requires_grad_(True)
                parametros.append(parametro)
    if not parametros:
        raise ValueError('El modelo no contiene parámetros LayerNorm')
    optimizador = torch.optim.Adam(parametros, lr=lr)
    for _ in range(epocas):
        for inicio in range(0, len(x_adapt), lote):
            logits = adaptado(torch.from_numpy(x_adapt[inicio:inicio + lote]))
            logp = torch.log_softmax(logits, dim=1)
            perdida = -(logp.exp() * logp).sum(dim=1).mean() / np.log(logits.shape[1])
            optimizador.zero_grad()
            perdida.backward()
            optimizador.step()
    return adaptado


def recalibrar_entrada(x_adapt, x_eval, origen):
    """Alinea las 14 entradas con origen, usando destino de adaptación sin etiquetas."""
    x_adapt = np.asarray(x_adapt, dtype='float32')
    x_eval = np.asarray(x_eval, dtype='float32')
    if not len(x_adapt) or x_adapt.ndim != 2 or x_eval.ndim != 2 or x_adapt.shape[1] != x_eval.shape[1]:
        raise ValueError('Entradas de adaptación incompatibles')
    if origen.mean.shape != (x_adapt.shape[1],) or origen.std.shape != origen.mean.shape:
        raise ValueError('Estadísticos de origen incompatibles')
    media = x_adapt.mean(axis=0)
    desviacion = x_adapt.std(axis=0)
    desviacion = np.where(desviacion > 0, desviacion, 1)
    adaptado = (x_adapt - media) / desviacion * origen.std + origen.mean
    evaluacion = (x_eval - media) / desviacion * origen.std + origen.mean
    return adaptado, evaluacion


def few_shot(modelo, x, referencia, adaptacion, k, semilla, lr, epocas, lote):
    indices, cantidades = seleccionar_few_shot(referencia, adaptacion, k, semilla)
    adaptado = copy.deepcopy(modelo).cpu().eval()
    if not len(indices):
        return adaptado, cantidades
    torch.manual_seed(semilla)
    for nombre, parametro in adaptado.named_parameters():
        parametro.requires_grad_(nombre.startswith(('norm.', 'head.')))
    optimizador = torch.optim.Adam([p for p in adaptado.parameters() if p.requires_grad], lr=lr)
    xt = torch.as_tensor(np.asarray(x, dtype='float32')[indices])
    yt = torch.as_tensor(np.asarray(referencia, dtype='int64')[indices] - 1)
    rng = torch.Generator().manual_seed(semilla)
    for _ in range(epocas):
        for seleccion in torch.randperm(len(indices), generator=rng).split(lote):
            logits = adaptado(xt[seleccion])
            loss = (nn.functional.cross_entropy(logits, yt[seleccion]) if logits.shape[1] == 3
                    else nll_macro(logits, yt[seleccion] + 1))
            optimizador.zero_grad()
            loss.backward()
            optimizador.step()
    return adaptado.eval(), cantidades


def zero_shot(modelo, x, *, clases_dw=False):
    from .mlp import predict_proba
    return predict_proba(modelo, x, device='cpu').argmax(axis=1) + (0 if clases_dw else 1)


def main():
    import argparse
    import hashlib
    import json
    import pickle
    from pathlib import Path
    import time
    import yaml

    from .dw_cubo import RAIZ, a_tres_clases
    from .dw_datos import cargar_isla
    from .dw_evaluacion import metricas_bloques, metricas_nueve_clases
    from .dw_tta_estadisticas import huella_origen
    from .mlp import Standardizer

    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', choices=['isabela', 'fernandina'], required=True)
    parser.add_argument('--nueve-clases', action='store_true', help='Evaluar v3 sin sobrescribir v1/v2')
    args = parser.parse_args()
    sufijo = '_9c' if args.nueve_clases else ''
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    normalizador = Standardizer.from_json(RAIZ / f'results/models/dw_standardizer{sufijo}.json')
    ruta_origen = RAIZ / 'results/models/dw_tta_origen.json'
    if json.loads(ruta_origen.read_text()).get('hash_origen') != huella_origen():
        raise ValueError('Estadísticos TTA obsoletos; ejecutar python -m galapagos_fewshot.dw_tta_estadisticas')
    origen = Standardizer.from_json(ruta_origen)
    archivos = [RAIZ / 'configs/dw_destilacion.yaml', RAIZ / 'configs/stage1b.yaml',
                RAIZ / f'results/stage1b_registro/particiones_{args.isla}.csv',
                RAIZ / f'results/models/dw_standardizer{sufijo}.json', RAIZ / 'results/models/dw_tta_origen.json',
                RAIZ / 'src/galapagos_fewshot/dw_transferencia.py',
                RAIZ / 'src/galapagos_fewshot/dw_evaluacion.py', RAIZ / 'src/galapagos_fewshot/dw_datos.py',
                RAIZ / f'data/reference/aoi_{args.isla}.geojson',
                RAIZ / f'data/reference/referencias_{args.isla}_30m.tif']
    archivos += [RAIZ / f'data/interim/dem30/{args.isla}_{v}.tif' for v in ('elevacion', 'pendiente')]
    for a in (2022, 2024):
        archivos += [RAIZ / f'data/processed/{carpeta}/{args.isla}_{a}.npz' for carpeta in ('dw_cubo', 'dw_limpio')]
        archivos += [RAIZ / f'data/interim/1b/{args.isla}_{a}_{t}.tif' for t in ('calida', 'garua')]
    for variante in ('crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost'):
        archivos += [RAIZ / f'results/models/dw_student_{variante}_{s}{sufijo}.pkl' for s in cfg['estudiante']['semillas']]
    hash_ = hashlib.sha256()
    for ruta in archivos:
        if not ruta.is_file():
            raise FileNotFoundError(f'Falta entrada para transferencia: {ruta}')
        hash_.update(str(ruta.relative_to(RAIZ)).encode())
        with ruta.open('rb') as f:
            for trozo in iter(lambda: f.read(1024 * 1024), b''):
                hash_.update(trozo)
    huella = hash_.hexdigest()
    torch.set_num_threads(2)
    print(f'Cargando {args.isla}: adaptación 2022', flush=True)
    adapt = cargar_isla(args.isla, [2022], 'adaptacion', normalizador)
    print(f'Cargando {args.isla}: evaluación 2024', flush=True)
    ev = cargar_isla(args.isla, [2024], 'evaluacion', normalizador)
    comun = np.isin(ev['referencia'], [1, 2, 3]) & np.isin(ev['cruda'], [1, 2, 3])
    if not comun.any():
        raise ValueError('No hay píxeles comunes de referencia y DW crudo')
    y = ev['referencia'][comun]; bloques = ev['bloque'][comun]; x = ev['x'][comun]
    intervalo = etapa['evaluacion']['intervalos']
    destino = RAIZ / 'results/metrics'; destino.mkdir(parents=True, exist_ok=True)

    def ya_calculado(nombre):
        ruta = destino / f'dw_transferencia_{args.isla}_{nombre}{sufijo}.json'
        return ruta.exists() and json.loads(ruta.read_text()).get('hash') == huella

    def guardar(nombre, pred, extra=None):
        ruta = destino / f'dw_transferencia_{args.isla}_{nombre}{sufijo}.json'
        if ya_calculado(nombre):
            return
        inicio = time.perf_counter()
        pred_macro = a_tres_clases(pred) if args.nueve_clases else pred
        met = metricas_bloques(y, pred_macro, bloques, intervalo['remuestreos'], intervalo['semilla'], solo_presentes=args.nueve_clases)
        if args.nueve_clases:
            met['dw_crudo_9c'] = metricas_nueve_clases(ev['cruda9'][comun], pred, bloques,
                                                       intervalo['remuestreos'], intervalo['semilla'])
            limpio = ev['retenido'][comun]
            if limpio.any():
                met['dw_limpio_9c'] = metricas_nueve_clases(ev['y9'][comun][limpio], pred[limpio], bloques[limpio],
                                                            intervalo['remuestreos'], intervalo['semilla'])

        met.update(hash=huella, isla=args.isla, escenario=nombre, anio_evaluacion=2024,
                   pixeles_comunes=int(len(y)), segundos_evaluacion=time.perf_counter() - inicio)
        if extra:
            met.update(extra)
        ruta.write_text(json.dumps(met, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        print(f'{args.isla} {nombre}: {met["segundos_evaluacion"]:.1f} s', flush=True)

    if not ya_calculado('dw_crudo'):
        guardar('dw_crudo', ev['cruda9' if args.nueve_clases else 'cruda'][comun])
    for variante in ('crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost'):
        for semilla in cfg['estudiante']['semillas']:
            nombre = f'{variante}_{semilla}'
            with (RAIZ / f'results/models/dw_student_{nombre}{sufijo}.pkl').open('rb') as archivo:
                modelo = pickle.load(archivo)
            if not ya_calculado(nombre):
                pred = modelo.predict(x) if variante == 'xgboost' else zero_shot(modelo, x, clases_dw=args.nueve_clases)
                guardar(nombre, pred)
            if variante != 'limpio_sce':
                continue
            p = cfg['transferencia']['tent']
            if not ya_calculado(f'tta_{semilla}'):
                xa, xe = recalibrar_entrada(adapt['x'], x, origen)
                modelo_tta = tta(modelo, xa, p['lr'], p['epocas'], p['lote'])
                guardar(f'tta_{semilla}', zero_shot(modelo_tta, xe, clases_dw=args.nueve_clases))
            p = cfg['transferencia']['few_shot']
            for k in p['k']:
                if ya_calculado(f'few_shot_{k}_{semilla}'):
                    continue
                ajustado, cantidades = few_shot(modelo, adapt['x'], adapt['referencia'],
                                                np.ones(len(adapt['x']), dtype=bool), k, semilla,
                                                p['lr'], p['epocas'], p['lote'])
                guardar(f'few_shot_{k}_{semilla}', zero_shot(ajustado, x, clases_dw=args.nueve_clases), {'muestras_por_clase': cantidades})


if __name__ == '__main__':
    main()
