"""Pérdidas y entrenamiento del estudiante Dynamic World."""
import copy
import time

import numpy as np
import torch
from torch.nn import functional as F

from .mlp import CompactMLP


def _media_ponderada(valores, peso):
    peso = torch.as_tensor(peso, device=valores.device, dtype=valores.dtype)
    if peso.shape != valores.shape or (peso < 0).any() or not torch.isfinite(peso).all() or peso.sum() <= 0:
        raise ValueError('Pesos inválidos')
    return (valores * peso).sum() / peso.sum()


def ce_ponderada(logits, y, peso):
    return _media_ponderada(F.cross_entropy(logits, y.long(), reduction='none'), peso)


def sce(logits, y, alpha, beta, peso):
    """SCE: CE más entropía cruzada inversa con log(0) truncado a -4."""
    y = y.long()
    ce = F.cross_entropy(logits, y, reduction='none')
    log_etiqueta = torch.where(F.one_hot(y, logits.shape[1]).bool(), 0., -4.)
    inversa = -(torch.softmax(logits, dim=1) * log_etiqueta).sum(dim=1)
    return _media_ponderada(alpha * ce + beta * inversa, peso)


def entrenar(x, y, w, xv, yv, cfg, semilla, perdida):
    x, xv = np.asarray(x, dtype='float32'), np.asarray(xv, dtype='float32')
    y, yv = np.asarray(y, dtype='int64') - 1, np.asarray(yv, dtype='int64') - 1
    w = np.asarray(w, dtype='float32')
    if not len(x) or not len(xv) or not np.isin(y, [0, 1, 2]).all() or not np.isin(yv, [0, 1, 2]).all():
        raise ValueError('Se requieren etiquetas válidas de entrenamiento y validación')
    if perdida not in ('ce', 'sce'):
        raise ValueError('Pérdida desconocida')
    torch.manual_seed(semilla)
    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modelo = CompactMLP(in_dim=x.shape[1], dropout=cfg['dropout']).to(dispositivo)
    optimizador = torch.optim.AdamW(modelo.parameters(), lr=cfg['lr'], weight_decay=cfg['decaimiento'])
    xt, yt, wt = [torch.as_tensor(a, device=dispositivo) for a in (x, y, w)]
    conteos = np.bincount(y, minlength=3)
    presentes = conteos > 0
    pesos_clase = np.zeros(3, dtype='float32')
    pesos_clase[presentes] = np.minimum(len(y) / (presentes.sum() * conteos[presentes]), cfg['peso_clase_max'])
    pesos_clase_t = torch.as_tensor(pesos_clase, device=dispositivo)
    xvt, yvt = [torch.as_tensor(a, device=dispositivo) for a in (xv, yv)]
    generador = torch.Generator().manual_seed(semilla)
    mejor, estado, malas, historial, historia_f1, mejor_epoca = -1., None, 0, [], [], 0
    inicio = time.perf_counter()
    for epoca in range(cfg['epocas_max']):
        modelo.train()
        for lote in torch.randperm(len(x), generator=generador).split(cfg['lote']):
            lote = lote.to(dispositivo)
            logits = modelo(xt[lote])
            loss = (sce(logits, yt[lote], cfg['alpha'], cfg['beta'], wt[lote] * pesos_clase_t[yt[lote]]) if perdida == 'sce'
                    else ce_ponderada(logits, yt[lote], torch.ones_like(wt[lote])))
            optimizador.zero_grad()
            loss.backward()
            optimizador.step()
        modelo.eval()
        with torch.no_grad():
            suma = 0.
            matriz = torch.zeros((3, 3), dtype=torch.int64, device=dispositivo)
            for i in range(0, len(xv), cfg['lote']):
                logits_v = modelo(xvt[i:i + cfg['lote']])
                y_lote = yvt[i:i + cfg['lote']]
                suma += F.cross_entropy(logits_v, y_lote, reduction='sum').item()
                matriz += torch.bincount(y_lote * 3 + logits_v.argmax(dim=1), minlength=9).reshape(3, 3)
            validacion = suma / len(xv)
            matriz = matriz.cpu().numpy().astype(float)
            tp = np.diag(matriz)
            denominador = matriz.sum(axis=0) + matriz.sum(axis=1)
            f1 = float(np.divide(2 * tp, denominador, out=np.zeros(3), where=denominador > 0).mean())
        historial.append(validacion)
        historia_f1.append(f1)
        if f1 > mejor:
            mejor, estado, malas, mejor_epoca = f1, copy.deepcopy(modelo.state_dict()), 0, epoca + 1
        else:
            malas += 1
            if epoca + 1 >= cfg['epocas_min'] and malas >= cfg['paciencia']:
                break
    modelo.load_state_dict(estado)
    return modelo.cpu().eval(), {'validacion': historial, 'f1_validacion': historia_f1, 'mejor_epoca': mejor_epoca,
                                 'mejor_f1_validacion': mejor, 'conteos_clase': conteos.tolist(),
                                 'pesos_clase': pesos_clase.tolist(),
                                 'segundos': time.perf_counter() - inicio, 'dispositivo': str(dispositivo)}


def resultados_completos(metricas, modelos, semillas, huella):
    import json
    variantes = ('crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost')
    for variante in variantes:
        for semilla in semillas:
            nombre = f'dw_student_{variante}_{semilla}'
            ruta = metricas / f'{nombre}.json'
            if not ruta.is_file() or not (modelos / f'{nombre}.pkl').is_file():
                return False
            if json.loads(ruta.read_text()).get('hash') != huella:
                return False
    return True


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    import pickle
    import yaml

    from .baselines import make_xgb
    from .dw_cubo import RAIZ
    from .dw_datos import ajustar_normalizador, cargar_isla

    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', choices=['san_cristobal'], required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    entrenamiento = etapa['anios']['entrenamiento']
    validacion = etapa['anios']['validacion']
    maximo = etapa['muestreo']['px_entrenamiento_por_anio']
    rutas_hash = [RAIZ / 'configs/dw_destilacion.yaml', RAIZ / 'configs/stage1b.yaml',
                  RAIZ / 'results/stage1b_registro/particiones_sc.csv',
                  RAIZ / 'src/galapagos_fewshot/dw_estudiante.py',
                  RAIZ / 'src/galapagos_fewshot/dw_datos.py',
                  RAIZ / 'src/galapagos_fewshot/mlp.py',
                  RAIZ / 'src/galapagos_fewshot/baselines.py',
                  RAIZ / 'data/reference/aoi_san_cristobal.geojson']
    rutas_hash.extend(RAIZ / f'data/interim/dem30/{args.isla}_{capa}.tif'
                      for capa in ('elevacion', 'pendiente'))
    for anio in entrenamiento + validacion:
        rutas_hash.extend([RAIZ / f'data/processed/dw_limpio/{args.isla}_{anio}.npz',
                           RAIZ / f'data/processed/dw_cubo/{args.isla}_{anio}.npz'])
        rutas_hash.extend(RAIZ / f'data/interim/1b/{args.isla}_{anio}_{temporada}.tif'
                          for temporada in ('calida', 'garua'))
    huella = hashlib.sha256()
    for ruta in rutas_hash:
        if not ruta.exists():
            raise FileNotFoundError(f'Falta archivo del protocolo: {ruta}')
        huella.update(str(ruta.relative_to(RAIZ)).encode())
        with ruta.open('rb') as archivo:
            for trozo in iter(lambda: archivo.read(1024 * 1024), b''):
                huella.update(trozo)
    hash_config = huella.hexdigest()
    modelos = RAIZ / 'results/models'; modelos.mkdir(parents=True, exist_ok=True)
    metricas = RAIZ / 'results/metrics'; metricas.mkdir(parents=True, exist_ok=True)
    if (modelos / 'dw_standardizer.json').is_file() and resultados_completos(
            metricas, modelos, cfg['estudiante']['semillas'], hash_config):
        print('Entrenamiento completo: reanudado sin recalcular')
        return
    torch.set_num_threads(2)
    datos = cargar_isla(args.isla, entrenamiento, 'entrenamiento', maximo_por_anio=maximo)
    normalizador = ajustar_normalizador(datos, RAIZ / 'results/models/dw_standardizer.json')
    datos['x'][:, :12] = normalizador(datos['x'][:, :12])
    val = cargar_isla(args.isla, validacion, 'validacion', normalizador)
    for variante in ('crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost'):
        for semilla in cfg['estudiante']['semillas']:
            nombre = f'dw_student_{variante}_{semilla}'
            ruta = metricas / f'{nombre}.json'
            modelo_ruta = modelos / f'{nombre}.pkl'
            if ruta.exists() and modelo_ruta.exists() and json.loads(ruta.read_text()).get('hash') == hash_config:
                print(f'{nombre}: reanudado', flush=True)
                continue
            crudo = variante == 'crudo_ce'
            mascara = np.isin(datos['cruda'], [1, 2, 3]) if crudo else datos['retenido'] & np.isin(datos['y'], [1, 2, 3])
            mascara_v = np.isin(val['cruda'], [1, 2, 3]) if crudo else val['retenido'] & np.isin(val['y'], [1, 2, 3])
            y = datos['cruda' if crudo else 'y'][mascara]
            yv = val['cruda' if crudo else 'y'][mascara_v]
            if not len(y) or not len(yv):
                raise ValueError(f'Sin etiquetas para {nombre}')
            if variante == 'xgboost':
                p = cfg['estudiante']['xgboost']
                modelo = make_xgb(seed=semilla, n_estimators=p['arboles'], max_depth=p['profundidad'], learning_rate=p['tasa_aprendizaje'])
                modelo.model.set_params(n_jobs=2)
                inicio = time.perf_counter(); modelo.fit(datos['x'][mascara], y)
                resultado = {'segundos': time.perf_counter() - inicio, 'dispositivo': 'cpu'}
            else:
                modelo, resultado = entrenar(datos['x'][mascara], y, datos['peso'][mascara],
                                              val['x'][mascara_v], yv, cfg['estudiante'], semilla,
                                              'sce' if variante == 'limpio_sce' else 'ce')
            with modelo_ruta.open('wb') as archivo:
                pickle.dump(modelo, archivo)
            resultado.update(hash=hash_config, anios_entrenamiento=entrenamiento, anios_validacion=validacion,
                             muestras_entrenamiento=int(mascara.sum()), muestras_validacion=int(mascara_v.sum()))
            ruta.write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + '\n')
            print(nombre, resultado['segundos'], flush=True)


if __name__ == '__main__':
    main()
