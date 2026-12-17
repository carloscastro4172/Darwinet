"""Evaluación preregistrada de la fase B de Dynamic World v4."""
from contextlib import contextmanager
import json
from unittest.mock import patch

from . import dw_v4

RAIZ = dw_v4.RAIZ


def verificar_congelado():
    """Rechaza cambios en todos los insumos congelados de la selección y en v3."""
    ruta = RAIZ / 'results/metrics/v4'
    registro = json.loads((ruta / 'preregistro.json').read_text())
    seleccion = json.loads((ruta / 'seleccion.json').read_text())
    for clave in ('plan', 'config'):
        if dw_v4._hash(RAIZ / registro[clave]) != registro['sha256_' + clave]:
            raise RuntimeError('Hash de preregistro incorrecto: ' + clave)
    for clave, archivo in (('rejilla', ruta / 'seleccion_rejilla.csv'),
                           ('preregistro', ruta / 'preregistro.json'),
                           ('codigo', RAIZ / 'src/galapagos_fewshot/dw_v4.py')):
        if dw_v4._hash(archivo) != seleccion['sha256_' + clave]:
            raise RuntimeError('Hash de selección incorrecto: ' + clave)
    if not dw_v4.verificar_v3_intacto():
        raise RuntimeError('El manifiesto v3 no coincide')
    return True


@contextmanager
def solo_cpu():
    """Impide que el entrenador seleccione CUDA durante la operación."""
    with patch('torch.cuda.is_available', return_value=False):
        yield

import pickle
import time
from pathlib import Path

import numpy as np
import torch
import yaml


def _seleccion():
    return json.loads((RAIZ / 'results/metrics/v4/seleccion.json').read_text())


def _cpu_resultado(resultado):
    if resultado['dispositivo'] != 'cpu':
        raise RuntimeError('El entrenamiento no se ejecutó en CPU')


def entrenar_experimento(exp, semilla):
    """Entrena una configuración preregistrada y comprueba el dispositivo."""
    sel = _seleccion()
    cfg = dw_v4._config()
    if semilla not in cfg['semillas_modelo']:
        raise ValueError('Semilla fuera del preregistro')
    celdas = {'E0r': ('v3', 'v3'), 'E1': (sel['Q*'], 'v3'),
              'E2': ('v3', sel['q*']), 'E3': (sel['Q*'], sel['q*']),
              'E3_seedmuestra': (sel['Q*'], sel['q*'])}
    with solo_cpu():
        if exp in celdas:
            semilla_muestra = semilla if exp == 'E3_seedmuestra' else cfg['semilla_muestra']
            celda = dw_v4.entrenar_celda(*celdas[exp], semilla, semilla_muestra=semilla_muestra)
            resultado = celda['resultado']
            _cpu_resultado(resultado)
            modelo = celda['modelo']
            datos = dw_v4.construir_entrenamiento(*celdas[exp], semilla_muestra,
                                                  anios=dw_v4._etapa()['anios']['entrenamiento'])
        elif exp == 'E2b':
            datos = dw_v4.construir_entrenamiento('v3', sel['q*'], cfg['semilla_muestra'],
                                                  anios=dw_v4._etapa()['anios']['entrenamiento'])
            total = json.loads((RAIZ / cfg['presupuesto_fuente']).read_text())['muestras_entrenamiento']
            if len(datos['y9']) < total:
                raise ValueError('E2b no tiene suficientes píxeles sin replicar')
            indices = np.sort(np.random.default_rng(cfg['semilla_muestra']).choice(len(datos['y9']), total, replace=False))
            datos = {k: (v[indices] if isinstance(v, np.ndarray) and len(v) == len(datos['y9']) else v)
                     for k, v in datos.items()}
            val = dw_v4._datos('validacion', 'v3', cfg['semilla_muestra'])
            m = val['retenido'] & (val['y9'] >= 0) & (val['y9'] < 9)
            parametros = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())['estudiante']
            torch.set_num_threads(2)
            modelo, resultado = dw_v4.entrenar(datos['x'], datos['y9'], datos['peso'], val['x'][m], val['y9'][m],
                                                parametros, semilla, 'sce', clases_dw=True)
            _cpu_resultado(resultado)
        else:
            raise ValueError('Experimento no registrado')
    igualdad = None
    if exp == 'E0r':
        with (RAIZ / f'results/models/dw_student_limpio_sce_{semilla}_9c.pkl').open('rb') as f:
            referencia = pickle.load(f)
        igualdad = all(torch.equal(p, referencia.state_dict()[k]) for k, p in modelo.state_dict().items())
    anios_built = sorted(int(a) for a in np.unique(datos['anio'][datos['y9'] == 6]))
    resumen = {'experimento': exp, 'semilla': semilla, 'conteos_clase': resultado['conteos_clase'],
               'n_entrenamiento': len(datos['y9']), 'retenidos_clase': datos['retenidos_clase'],
               'mejor_epoca': resultado['mejor_epoca'], 'mejor_f1_validacion': resultado['mejor_f1_validacion'],
               'dispositivo': resultado['dispositivo'], 'segundos': resultado['segundos'],
               'anios_built': anios_built, 'e0_equivale_e0r': igualdad}
    return {'modelo': modelo, 'resumen': resumen}


def guardar_entrenamientos():
    verificar_congelado()
    metricas = RAIZ / 'results/metrics/v4'
    modelos = RAIZ / 'results/models/v4'
    experimentos = ('E0r', 'E1', 'E2', 'E3', 'E2b', 'E3_seedmuestra')
    destinos = [p for e in experimentos for s in dw_v4._config()['semillas_modelo']
                for p in (modelos / f'{e}_{s}.pkl', metricas / f'entrenamiento_{e}_{s}.json')]
    existentes = [p for p in destinos if p.exists()]
    if existentes:
        raise FileExistsError(existentes[0])
    modelos.mkdir(parents=True, exist_ok=True)
    for exp in experimentos:
        for semilla in dw_v4._config()['semillas_modelo']:
            salida = entrenar_experimento(exp, semilla)
            with (modelos / f'{exp}_{semilla}.pkl').open('xb') as f:
                pickle.dump(salida['modelo'], f)
            with (metricas / f'entrenamiento_{exp}_{semilla}.json').open('x') as f:
                json.dump(salida['resumen'], f, indent=2, ensure_ascii=False)
                f.write('\n')
            print(exp, semilla, salida['resumen']['e0_equivale_e0r'], flush=True)

from contextlib import ExitStack
import pandas as pd
import rasterio
from affine import Affine
from rasterio.windows import Window
from sklearn.metrics import confusion_matrix

from .dw_cubo import a_tres_clases, mascara_terrestre, moda_anual, entropia_votos, f_valid, mascara_tau
from .dw_limpieza import mascara_bloques
from .dw_auditoria import metricas_por_clase, wilson
from .mlp import Standardizer
from .split import block_indices
from .validacion_evaluar import validar_etiquetas, estimar_srs

EXPERIMENTOS = ('E0', 'E0r', 'E1', 'E2', 'E3', 'E2b', 'E3_seedmuestra')
DESTINOS = {'sc_validacion': ('san_cristobal', 2023, 'validacion'),
            'sc_prueba': ('san_cristobal', 2024, 'prueba'),
            'isabela': ('isabela', 2024, 'evaluacion'),
            'fernandina': ('fernandina', 2024, 'evaluacion')}


def _modelos():
    modelos = {}
    for exp in EXPERIMENTOS:
        for semilla in dw_v4._config()['semillas_modelo']:
            ruta = (RAIZ / f'results/models/dw_student_limpio_sce_{semilla}_9c.pkl' if exp == 'E0'
                    else RAIZ / f'results/models/v4/{exp}_{semilla}.pkl')
            with ruta.open('rb') as f:
                modelo = pickle.load(f)
            modelos[(exp, semilla)] = modelo.cpu().eval()
    return modelos


def _cobertura(n_tierra, pred_validas, mascara):
    return {'n_tierra': int(n_tierra), 'n_validos': int(pred_validas.sum()),
            'n_predichos': int(pred_validas.sum()), 'n_sin_prediccion': int(n_tierra - pred_validas.sum()),
            'n_poblacion': int(mascara.sum())}


def _tabla_matriz(cm, meta):
    tabla = metricas_por_clase(cm)
    soporte = np.asarray(cm).sum(axis=1)
    recall = np.divide(np.diag(cm), soporte, out=np.zeros(9), where=soporte > 0)
    tabla['balanced_accuracy'] = float(recall[soporte > 0].mean()) if np.any(soporte > 0) else np.nan
    for k, v in meta.items():
        tabla[k] = v
    return tabla


def _independiente(datos, pred, manual, mascara_grupo, meta):
    filas = []
    mapa = a_tres_clases(pred)
    for fuente in ('WorldCover intersection Esri', 'manual photointerpretation'):
        meta_fuente = dict(meta)
        if fuente.startswith('World'):
            ref = datos['referencia']
            valido = mascara_grupo & np.isin(ref, [1, 2, 3]) & (pred < 9)
            y, yp = ref[valido], mapa[valido]
            excluidos = int((mascara_grupo & np.isin(ref, [1, 2, 3]) & (pred >= 9)).sum())
        elif manual is not None:
            rr = manual.fila.to_numpy(dtype=int)
            cc = manual.columna.to_numpy(dtype=int)
            ref = manual.clase_real.to_numpy(dtype=float, na_value=np.nan)
            pred_puntos = pred[rr, cc]
            elegibles = np.isin(ref, [1, 2, 3])
            valido = elegibles & (pred_puntos < 9)
            y, yp = ref[valido].astype(int), a_tres_clases(pred_puntos[valido])
            excluidos = int((elegibles & (pred_puntos >= 9)).sum())
            ponderados = manual.loc[valido].copy()
            ponderados['clase_modelo'] = yp
            estimacion = estimar_srs(ponderados, 'clase_modelo')
            disponibles = datos['tierra'] & (pred < 9)
            meta_fuente.update(_cobertura(datos['tierra'].sum(), disponibles, disponibles))
        else:
            continue
        cm = confusion_matrix(y, yp, labels=[1, 2, 3])
        soporte, predicho, tp = cm.sum(1), cm.sum(0), np.diag(cm)
        den = soporte + predicho
        f1 = np.divide(2*tp, den, out=np.zeros(3), where=den > 0)
        if fuente.startswith('manual'):
            for c in range(3):
                prec = estimacion[f'UA_{c+1}']['estimacion']
                rec = estimacion[f'PA_{c+1}']['estimacion']
                f1[c] = (0. if rec == 0 else 2 * prec * rec / (prec + rec)) if rec is not None and (prec is not None or rec == 0) else np.nan
        for c in range(3):
            lo, hi = wilson(int(tp[c]), int(soporte[c]))
            filas.append({**meta_fuente, 'fuente': fuente, 'clase': c+1, 'soporte': int(soporte[c]),
                          'f1': float(f1[c]) if soporte[c] else np.nan,
                          'recall_wilson_inferior': lo, 'recall_wilson_superior': hi,
                          'n_excluidos_sin_prediccion': excluidos,
                          'rotulo': 'independent validation (3 macroclasses)',
                          'nota': 'Wilson descriptive for spatially separated stratified points' if fuente.startswith('manual') else 'semi-independent agreement of two map products'})
        presentes = soporte > 0
        filas.append({**meta_fuente, 'fuente': fuente, 'clase': 'macro_con_soporte', 'soporte': int(soporte.sum()),
                      'f1': float(np.nanmean(f1[presentes])) if presentes.any() and np.isfinite(f1[presentes]).any() else np.nan,
                      'n_excluidos_sin_prediccion': excluidos,
                      'rotulo': 'independent validation (3 macroclasses)',
                      'nota': 'Wilson descriptive for spatially separated stratified points' if fuente.startswith('manual') else 'semi-independent agreement of two map products'})
    return filas


def _preparar_destino(nombre, modelos):
    isla, anio, grupo = DESTINOS[nombre]
    etapa = dw_v4._etapa()
    cfg = dw_v4._config()
    rutas = [RAIZ / f'data/interim/1b/{isla}_{anio}_{t}.tif' for t in ('calida', 'garua')]
    rutas += [RAIZ / f'data/interim/dem30/{isla}_{d}.tif' for d in ('elevacion', 'pendiente')]
    with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo, \
         np.load(RAIZ / f'data/processed/dw_limpio/{isla}_{anio}.npz') as limpio:
        conteos = cubo['conteos']
        cruda = moda_anual(conteos)
        H, n = entropia_votos(conteos), conteos.sum(axis=0)
        tau = mascara_tau(f_valid(cubo['meses_validos']), cfg['tau'])
        forma, trans, crs = cruda.shape, Affine(*cubo['transform']), str(cubo['crs'])
        tierra_cubo = cubo['tierra'].astype(bool)
        y = limpio['etiquetas9'].copy()
        ret_v3 = limpio['retenido'].astype(bool)
    tierra = mascara_terrestre(RAIZ / etapa['islas']['aoi'][isla], forma, trans, crs) & tierra_cubo
    particion = 'sc' if isla == 'san_cristobal' else isla
    bloque_mask = mascara_bloques(forma, trans, etapa['particiones']['bloque_m'],
                                   RAIZ / f'results/stage1b_registro/particiones_{particion}.csv', grupo)
    grupo_mask = tierra & bloque_mask
    zona_inferencia = grupo_mask if isla == 'san_cristobal' else tierra
    cortes = dw_v4._seleccion_pool(_seleccion()['q*'])[1]
    ret_alt = dw_v4.retenido_por_umbral(H, n, cruda, tau, cortes)
    bx, by = block_indices(forma, trans, etapa['particiones']['bloque_m'])
    bloques = bx * 1000003 + by
    with rasterio.open(RAIZ / f'data/reference/referencias_{isla}_30m.tif') as src:
        if (src.shape, src.transform, str(src.crs)) != (forma, trans, crs):
            raise ValueError('Referencia desalineada')
        referencia = src.read(1)
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer_9c.json')
    minimo = etapa['composicion']['min_observaciones_por_pixel_temporada_anio']
    preds = {key: np.full(forma, 255, dtype=np.uint8) for key in modelos}
    with ExitStack() as stack, solo_cpu(), torch.inference_mode():
        fuentes = [stack.enter_context(rasterio.open(r)) for r in rutas]
        if any((f.shape, f.transform, str(f.crs)) != (forma, trans, crs) for f in fuentes):
            raise ValueError('Rásteres desalineados')
        torch.set_num_threads(2)
        for fila in range(0, forma[0], 128):
            ventana = Window(0, fila, forma[1], min(128, forma[0] - fila))
            sl = slice(fila, fila + int(ventana.height))
            capas = [f.read(list(range(1, 8)), window=ventana, masked=True).astype('float32').filled(np.nan) for f in fuentes[:2]]
            dem = [f.read(1, window=ventana, masked=True).astype('float32').filled(np.nan) for f in fuentes[2:]]
            validos = zona_inferencia[sl] & np.isfinite(dem[0]) & np.isfinite(dem[1])
            for capa in capas:
                validos &= np.isfinite(capa[:6]).all(axis=0) & (capa[6] >= minimo)
            if not validos.any():
                continue
            x = np.column_stack([capa[i][validos] / 10000 for capa in capas for i in range(6)] + [d[validos] for d in dem]).astype('float32')
            x[:, :12] = normalizador(x[:, :12])
            xt = torch.as_tensor(x, device='cpu')
            for key, modelo in modelos.items():
                salida = []
                for lote in xt.split(8192):
                    salida.append(modelo(lote).argmax(1).numpy())
                preds[key][sl][validos] = np.concatenate(salida).astype('uint8')
    return {'isla': isla, 'anio': anio, 'grupo': grupo, 'tierra': tierra, 'grupo_mask': grupo_mask,
            'y': y, 'cruda': cruda, 'ret_v3': ret_v3, 'ret_alt': ret_alt, 'bloques': bloques,
            'referencia': referencia, 'transform': np.array(trans[:6]), 'preds': preds}


def evaluar_destinos():
    """Evalúa una vez los destinos; rechaza cualquier salida existente."""
    verificar_congelado()
    raiz_m = RAIZ / 'results/metrics/v4'
    raiz_p = RAIZ / 'results/models/v4'
    salidas = []
    for nombre, (isla, _, _) in DESTINOS.items():
        salidas += [raiz_m / f'metricas_{nombre}.csv', raiz_m / f'matrices_{nombre}.npz',
                    raiz_m / f'independiente_{nombre}.csv', raiz_p / f'datos_{nombre}.npz']
        salidas += [raiz_p / f'pred_{nombre}_{e}_{s}.npz' for e in EXPERIMENTOS for s in dw_v4._config()['semillas_modelo']]
    salidas.append(raiz_m / 'control_fernandina.csv')
    existentes = [p for p in salidas if p.exists()]
    if existentes:
        raise FileExistsError(existentes[0])
    modelos = _modelos()
    for nombre in DESTINOS:
        datos = _preparar_destino(nombre, modelos)
        isla, anio, grupo = datos['isla'], datos['anio'], datos['grupo']
        zona = datos['grupo_mask']
        manual = None
        if isla != 'san_cristobal':
            base = RAIZ / 'data/reference/validacion'
            manual = validar_etiquetas(pd.read_csv(base / f'tabla_maestra_{isla}.csv'),
                                        pd.read_csv(base / f'puntos_ciegos_{isla}_etiquetado.csv'))
        filas, independientes, matrices, control = [], [], {}, []
        for (exp, semilla), pred in datos['preds'].items():
            with (raiz_p / f'pred_{nombre}_{exp}_{semilla}.npz').open('xb') as f:
                np.savez_compressed(f, pred=pred)
            validos = zona & (pred < 9)
            base = validos & (datos['y'] < 9)
            poblaciones = {'P_todos': (base, datos['y']), 'P_cruda': (base, datos['cruda']),
                           'P_ret_v3': (base & datos['ret_v3'], datos['y']),
                           'P_ret_alt': (base & datos['ret_alt'], datos['y'])}
            for poblacion, (mask, etiquetas) in poblaciones.items():
                cm = confusion_matrix(etiquetas[mask], pred[mask], labels=np.arange(9))
                matrices[f'{poblacion}_{exp}_{semilla}'] = cm
                meta = {'destino': nombre, 'anio': anio, 'grupo': grupo, 'experimento': exp,
                        'semilla': semilla, 'poblacion': poblacion,
                        'rotulo': ('selection set; ' if nombre == 'sc_validacion' else '') + 'agreement with Dynamic World' + ('; selection-biased, optimistic' if poblacion.startswith('P_ret') else ''),
                        **_cobertura(zona.sum(), validos, mask)}
                filas.append(_tabla_matriz(cm, meta))
            meta_ind = {'destino': nombre, 'experimento': exp, 'semilla': semilla,
                        **_cobertura(zona.sum(), validos, validos)}
            independientes.extend(_independiente(datos, pred, manual, zona, meta_ind))
            if nombre == 'fernandina':
                for territorio, area in (('evaluation blocks', zona), ('full land', datos['tierra'])):
                    compartida = area & (pred < 9)
                    n_tierra = int(area.sum())
                    cobertura = _cobertura(n_tierra, compartida, compartida)
                    km2 = n_tierra * abs(datos['transform'][0] * datos['transform'][4]) / 1e6
                    for fuente, mapa in ((exp, pred), ('DW raw', datos['cruda']), ('DW clean', datos['y'])):
                        control.append({'territorio': territorio, 'experimento': exp, 'semilla': semilla,
                            'fuente': fuente, **cobertura, 'n_crops': int((compartida & (mapa == 4)).sum()),
                            'n_built': int((compartida & (mapa == 6)).sum()), 'km2_denominador': km2,
                            'nota': 'Same predicted pixels; absent pseudo-label does not imply actual absence'})
        pd.concat(filas, ignore_index=True).to_csv(raiz_m / f'metricas_{nombre}.csv', index=False)
        pd.DataFrame(independientes).to_csv(raiz_m / f'independiente_{nombre}.csv', index=False)
        np.savez_compressed(raiz_m / f'matrices_{nombre}.npz', **matrices)
        np.savez_compressed(raiz_p / f'datos_{nombre}.npz', **{k: datos[k] for k in ('tierra','grupo_mask','y','cruda','ret_v3','ret_alt','bloques','referencia','transform')})
        if nombre == 'fernandina':
            pd.DataFrame(control).to_csv(raiz_m / 'control_fernandina.csv', index=False)
        print('Evaluación completada:', nombre, flush=True)


def _f1_matrices(matrices):
    matrices = np.asarray(matrices, dtype=float)
    soporte = matrices.sum(axis=-1)
    predicho = matrices.sum(axis=-2)
    tp = np.diagonal(matrices, axis1=-2, axis2=-1)
    f1 = np.divide(2 * tp, soporte + predicho, out=np.zeros_like(tp), where=(soporte + predicho) > 0)
    f1 = np.where(soporte > 0, f1, np.nan)
    presentes = np.sum(soporte > 0, axis=-1)
    macro = np.divide(np.nansum(f1, axis=-1), presentes, out=np.full(presentes.shape, np.nan), where=presentes > 0)
    return np.concatenate((f1, macro[..., None]), axis=-1)


def _indices_remuestreo(n_bloques, replicas, semilla):
    if n_bloques < 1 or replicas < 1:
        raise ValueError('Se requieren bloques y réplicas')
    rng = np.random.default_rng(semilla)
    return rng.integers(n_bloques, size=(replicas, n_bloques))


def contrastes_pareados(matrices, remuestras):
    """Contrastes entre matrices bloque×experimento×semilla, con remuestra común."""
    matrices = np.asarray(matrices)
    if matrices.ndim != 5 or matrices.shape[1] != len(EXPERIMENTOS) or matrices.shape[-2:] != (9, 9):
        raise ValueError('Matrices de bloques inválidas')
    n = len(matrices)
    if np.any(remuestras < 0) or np.any(remuestras >= n):
        raise ValueError('Bloque de remuestra inválido')
    pesos = np.zeros((len(remuestras), n), dtype=np.float64)
    for i, indices in enumerate(remuestras):
        pesos[i] = np.bincount(indices, minlength=n)
    suma = matrices.sum(axis=0)
    replicas = (pesos @ matrices.reshape(n, -1).astype(float)).reshape((len(remuestras),) + matrices.shape[1:])
    original = np.nanmean(_f1_matrices(suma), axis=1)
    boot = np.nanmean(_f1_matrices(replicas), axis=2)
    indice = {e: i for i, e in enumerate(EXPERIMENTOS)}
    pares = {}
    for base in ('E0', 'E0r'):
        for exp in ('E1', 'E2', 'E3'):
            pares[f'{exp}-{base}'] = {exp: 1, base: -1}
        pares[f'interaccion_{base}'] = {'E3': 1, 'E2': -1, 'E1': -1, base: 1}
    pares['E2b-E2'] = {'E2b': 1, 'E2': -1}
    pares['E0r-E0'] = {'E0r': 1, 'E0': -1}
    soporte = matrices[:, 0, 0].sum(axis=(0, 2))
    bloques_clase = (matrices[:, 0, 0].sum(axis=-1) > 0).sum(axis=0)
    filas = []
    for nombre, coef in pares.items():
        delta = sum(v * original[indice[e]] for e, v in coef.items())
        muestras = sum(v * boot[:, indice[e]] for e, v in coef.items())
        for clase in range(10):
            suficiente = clase == 9 or (soporte[clase] >= dw_v4._config()['soporte_minimo'] and bloques_clase[clase] >= 3)
            vals = muestras[:, clase]
            vals = vals[np.isfinite(vals)]
            limite = np.quantile(vals, [.025, .975]).tolist() if suficiente and len(vals) else [None, None]
            filas.append({'contraste': nombre, 'clase': 'macro' if clase == 9 else str(clase),
                          'delta': float(delta[clase]) if suficiente and np.isfinite(delta[clase]) else np.nan,
                          'ic95_inferior': limite[0], 'ic95_superior': limite[1],
                          'soporte': int(soporte.sum() if clase == 9 else soporte[clase]),
                          'n_bloques': int(n if clase == 9 else bloques_clase[clase]),
                          'estado': 'estimado' if suficiente and len(vals) else 'evidencia insuficiente'})
    return pd.DataFrame(filas)


def contrastes():
    verificar_congelado()
    raiz = RAIZ / 'results/metrics/v4'
    salidas = [raiz / f'contrastes_{d}.csv' for d in DESTINOS]
    if any(p.exists() for p in salidas):
        raise FileExistsError(next(p for p in salidas if p.exists()))
    bootstrap = dw_v4._etapa()['evaluacion']['intervalos']
    for destino in DESTINOS:
        with np.load(RAIZ / f'results/models/v4/datos_{destino}.npz') as d:
            with np.load(RAIZ / f'results/models/v4/pred_{destino}_E0_0.npz') as p:
                mask = d['grupo_mask'] & (d['y'] < 9) & (p['pred'] < 9)
            y, bloque = d['y'][mask], d['bloques'][mask]
        bloques, inv = np.unique(bloque, return_inverse=True)
        matrices = np.zeros((len(bloques), len(EXPERIMENTOS), len(dw_v4._config()['semillas_modelo']), 9, 9), dtype=np.int64)
        for i, exp in enumerate(EXPERIMENTOS):
            for j, semilla in enumerate(dw_v4._config()['semillas_modelo']):
                with np.load(RAIZ / f'results/models/v4/pred_{destino}_{exp}_{semilla}.npz') as p:
                    pred = p['pred'][mask]
                valido = pred < 9
                codigo = inv[valido] * 81 + y[valido].astype(int) * 9 + pred[valido].astype(int)
                matrices[:, i, j] = np.bincount(codigo, minlength=len(bloques)*81).reshape(-1, 9, 9)
        remuestras = _indices_remuestreo(len(bloques), bootstrap['remuestreos'], bootstrap['semilla'])
        tabla = contrastes_pareados(matrices, remuestras)
        tabla.insert(0, 'destino', destino)
        tabla.to_csv(raiz / f'contrastes_{destino}.csv', index=False)
        print('Contrastes:', destino, flush=True)


def veredicto(criterios):
    if all(criterios[k] for k in ('D1', 'D2', 'D3', 'D4', 'D5')):
        return 'v4 selected'
    if criterios['D1'] and (not criterios['D3'] or not criterios['D5']):
        return 'agreement-only improvement'
    return 'no sufficient evidence / negative result'


def _parametros_plan():
    """Lee los umbrales fijados en el preregistro que faltan del YAML congelado."""
    import re
    plan = (RAIZ / 'docs/plans/70-etapa-19b-v4-plan-y-preregistro.md').read_text()
    brief = (RAIZ / 'docs/plans/73-v4-fase-b-brief-codex.md').read_text()
    def tomar(patron, texto):
        m = re.search(patron, texto)
        if not m:
            raise RuntimeError('No se encuentra el umbral preregistrado: ' + patron)
        return m.group(1)
    def numero(s):
        return float(s.replace(' ', '').replace(',', '.'))
    return {'destinos_minimos': int(tomar(r'en \*\*≥\s*(\d+) de 3\*\* destinos', plan)),
            'proporcion_mayoritaria': numero(tomar(r'con ≥(\d+(?:[.,]\d+)?) % de los píxeles', plan))/100,
            'ic_d2_min': numero(tomar(r'límite inferior del IC ≥ (−\d+[,.]\d+)', plan).replace('−','-')),
            'soporte_raro': int(numero(tomar(r'soporte v3 < ([\d ]+):', plan))),
            'factor_raro': int(tomar(r'soporte v4 ≥ (\d+)× v3', plan)),
            'anios_built': int(tomar(r'`built` presente en ≥(\d+) años', plan)),
            'bloques_min': int(tomar(r'≥(\d+) bloques; si no', brief))}


def decidir():
    verificar_congelado()
    raiz = RAIZ / 'results/metrics/v4'
    salida = raiz / 'decision.json'
    if salida.exists():
        raise FileExistsError(salida)
    cfg, reglas = dw_v4._config(), _parametros_plan()
    semillas = cfg['semillas_modelo']
    modelos_iguales = all(json.loads((raiz / f'entrenamiento_E0r_{s}.json').read_text())['e0_equivale_e0r'] for s in semillas)
    bases = ('E0',) if modelos_iguales else ('E0', 'E0r')
    destinos = ('sc_prueba', 'isabela', 'fernandina')
    resultado = {'e0_equivale_e0r': modelos_iguales, 'bases': {}, 'parametros_plan': reglas}
    for base in bases:
        detalles_d1, detalles_d2, detalles_d3 = [], [], []
        for destino in destinos:
            met = pd.read_csv(raiz / f'metricas_{destino}.csv')
            con = pd.read_csv(raiz / f'contrastes_{destino}.csv', dtype={'clase': str})
            fila = con[(con.contraste == f'E3-{base}') & (con.clase == 'macro')].iloc[0]
            datos_base = met[(met.experimento == base) & (met.poblacion == 'P_todos') & (met.clase == 'macro_con_soporte')].f1
            desv = float(datos_base.std(ddof=1))
            cumple = bool(fila.delta >= cfg['delta'] and fila.ic95_inferior > 0 and fila.ic95_inferior > desv)
            detalles_d1.append({'destino': destino, 'delta': float(fila.delta), 'ic95_inferior': float(fila.ic95_inferior), 'ic95_superior': float(fila.ic95_superior), 'desv_base': desv, 'cumple': cumple})
            ref = met[(met.experimento == base) & (met.poblacion == 'P_todos') & (met.semilla == semillas[0])]
            total = float(ref.loc[ref.clase == 'macro_con_soporte', 'soporte_ref'].iloc[0])
            for clase in range(9):
                soporte = float(ref.loc[ref.clase == str(clase), 'soporte_ref'].iloc[0])
                if total and soporte / total >= reglas['proporcion_mayoritaria']:
                    f = con[(con.contraste == f'E3-{base}') & (con.clase == str(clase))].iloc[0]
                    bien = bool(pd.notna(f.delta) and pd.notna(f.ic95_inferior) and f.delta >= -cfg['delta'] and f.ic95_inferior >= reglas['ic_d2_min'])
                    detalles_d2.append({'destino': destino, 'clase': clase, 'proporcion': soporte/total,
                        'delta': float(f.delta) if pd.notna(f.delta) else None,
                        'ic95_inferior': float(f.ic95_inferior) if pd.notna(f.ic95_inferior) else None, 'cumple': bien})
            ind = pd.read_csv(raiz / f'independiente_{destino}.csv', dtype={'clase': str})
            fuentes = ['WorldCover intersection Esri'] + (['manual photointerpretation'] if destino in ('isabela','fernandina') else [])
            for fuente in fuentes:
                d = ind[(ind.fuente == fuente) & (ind.clase == 'macro_con_soporte')]
                v0 = float(d[d.experimento == base].f1.mean())
                v3 = float(d[d.experimento == 'E3'].f1.mean())
                delta = v3-v0
                detalles_d3.append({'destino': destino, 'fuente': fuente, 'f1_base': v0, 'f1_e3': v3, 'delta': delta, 'cumple': bool(np.isfinite(delta) and delta >= -cfg['delta'])})
        entren_base = json.loads((raiz / f'entrenamiento_{"E0r" if base == "E0r" else "E0r"}_{semillas[0]}.json').read_text())
        entren_v4 = json.loads((raiz / f'entrenamiento_E3_{semillas[0]}.json').read_text())
        soporte_base = (json.loads((RAIZ / cfg['presupuesto_fuente']).read_text())['conteos_clase'] if base == 'E0' else entren_base['conteos_clase'])
        detalle_clases = []
        for c, n in enumerate(soporte_base):
            if n < reglas['soporte_raro']:
                nuevo, disponible = entren_v4['conteos_clase'][c], entren_v4['retenidos_clase'][c]
                detalle_clases.append({'clase': c, 'base': n, 'e3': nuevo, 'disponible': disponible,
                                       'cumple': nuevo >= reglas['factor_raro']*n or nuevo == disponible})
        d4 = all(x['cumple'] for x in detalle_clases) and len(entren_v4['anios_built']) >= reglas['anios_built']
        control = pd.read_csv(raiz / 'control_fernandina.csv')
        def area(exp):
            tabla = control[(control.territorio == 'evaluation blocks') & (control.experimento == exp) & (control.fuente == exp)]
            return float((tabla.n_crops + tabla.n_built).mean())
        a0, a3 = area(base), area('E3')
        checks = {'D1': sum(x['cumple'] for x in detalles_d1) >= reglas['destinos_minimos'],
                  'D2': bool(detalles_d2) and all(x['cumple'] for x in detalles_d2),
                  'D3': len(detalles_d3) == 5 and all(x['cumple'] for x in detalles_d3),
                  'D4': d4, 'D5': a3 <= a0}
        resultado['bases'][base] = {'D1': {'cumple': checks['D1'], 'destinos': detalles_d1},
            'D2': {'cumple': checks['D2'], 'clases': detalles_d2},
            'D3': {'cumple': checks['D3'], 'fuentes': detalles_d3},
            'D4': {'cumple': checks['D4'], 'clases': detalle_clases, 'anios_built': entren_v4['anios_built']},
            'D5': {'cumple': checks['D5'], 'e0_pixeles': a0, 'e3_pixeles': a3}, 'veredicto': veredicto(checks)}
    conjunto = {k: all(resultado['bases'][b][k]['cumple'] for b in bases) for k in ('D1','D2','D3','D4','D5')}
    resultado['veredicto'] = veredicto(conjunto)
    with salida.open('x') as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')
    return resultado


def _tabla_md(df, index=False):
    tabla = df.reset_index() if index else df
    cabecera = '| ' + ' | '.join(map(str, tabla.columns)) + ' |'
    separador = '| ' + ' | '.join(['---'] * len(tabla.columns)) + ' |'
    filas = ['| ' + ' | '.join(str(x).replace('|', '\\|') for x in fila) + ' |'
             for fila in tabla.itertuples(index=False, name=None)]
    return '\n'.join([cabecera, separador, *filas])


def generar_informe():
    """Construye el informe desde los agregados ya guardados."""
    raiz = RAIZ / 'results/metrics/v4'
    informe = RAIZ / 'results/v4_informe.md'
    if informe.exists():
        raise FileExistsError(informe)
    seleccion = _seleccion()
    decision = json.loads((raiz / 'decision.json').read_text())
    e0 = json.loads((RAIZ / dw_v4._config()['presupuesto_fuente']).read_text())
    entrenamientos = {'E0': e0}
    for exp in ('E1', 'E2', 'E3', 'E2b'):
        entrenamientos[exp] = json.loads((raiz / f'entrenamiento_{exp}_0.json').read_text())
    soporte = pd.DataFrame({e: d['conteos_clase'] for e, d in entrenamientos.items()})
    soporte.index.name = 'class_id'
    partes = ['# Stage 19B: preregistered v4 evaluation',
              f"Selection: Q* = {seleccion['Q*']}; q* = {seleccion['q*']}.",
              '## Training support by class', _tabla_md(soporte, index=True),
              '## Ablation and interaction: P_todos agreement with Dynamic World']
    for destino in ('sc_prueba', 'isabela', 'fernandina'):
        c = pd.read_csv(raiz / f'contrastes_{destino}.csv')
        c = c[(c.clase.astype(str) == 'macro') & c.contraste.isin(['E1-E0','E2-E0','E3-E0','E2b-E2','interaccion_E0'])]
        partes += [f'### {destino}', _tabla_md(c[['contraste','delta','ic95_inferior','ic95_superior']])]
    partes += ['## Independent and semi-independent references']
    for destino in ('sc_prueba', 'isabela', 'fernandina'):
        d = pd.read_csv(raiz / f'resumen_independiente_{destino}.csv')
        d = d[(d.clase == 'macro_con_soporte') & d.experimento.isin(['E0','E3'])]
        partes += [f'### {destino}', _tabla_md(d[['fuente','experimento','f1_mean','f1_std']])]
    partes += ['Manual estimates use stratified weights; Wilson intervals are descriptive because points have a minimum spatial separation.',
               'The previous Isabela audit uses P_ret_v3; P_todos uses all valid pixels with clean Dynamic World labels.',
               '## Majority classes and preregistered decision']
    for base, contenido in decision['bases'].items():
        partes += [f'### Compared with {base}', _tabla_md(pd.DataFrame(contenido['D2']['clases'])),
                   _tabla_md(pd.DataFrame([{'criterion': k, 'passed': contenido[k]['cumple']} for k in ('D1','D2','D3','D4','D5')]))]
    partes += [f"Verdict: **{decision['veredicto']}**."]
    with informe.open('x') as f:
        f.write('\n\n'.join(partes) + '\n')
    return informe


def generar_agregados():
    """Resume media y desviación entre semillas sin sobrescribir archivos."""
    raiz = RAIZ / 'results/metrics/v4'
    salidas = [raiz / f'resumen_{tipo}_{destino}.csv' for destino in DESTINOS for tipo in ('metricas', 'independiente')]
    existentes = [p for p in salidas if p.exists()]
    if existentes:
        raise FileExistsError(existentes[0])
    for destino in DESTINOS:
        for tipo in ('metricas', 'independiente'):
            df = pd.read_csv(raiz / f'{tipo}_{destino}.csv')
            claves = ['destino', 'experimento', 'clase'] + (['poblacion'] if tipo == 'metricas' else ['fuente'])
            medidas = [c for c in ('f1', 'iou', 'precision', 'recall', 'balanced_accuracy') if c in df]
            resumen = df.groupby(claves, dropna=False)[medidas].agg(['mean', 'std'])
            resumen.columns = [f'{nombre}_{estadistico}' for nombre, estadistico in resumen.columns]
            with (raiz / f'resumen_{tipo}_{destino}.csv').open('x') as f:
                resumen.reset_index().to_csv(f, index=False)
