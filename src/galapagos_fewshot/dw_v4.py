"""Fase A del pipeline v4 de Dynamic World."""
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from .dw_datos import cargar_isla
from .dw_estudiante import entrenar
from .mlp import Standardizer

RAIZ = Path(__file__).resolve().parents[2]


# All spatial filtering is performed before pixel values leave the loader.
import hashlib
import math
import pickle
import time
from functools import lru_cache

import pandas as pd
from affine import Affine
from sklearn.metrics import confusion_matrix

from .dw_cubo import entropia_votos, moda_anual, f_valid, mascara_tau
from .dw_limpieza import mascara_bloques, ajustar_umbrales


def _config():
    return yaml.safe_load((RAIZ / 'configs/dw_v4.yaml').read_text())


def _etapa():
    return yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())


def _hash(ruta):
    h = hashlib.sha256()
    with Path(ruta).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verificar_preregistro():
    registro = json.loads((RAIZ / 'results/metrics/v4/preregistro.json').read_text())
    for campo in ('plan', 'config'):
        if _hash(RAIZ / registro[campo]) != registro['sha256_' + campo]:
            raise RuntimeError('Preregistro alterado: ' + campo)


def _archivos_v3():
    patrones = ['results/metrics/dw_*_9c*.json', 'results/models/*_9c.pkl',
                'results/models/dw_standardizer_9c.json', 'data/processed/dw_cubo/*.npz',
                'data/processed/dw_limpio/*.npz']
    return sorted({p for patron in patrones for p in RAIZ.glob(patron)})


def manifiesto_v3():
    destino = RAIZ / 'results/metrics/v4/manifiesto_v3.json'
    if destino.exists():
        raise FileExistsError(destino)
    archivos = {str(p.relative_to(RAIZ)): _hash(p) for p in _archivos_v3()}
    with destino.open('x') as f:
        json.dump(archivos, f, indent=2)
    return archivos


def verificar_v3_intacto():
    anterior = json.loads((RAIZ / 'results/metrics/v4/manifiesto_v3.json').read_text())
    actual = {str(p.relative_to(RAIZ)): _hash(p) for p in _archivos_v3()}
    return anterior == actual


def puntuacion_confianza(conteos):
    return entropia_votos(conteos), np.asarray(conteos).sum(axis=0)


def _desempate(anio, indice, semilla):
    # SplitMix64: a deterministic hash of the pixel identity and sample seed.
    with np.errstate(over='ignore'):
        z = np.asarray(indice, dtype=np.uint64) ^ (np.asarray(anio, dtype=np.uint64) << np.uint64(32)) ^ np.uint64(semilla)
        z = z + np.uint64(0x9e3779b97f4a7c15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
        return z ^ (z >> np.uint64(31))


def retencion_pool_entrenamiento(H, n, moda_original, valido_tau, anio, indice_plano, q, semilla):
    H, n, moda_original, valido_tau, anio, indice_plano = np.broadcast_arrays(H, n, moda_original, valido_tau, anio, indice_plano)
    if not 0 < q <= 1:
        raise ValueError('Cuantil inválido')
    forma = H.shape
    H, n, moda_original, valido_tau, anio, indice_plano = (v.ravel() for v in (H, n, moda_original, valido_tau, anio, indice_plano))
    ret = np.zeros(H.size, dtype=bool)
    cortes = {}
    for clase in np.unique(moda_original[valido_tau & np.isfinite(H)]):
        indices = np.flatnonzero(valido_tau & np.isfinite(H) & (moda_original == clase))
        hashes = _desempate(anio[indices], indice_plano[indices], semilla)
        orden = np.lexsort((indice_plano[indices], anio[indices], hashes, -n[indices].astype(float), H[indices]))
        escogidos = indices[orden[:math.ceil(q * len(indices))]]
        ret[escogidos] = True
        ultimo = escogidos[-1]
        cortes[int(clase)] = (float(H[ultimo]), float(n[ultimo]))
    return ret.reshape(forma), cortes


def retenido_por_umbral(H, n, moda_original, valido_tau, cortes):
    ret = np.zeros(np.shape(H), dtype=bool)
    for clase, (h, escenas) in cortes.items():
        ret |= np.asarray(valido_tau) & (moda_original == int(clase)) & ((H < h) | ((H == h) & (n >= escenas)))
    return ret


@lru_cache(maxsize=1)
def _pool_umbral():
    etapa = _etapa()
    valores = {k: [] for k in ('H', 'n', 'moda', 'anio', 'indice')}
    for anio in etapa['anios']['entrenamiento']:
        with np.load(RAIZ / f'data/processed/dw_cubo/san_cristobal_{anio}.npz') as cubo:
            votos = cubo['conteos']
            H, n = puntuacion_confianza(votos)
            moda = moda_anual(votos)
            bloques = mascara_bloques(moda.shape, Affine(*cubo['transform']), etapa['particiones']['bloque_m'],
                                       RAIZ / 'results/stage1b_registro/particiones_sc.csv', 'entrenamiento')
            valido = bloques & mascara_tau(f_valid(cubo['meses_validos']), _config()['tau']) & np.isfinite(H)
            idx = np.flatnonzero(valido)
            H, n, moda = H.ravel()[idx], n.ravel()[idx], moda.ravel()[idx]
            for k, v in (('H', H), ('n', n), ('moda', moda),
                         ('anio', np.full(len(idx), anio)), ('indice', idx)):
                valores[k].append(v)
    return {k: np.concatenate(v) for k, v in valores.items()}


def umbrales_por_clase(anios, q, regla):
    if sorted(anios) != sorted(_etapa()['anios']['entrenamiento']):
        raise PermissionError('Solo años de entrenamiento SC')
    if regla == 'v3':
        cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
        cfg['anios_entrenamiento'] = anios
        cfg['cuantil'] = q
        return {int(k): (v, 0.) for k, v in ajustar_umbrales(anios, cfg, _etapa()['particiones']['bloque_m'])['umbrales'].items()}
    if regla != 'sin_empates':
        raise ValueError('Regla desconocida')
    p = _pool_umbral()
    return retencion_pool_entrenamiento(p['H'], p['n'], p['moda'], np.ones(len(p['H']), bool), p['anio'], p['indice'], q, _config()['semilla_muestra'])[1]


def asignar_cuotas(disponible, total, esquema):
    disponible = np.asarray(disponible, dtype=int)
    if (disponible < 0).any() or total < 0 or esquema not in ('prop', 'sqrt', 'eq'):
        raise ValueError('Cuotas inválidas')
    cuotas = np.zeros_like(disponible)
    faltan = min(int(total), int(disponible.sum()))
    while faltan:
        libres = disponible - cuotas
        pesos = {'prop': disponible.astype(float), 'sqrt': np.sqrt(disponible), 'eq': np.ones(len(disponible))}[esquema]
        pesos[libres == 0] = 0
        ideales = faltan * pesos / pesos.sum()
        base = np.minimum(np.floor(ideales).astype(int), libres)
        cuotas += base
        faltan -= int(base.sum())
        if not faltan:
            break
        libres = disponible - cuotas
        orden = np.argsort(-(ideales - np.floor(ideales)), kind='stable')
        for i in orden:
            if faltan and libres[i] > 0:
                cuotas[i] += 1
                faltan -= 1
    return cuotas


def muestrear_estratificado(datos, retenido, presupuesto, esquema, semilla):
    rng = np.random.default_rng(semilla)
    y, anio, bloque = (np.asarray(datos[k]) for k in ('y9', 'anio', 'bloque'))
    retenido = np.asarray(retenido, dtype=bool) & (y >= 0) & (y < 9)
    disponible = np.bincount(y[retenido].astype(int), minlength=9)
    cuotas = asignar_cuotas(disponible, presupuesto, esquema)
    elegidos = []
    for clase, cuota in enumerate(cuotas):
        indices = np.flatnonzero(retenido & (y == clase))
        if not cuota:
            continue
        years, ny = np.unique(anio[indices], return_counts=True)
        por_anio = asignar_cuotas(ny, cuota, 'eq')
        for a, ca in zip(years, por_anio):
            ia = indices[anio[indices] == a]
            blocks, nb = np.unique(bloque[ia], return_counts=True)
            # Give each block a seat where the year quota permits it.
            base = np.ones(len(blocks), dtype=int) if ca >= len(blocks) else np.zeros(len(blocks), dtype=int)
            cb = base + asignar_cuotas(nb - base, int(ca - base.sum()), 'prop')
            for b, cantidad in zip(blocks, cb):
                if cantidad:
                    elegidos.extend(rng.choice(ia[bloque[ia] == b], cantidad, replace=False))
    return np.sort(np.asarray(elegidos, dtype=int))


def _validar_acceso(isla, grupo):
    if isla != 'san_cristobal' or grupo not in ('entrenamiento', 'validacion'):
        raise PermissionError('Solo entrenamiento y validación de San Cristóbal')


@lru_cache(maxsize=3)
def _datos(grupo, muestreador, semilla):
    _validar_acceso('san_cristobal', grupo)
    etapa = _etapa()
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer_9c.json')
    maximo = etapa['muestreo']['px_entrenamiento_por_anio'] if grupo == 'entrenamiento' and muestreador == 'v3' else None
    datos = cargar_isla('san_cristobal', etapa['anios'][grupo], grupo, normalizador, maximo_por_anio=maximo, semilla=semilla)
    indices = np.empty(len(datos['anio']), dtype=np.int64)
    for anio in etapa['anios'][grupo]:
        sel = datos['anio'] == anio
        with np.load(RAIZ / f'data/processed/dw_cubo/san_cristobal_{anio}.npz') as cubo:
            ancho = cubo['meses_validos'].shape[1]
        indices[sel] = datos['fila'][sel].astype(np.int64) * ancho + datos['columna'][sel]
    datos['indice_plano'] = indices
    return datos


@lru_cache(maxsize=4)
def _seleccion_pool(filtro):
    p = _pool_umbral()
    q = float(filtro[1:])
    mask, cortes = retencion_pool_entrenamiento(p['H'], p['n'], p['moda'], np.ones(len(p['H']), bool),
                                                 p['anio'], p['indice'], q, _config()['semilla_muestra'])
    claves = (p['anio'][mask].astype(np.int64) << 32) | p['indice'][mask]
    return np.sort(claves), cortes


def construir_entrenamiento(muestreador, filtro, semilla_muestra, *, anios, isla='san_cristobal', grupo='entrenamiento'):
    _validar_acceso(isla, grupo)
    if grupo != 'entrenamiento' or sorted(anios) != sorted(_etapa()['anios']['entrenamiento']):
        raise PermissionError('Solo se permiten años de entrenamiento SC')
    if muestreador not in ('v3', 'prop', 'sqrt', 'eq') or filtro not in _config()['filtros']:
        raise ValueError('Celda desconocida')
    datos = _datos('entrenamiento', 'v3' if muestreador == 'v3' else 'full', semilla_muestra)
    if filtro == 'v3':
        ret = datos['retenido'].copy()
    else:
        claves, _ = _seleccion_pool(filtro)
        keys = (datos['anio'].astype(np.int64) << 32) | datos['indice_plano']
        ret = np.isin(keys, claves, assume_unique=False, kind='sort')
    ret &= (datos['y9'] >= 0) & (datos['y9'] < 9)
    disponibles = np.bincount(datos['y9'][ret], minlength=9)
    if muestreador == 'v3':
        seleccion = np.flatnonzero(ret)
    else:
        presupuesto = json.loads((RAIZ / _config()['presupuesto_fuente']).read_text())['muestras_entrenamiento']
        seleccion = muestrear_estratificado(datos, ret, presupuesto, muestreador, semilla_muestra)
    salida = {k: v[seleccion] for k, v in datos.items()}
    salida['w'] = salida['peso']
    salida['retenidos_clase'] = disponibles.tolist()
    return salida


def _metricas_validacion(modelo, val):
    mask = (val['y9'] >= 0) & (val['y9'] < 9)
    x, y = val['x'][mask], val['y9'][mask]
    preds = []
    with torch.no_grad():
        for parte in np.array_split(x, max(1, math.ceil(len(x) / 4096))):
            preds.append(modelo(torch.as_tensor(parte, dtype=torch.float32)).argmax(1).numpy())
    cm = confusion_matrix(y, np.concatenate(preds), labels=np.arange(9))
    soporte = cm.sum(axis=1)
    den = soporte + cm.sum(axis=0)
    f1 = np.divide(2 * np.diag(cm), den, out=np.zeros(9), where=den > 0)
    clases = soporte >= _config()['soporte_minimo']
    return {'f1_macro': float(f1[clases].mean()), 'f1_clase': f1.tolist(),
            'soporte_validacion': soporte.tolist(), 'n_clases_promediadas': int(clases.sum())}


def entrenar_celda(muestreador, filtro, semilla_modelo, semilla_muestra=0, *, grupos=('entrenamiento', 'validacion'), isla='san_cristobal'):
    if isla != 'san_cristobal' or tuple(grupos) != ('entrenamiento', 'validacion'):
        raise PermissionError('Solo entrenamiento y validación de San Cristóbal')
    datos = construir_entrenamiento(muestreador, filtro, semilla_muestra, anios=_etapa()['anios']['entrenamiento'])
    val = _datos('validacion', 'v3', semilla_muestra)
    mascara_v = val['retenido'] & (val['y9'] >= 0) & (val['y9'] < 9)
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    torch.set_num_threads(2)
    modelo, resultado = entrenar(datos['x'], datos['y9'], datos['peso'], val['x'][mascara_v], val['y9'][mascara_v],
                                 cfg['estudiante'], semilla_modelo, 'sce', clases_dw=True)
    return {'modelo': modelo, 'conteos_clase': resultado['conteos_clase'], 'resultado': resultado,
            'retenidos_clase': datos['retenidos_clase'], 'validacion_comun': _metricas_validacion(modelo, val)}


def rejilla_seleccion():
    verificar_preregistro()
    ruta = RAIZ / 'results/metrics/v4/seleccion_rejilla.csv'
    if ruta.exists():
        raise FileExistsError(ruta)
    registros = []
    val = _datos('validacion', 'v3', _config()['semilla_muestra'])
    for muestreador in ('v3', *_config()['esquemas_cuota']):
        for filtro in _config()['filtros']:
            for semilla in _config()['semillas_seleccion']:
                inicio = time.perf_counter()
                if muestreador == 'v3' and filtro == 'v3':
                    with (RAIZ / f'results/models/dw_student_limpio_sce_{semilla}_9c.pkl').open('rb') as f:
                        modelo = pickle.load(f)
                    resultado = json.loads((RAIZ / f'results/metrics/dw_student_limpio_sce_{semilla}_9c.json').read_text())
                    datos = construir_entrenamiento('v3', 'v3', _config()['semilla_muestra'], anios=_etapa()['anios']['entrenamiento'])
                    conteos = resultado['conteos_clase']
                    retenidos = datos['retenidos_clase']
                    met = _metricas_validacion(modelo, val)
                else:
                    celda = entrenar_celda(muestreador, filtro, semilla, _config()['semilla_muestra'])
                    conteos, retenidos, met = celda['conteos_clase'], celda['retenidos_clase'], celda['validacion_comun']
                fila = {'muestreador': muestreador, 'filtro': filtro, 'semilla': semilla,
                        'n_entrenamiento': sum(conteos), 'f1_macro': met['f1_macro'],
                        'n_clases_promediadas': met['n_clases_promediadas'],
                        'n_clases_con_soporte': sum(n > 0 for n in met['soporte_validacion']),
                        'segundos': time.perf_counter() - inicio,
                        'poblacion': 'selection set (validation, agreement with Dynamic World)'}
                for i in range(9):
                    fila.update({f'n_clase_{i}': conteos[i], f'retenido_clase_{i}': retenidos[i],
                                 f'f1_clase_{i}': met['f1_clase'][i], f'soporte_clase_{i}': met['soporte_validacion'][i]})
                registros.append(fila)
                print(f'{muestreador} {filtro} {semilla}: {met["f1_macro"]:.4f}', flush=True)
    df = pd.DataFrame(registros)
    with ruta.open('x') as f:
        df.to_csv(f, index=False)
    return df


def elegir(rejilla):
    verificar_preregistro()
    ruta = RAIZ / 'results/metrics/v4/seleccion.json'
    if ruta.exists():
        raise FileExistsError(ruta)
    cfg = _config()
    base = rejilla[(rejilla.muestreador == 'v3') & (rejilla.filtro == 'v3')]
    if len(base) != len(cfg['semillas_seleccion']):
        raise ValueError('Falta E0')
    excluidas, puntuaciones = {}, {}
    def escoger(candidatos):
        elegibles = []
        for nombre, parte in candidatos:
            if len(parte) != len(cfg['semillas_seleccion']):
                raise ValueError('Celda incompleta: ' + nombre)
            motivos = []
            for i in range(9):
                if base[f'soporte_clase_{i}'].iloc[0] >= cfg['guarda_soporte'] and base[f'f1_clase_{i}'].mean() - parte[f'f1_clase_{i}'].mean() > cfg['guarda_perdida_f1']:
                    motivos.append(f'clase {i}: pérdida superior a {cfg["guarda_perdida_f1"]}')
            puntuaciones[nombre] = float(parte.f1_macro.mean())
            if motivos:
                excluidas[nombre] = motivos
            else:
                elegibles.append(nombre)
        if not elegibles:
            raise ValueError('Ninguna opción supera la guarda')
        mejor = max(puntuaciones[n] for n in elegibles)
        return next(n for n in elegibles if mejor - puntuaciones[n] < cfg['empate'])
    Q = escoger([(q, rejilla[(rejilla.muestreador == q) & (rejilla.filtro == 'v3')]) for q in cfg['esquemas_cuota']])
    q = escoger([(f, rejilla[(rejilla.muestreador == 'v3') & (rejilla.filtro == f)]) for f in cfg['filtros'][1:]])
    resultado = {'Q*': Q, 'q*': q, 'puntuaciones': puntuaciones, 'excluidas': excluidas,
                 'sha256_rejilla': _hash(RAIZ / 'results/metrics/v4/seleccion_rejilla.csv'),
                 'sha256_preregistro': _hash(RAIZ / 'results/metrics/v4/preregistro.json'), 'sha256_codigo': _hash(Path(__file__))}
    with ruta.open('x') as f:
        json.dump(resultado, f, indent=2, ensure_ascii=False)
    return resultado
