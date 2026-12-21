"""Rivales de píxel (MLP, RF, k-NN, LightGBM, XGBoost) en las configuraciones temporales, con las tres capas de evaluación."""
import argparse
import json
import pickle
import subprocess
import time

import numpy as np
import pandas as pd
import rasterio
import torch
import yaml

from . import NODATA
from . import resolucion_piloto as rp
from .baselines import make_xgb
from .dw_estudiante import entrenar
from .mlp import Standardizer, predict_proba
from .rivales_clasicos import CLASES, fabricar
from .rivales_validacion import METRICAS
from .validacion_evaluar import bootstrap_estratificado, estimar_srs, validar_etiquetas

MODELOS_PIXEL = ('mlp', 'rf', 'knn', 'lgbm', 'xgboost')
CONFIGURACIONES_TEMPORALES = ('mensual8', 'trimestral8', 'movil12')
COMPARADAS = ('anual8', 'trimestral8', 'mensual8', 'movil12')
SALIDA = rp.SALIDA / 'modelos'
CARPETA_MODELOS = rp.MODELOS / 'modelos'
CARPETA_MAPAS = rp.MODELOS / 'mapas'
CARPETA_VALIDEZ = rp.RAIZ / 'data/interim/resolucion_temporal'


def construir(modelo, semilla):
    """RF, k-NN y LightGBM como en el anual (`rivales_clasicos.fabricar`); XGBoost con los hiperparámetros del estudiante."""
    if modelo == 'xgboost':
        p = yaml.safe_load((rp.RAIZ / 'configs/dw_destilacion.yaml').read_text())['estudiante']['xgboost']
        xgb = make_xgb(seed=semilla, n_estimators=p['arboles'], max_depth=p['profundidad'], learning_rate=p['tasa_aprendizaje'])
        xgb.model.set_params(n_jobs=2)
        return xgb
    return fabricar(modelo, semilla, yaml.safe_load((rp.RAIZ / 'configs/rivales_3c.yaml').read_text()))


def probabilidades(modelo, x):
    """Probabilidades (n, 3) de las clases 1, 2, 3, en ese orden, de cualquiera de los cinco modelos."""
    if isinstance(modelo, torch.nn.Module):
        return predict_proba(modelo, x, device='cpu')
    p = getattr(modelo, 'model', modelo).predict_proba(x)  # EncodedXGB guarda el clasificador en .model
    salida = np.zeros((len(p), 3), dtype='float32')
    salida[:, np.asarray(getattr(modelo, 'classes_', CLASES)) - 1] = p
    return salida


def entrenar_modelos(nombre, semilla, modelos):
    """Entrena `modelos` con las mismas matrices de entrenamiento y validación, leídas una sola vez."""
    cfg = yaml.safe_load((rp.RAIZ / 'configs/dw_destilacion.yaml').read_text())['estudiante']
    x, y, muestreo = rp.datos_de_entrenamiento(nombre, semilla)
    xv, yv = rp.datos_de_validacion(nombre)
    n = rp.n_bandas_estandarizadas(nombre)
    estandarizador = Standardizer.fit(x[:, :n])
    x, xv = rp.estandarizar(estandarizador, x, n), rp.estandarizar(estandarizador, xv, n)
    entrenados = {}
    for modelo in modelos:
        inicio = time.perf_counter()
        if modelo == 'mlp':
            objeto, historia = entrenar(x, y, np.ones(len(y), dtype='float32'), xv, yv, cfg, semilla, 'ce')
        else:
            objeto, historia = construir(modelo, semilla).fit(x, y), {}
        entrenados[modelo] = (objeto, {'segundos_entrenamiento': time.perf_counter() - inicio, **historia})
    return entrenados, estandarizador, {'n_entrenamiento': int(len(y)), 'n_validacion': int(len(yv)), 'muestreo': muestreo}


def mascara_valida(nombre, isla, anio):
    """Píxeles de tierra con al menos una ventana de entrada válida en `anio`; se calcula una vez y se guarda."""
    ruta = CARPETA_VALIDEZ / f'validez_{nombre}_{isla}_{anio}.npz'
    if ruta.exists():
        with np.load(ruta) as archivo:
            return archivo['valida']
    ctx = rp.contexto_isla(isla)
    alto, ancho = ctx['forma']
    piezas = rp.piezas_de_ventanas(isla, anio, rp.ventanas_de_configuracion(nombre, anio))
    valida = np.zeros((alto, ancho), dtype=bool)
    with rasterio.open(rp.RAIZ / f'data/interim/dem30/{isla}_elevacion.tif') as elevacion, \
            rasterio.open(rp.RAIZ / f'data/interim/dem30/{isla}_pendiente.tif') as pendiente:
        for fila0 in range(0, alto, rp.ALTO_FRANJA):
            fila1 = min(alto, fila0 + rp.ALTO_FRANJA)
            relieve = rp.leer_relieve((elevacion, pendiente), fila0, fila1, ancho)
            for piezas_de_ventana in piezas.values():
                compuesto = rp.leer_filas(piezas_de_ventana, range(1, 8), fila0, fila1, ancho, np.int16, NODATA)
                valida[fila0:fila1] |= rp.entrada_valida(compuesto, relieve)
    valida &= ctx['tierra']
    CARPETA_VALIDEZ.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ruta, valida=valida)
    return valida


def comunes(isla, anio, configuraciones=COMPARADAS):
    return rp.pixeles_comunes([mascara_valida(nombre, isla, anio) for nombre in configuraciones])


def cargar_puntos(isla):
    base = rp.RAIZ / 'data/reference/validacion'
    return validar_etiquetas(pd.read_csv(base / f'tabla_maestra_{isla}.csv'), pd.read_csv(base / f'puntos_ciegos_{isla}_etiquetado.csv'))


def resumir_capa2(matrices, n_validos, n_referencia, remuestreos, semilla):
    resultado = {'n_validos': int(n_validos), 'n_referencia': int(n_referencia), 'cobertura': n_validos / n_referencia if n_referencia else None}
    if not matrices:
        return resultado
    por_bloque = np.array(list(matrices.values()))
    return {**rp.metricas_de_matriz(por_bloque.sum(axis=0)), **rp.intervalos_desde_matrices(por_bloque, remuestreos, semilla), **resultado}


def resumir_capa3(puntos, mapa, comunes_isla=None, replicas=1000, semilla=0):
    """Estimadores estratificados de los puntos ciegos con la clase anual del mapa; los puntos sin predicción se excluyen y se cuentan."""
    clase = mapa[puntos.fila.to_numpy(), puntos.columna.to_numpy()]
    usar = clase > 0
    if comunes_isla is not None:
        usar &= comunes_isla[puntos.fila.to_numpy(), puntos.columna.to_numpy()]
    sub = puntos[usar].assign(clase_modelo=clase[usar].astype(int))
    resultado = {'puntos_sin_prediccion': int(len(puntos) - len(sub))}
    por_estrato = sub[sub.clase_real.isin([1, 2, 3])].groupby('estrato').size().reindex(sorted(puntos.estrato.unique()), fill_value=0)
    if (por_estrato < 2).any():
        return {**resultado, 'omitido': 'puntos insuficientes por estrato'}
    estimado, remuestreado = estimar_srs(sub, 'clase_modelo'), bootstrap_estratificado(sub, 'clase_modelo', replicas, semilla)
    return {**resultado, 'metricas': {m: {'estimacion': estimado[m]['estimacion'], 'srs_95': estimado[m]['ic95'], 'bootstrap_95': remuestreado[m]}
                                      for m in METRICAS}}


def evaluar(nombre, isla, anio, predictores, comunes_isla=None, puntos=None, remuestreos=1000, semilla=0, replicas=1000, alineadas=False):
    """Un recorrido por franja para todos los `predictores = {clave: f(franja) -> (n, 3)}` (`franja['x']` sin estandarizar).

    Capa 1 por ventana; agregado anual (promedio de las probabilidades de las ventanas válidas; en `movil12` también la ventana de
    diciembre, que es la principal) y capa 2 frente al consenso; capa 3 con los puntos ciegos, que se predicen aunque caigan fuera
    del grupo, como en el anual. Todo sobre píxeles propios y, si se da `comunes_isla`, sobre los píxeles comunes.
    """
    inicio = time.perf_counter()
    grupo = rp.GRUPO_EVALUACION[isla]
    alto, ancho = rp.contexto_isla(isla)['forma']
    ventanas = rp.ventanas_de_configuracion(nombre, anio)
    extras = None
    if puntos is not None:
        extras = np.zeros((alto, ancho), dtype=bool)
        extras[puntos.fila.to_numpy(), puntos.columna.to_numpy()] = True
    with rasterio.open(rp.RAIZ / 'data/reference' / f'referencias_{isla}_30m.tif') as raster:
        referencia = raster.read(1)
    conjuntos = ('propios', 'comunes') if comunes_isla is not None else ('propios',)
    agregadores = ('promedio', 'diciembre') if nombre == 'movil12' else ('promedio',)
    cuentas1 = {(c, v): dict.fromkeys(('n_referencia', 'n_validos', 'n_sin_entrada', 'n_sin_voto'), 0) for c in conjuntos for v in ventanas}
    matrices1 = {(k, c, v): {} for k in predictores for c in conjuntos for v in ventanas}
    matrices2 = {(k, a, c): {} for k in predictores for a in agregadores for c in conjuntos}
    n_validos2 = dict.fromkeys(matrices2, 0)
    n_base, n_referencia2 = dict.fromkeys(conjuntos, 0), dict.fromkeys(conjuntos, 0)
    mapas = {(k, a): np.zeros((alto, ancho), dtype=np.uint8) for k in predictores for a in agregadores}
    for franja_de_filas in rp.franjas_de_ventanas(isla, anio, ventanas, grupo, extras, comunes_isla, alineadas):
        fila0, fila1, base_grupo, bloque = (franja_de_filas[c] for c in ('fila0', 'fila1', 'base_grupo', 'bloque'))
        suma = {k: np.zeros((fila1 - fila0, ancho, 3), dtype=np.float32) for k in predictores}
        diciembre = {k: np.zeros((fila1 - fila0, ancho, 3), dtype=np.float32) for k in predictores} if 'diciembre' in agregadores else {}
        cuenta = np.zeros((fila1 - fila0, ancho), dtype=np.int16)
        for orden, (ventana, franja) in enumerate(franja_de_filas['ventanas']):
            f, c = franja['fila'] - fila0, franja['columna']
            cuenta[f, c] += 1
            usar = {'propios': franja['en_grupo'] & franja['con_voto'], 'comunes': franja['en_grupo'] & franja['con_voto'] & franja['es_comun']}
            for conjunto in conjuntos:
                cuentas = franja if conjunto == 'propios' else franja['cuentas_comunes']
                for clave in ('n_referencia', 'n_sin_entrada', 'n_sin_voto'):
                    cuentas1[(conjunto, ventana)][clave] += cuentas[clave]
                cuentas1[(conjunto, ventana)]['n_validos'] += int(usar[conjunto].sum())
                if ventana == ventanas[0]:
                    n_base[conjunto] += cuentas['n_base']
            for clave, predecir in predictores.items():
                p = predecir(franja) if len(franja['x']) else np.zeros((0, 3), dtype=np.float32)
                suma[clave][f, c] += p
                if diciembre and ventana.fin == (anio, 12):
                    diciembre[clave][f, c] = p
                pred = p.argmax(axis=1) + 1
                for conjunto in conjuntos:
                    seleccion = usar[conjunto]
                    rp.acumular(matrices1[(clave, conjunto, ventana)], franja['bloque'][seleccion], franja['y'][seleccion], pred[seleccion])
        referencia_franja = referencia[fila0:fila1]
        con_referencia = base_grupo & np.isin(referencia_franja, CLASES)
        comun_franja = comunes_isla[fila0:fila1] if comunes_isla is not None else None
        for conjunto in conjuntos:
            n_referencia2[conjunto] += int((con_referencia & comun_franja).sum() if conjunto == 'comunes' else con_referencia.sum())
        for clave in predictores:
            clases = {'promedio': np.where(cuenta > 0, suma[clave].argmax(axis=-1) + 1, 0)}
            if diciembre:
                clases['diciembre'] = np.where(diciembre[clave].sum(axis=-1) > 0, diciembre[clave].argmax(axis=-1) + 1, 0)
            for agregador, clase in clases.items():
                mapas[(clave, agregador)][fila0:fila1] = clase
                for conjunto in conjuntos:
                    seleccion = con_referencia & (clase > 0) & (comun_franja if conjunto == 'comunes' else True)
                    rp.acumular(matrices2[(clave, agregador, conjunto)], bloque[seleccion], referencia_franja[seleccion], clase[seleccion])
                    n_validos2[(clave, agregador, conjunto)] += int(seleccion.sum())
    resultados = {}
    for clave in predictores:
        capa1 = {c: rp.resumir_capa1(nombre, isla, anio, grupo, ventanas, [(v, matrices1[(clave, c, v)], cuentas1[(c, v)]) for v in ventanas],
                                     n_base[c], remuestreos, semilla) for c in conjuntos}
        capa2 = {a: {c: resumir_capa2(matrices2[(clave, a, c)], n_validos2[(clave, a, c)], n_referencia2[c], remuestreos, semilla)
                     for c in conjuntos} for a in agregadores}
        resultados[clave] = {'capa1': capa1, 'capa2': capa2, 'agregador_principal': agregadores[-1]}
        if puntos is not None:
            resultados[clave]['capa3'] = {a: {c: resumir_capa3(puntos, mapas[(clave, a)], comunes_isla if c == 'comunes' else None, replicas, semilla)
                                              for c in conjuntos} for a in agregadores}
    return resultados, mapas, time.perf_counter() - inicio


def guardar_modelo(objeto, ruta):
    if isinstance(objeto, torch.nn.Module):
        torch.save(objeto.state_dict(), ruta.with_suffix('.pt'))
        return
    with ruta.with_suffix('.pkl').open('wb') as archivo:
        pickle.dump(objeto, archivo)


def ruta_resultado(modelo, nombre, semilla):
    return SALIDA / f'{modelo}_{nombre}_s{semilla}.json'


def correr(nombre, semillas, modelos=MODELOS_PIXEL):
    """Entrena los (modelo, semilla) pendientes de una configuración y los evalúa con un recorrido por isla."""
    pendientes = [(m, s) for s in semillas for m in modelos if not ruta_resultado(m, nombre, s).exists()]
    if not pendientes:
        return
    n = rp.n_bandas_estandarizadas(nombre)
    CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    predictores, entrenamiento = {}, {}
    for semilla in sorted({s for _, s in pendientes}):
        entrenados, estandarizador, informe = entrenar_modelos(nombre, semilla, [m for m, s in pendientes if s == semilla])
        estandarizador.to_json(CARPETA_MODELOS / f'{nombre}_s{semilla}_estandarizador.json')
        for modelo, (objeto, historia) in entrenados.items():
            guardar_modelo(objeto, CARPETA_MODELOS / f'{modelo}_{nombre}_s{semilla}')
            predictores[(modelo, semilla)] = lambda franja, o=objeto, e=estandarizador: probabilidades(o, rp.estandarizar(e, franja['x'], n))
            entrenamiento[(modelo, semilla)] = {**informe, **historia}
    evaluar_y_escribir(nombre, predictores, entrenamiento)


def evaluar_y_escribir(nombre, predictores, entrenamiento, alineadas=False):
    """Evalúa los predictores con un recorrido por isla y escribe un JSON por (modelo, semilla) y los mapas anuales."""
    cfg_ic = yaml.safe_load((rp.RAIZ / 'configs/stage1b.yaml').read_text())['evaluacion']['intervalos']
    replicas = yaml.safe_load((rp.RAIZ / 'configs/validacion_puntos.yaml').read_text())['bootstrap_replicas']
    por_isla = {}
    for isla in rp.GRUPO_EVALUACION:
        puntos = cargar_puntos(isla) if isla != 'san_cristobal' else None
        resultados, mapas, segundos = evaluar(nombre, isla, rp.ANIO_PRUEBA, predictores, comunes(isla, rp.ANIO_PRUEBA), puntos,
                                              cfg_ic['remuestreos'], cfg_ic['semilla'], replicas, alineadas)
        por_isla[isla] = (resultados, segundos)
        CARPETA_MAPAS.mkdir(parents=True, exist_ok=True)
        for (modelo, semilla), _ in predictores.items():
            np.savez_compressed(CARPETA_MAPAS / f'{modelo}_{nombre}_s{semilla}_{isla}.npz',
                                **{agregador: mapa for (clave, agregador), mapa in mapas.items() if clave == (modelo, semilla)})
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=rp.RAIZ, text=True).strip()
    SALIDA.mkdir(parents=True, exist_ok=True)
    for (modelo, semilla) in predictores:
        resultado = {'modelo': modelo, 'configuracion': nombre, 'semilla': semilla, 'commit': commit, 'entrenamiento': entrenamiento[(modelo, semilla)],
                     'segundos_evaluacion_por_isla': {isla: segundos for isla, (_, segundos) in por_isla.items()},
                     **{capa: {isla: resultados[(modelo, semilla)][capa] for isla, (resultados, _) in por_isla.items() if capa in resultados[(modelo, semilla)]}
                        for capa in ('capa1', 'capa2', 'capa3', 'agregador_principal')}}
        ruta_resultado(modelo, nombre, semilla).write_text(json.dumps(resultado, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else float(o)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='orden', required=True)
    c = sub.add_parser('correr')
    c.add_argument('--config', required=True, choices=CONFIGURACIONES_TEMPORALES)
    c.add_argument('--semillas', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    c.add_argument('--modelos', nargs='+', choices=MODELOS_PIXEL, default=list(MODELOS_PIXEL))
    args = parser.parse_args()
    correr(args.config, args.semillas, args.modelos)


if __name__ == '__main__':
    main()
