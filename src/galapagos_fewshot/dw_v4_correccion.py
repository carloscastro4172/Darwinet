"""Presentación y análisis descriptivo de resultados v4 ya existentes."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dw_v4_evaluacion import RAIZ, _f1_matrices, _indices_remuestreo, _parametros_plan, veredicto, verificar_congelado
from .dw_v4 import _config, _etapa
from .dw_mensual import _clases

METRICAS = RAIZ / 'results/metrics/v4'
EXPS = ('E0', 'E1', 'E2', 'E2b', 'E3')


def superficies_fernandina(control):
    """Convierte conteos de la misma rejilla a km² sin cambiar la población."""
    km2_por_pixel = control.km2_denominador / control.n_tierra
    return control.assign(
        km2_crops=control.n_crops * km2_por_pixel,
        km2_built=control.n_built * km2_por_pixel,
        km2_predichos=control.n_predichos * km2_por_pixel,
    )


def guardar_superficies_fernandina():
    control = pd.read_csv(METRICAS / 'control_fernandina.csv')
    superficies_fernandina(control).to_csv(
        METRICAS / 'control_fernandina_superficies.csv', index=False, mode='x',
    )


def control_fernandina_semillas(control):
    filas = []
    for territorio, datos in control.groupby('territorio', sort=True):
        for exp in EXPS:
            parte = datos[(datos.experimento == exp) & (datos.fuente == exp)].sort_values('semilla')
            if len(parte) != len(_config()['semillas_modelo']):
                raise ValueError(f'Semillas incompletas: {territorio}, {exp}')
            for clase in ('crops', 'built'):
                valores = parte['n_' + clase].to_numpy()
                fila = {'territorio': territorio, 'experimento': exp, 'clase': clase,
                        'media': float(valores.mean()), 'min': int(valores.min()), 'max': int(valores.max()),
                        'desviacion': float(valores.std(ddof=1)), 'n_tierra': int(parte.n_tierra.iloc[0]),
                        'n_predichos': int(parte.n_predichos.iloc[0]),
                        'n_sin_prediccion': int(parte.n_sin_prediccion.iloc[0]),
                        'km2_denominador': float(parte.km2_denominador.iloc[0])}
                for semilla, valor in zip(parte.semilla, valores):
                    fila[f'semilla_{semilla}'] = int(valor)
                for fuente, columna in (('DW raw', 'dw_crudo'), ('DW clean', 'dw_limpio')):
                    ref = datos[(datos.experimento == exp) & (datos.fuente == fuente)]['n_' + clase]
                    if ref.nunique() != 1:
                        raise ValueError('Los denominadores de referencia no son comunes')
                    fila[columna] = int(ref.iloc[0])
                filas.append(fila)
    return pd.DataFrame(filas)


def actualizar_d5(control, decision):
    resultado = copy.deepcopy(decision)
    for base, criterios in resultado['bases'].items():
        datos = control[control.territorio == 'evaluation blocks']
        rangos = {}
        for exp in (base, 'E3'):
            parte = datos[(datos.experimento == exp) & (datos.fuente == exp)].sort_values('semilla')
            valores = parte.n_crops + parte.n_built
            if len(valores) != len(_config()['semillas_modelo']):
                raise ValueError('Faltan semillas para D5')
            rangos[exp] = {'min': int(valores.min()), 'max': int(valores.max()),
                           'por_semilla': {str(s): int(v) for s, v in zip(parte.semilla, valores)}}
        a, b = rangos[base], rangos['E3']
        criterios['D5']['rangos_por_semilla'] = rangos
        criterios['D5']['rangos_solapados'] = max(a['min'], b['min']) <= min(a['max'], b['max'])
    return resultado


def guardar_control_y_d5():
    verificar_congelado()
    ruta = METRICAS / 'control_fernandina_semillas.csv'
    if ruta.exists():
        raise FileExistsError(ruta)
    control = pd.read_csv(METRICAS / 'control_fernandina.csv')
    tabla = control_fernandina_semillas(control)
    decision_path = METRICAS / 'decision.json'
    anterior = json.loads(decision_path.read_text())
    nueva = actualizar_d5(control, anterior)
    tabla.to_csv(ruta, index=False)
    decision_path.write_text(json.dumps(nueva, ensure_ascii=False, indent=2) + '\n')
    return tabla, anterior, nueva


def intervalos_e2b(destino):
    """Calcula solo los IC nuevos E2b−E0, usando predicciones ya guardadas."""
    carpeta = RAIZ / 'results/models/v4'
    semillas = _config()['semillas_modelo']
    with np.load(carpeta / f'datos_{destino}.npz') as datos, np.load(carpeta / f'pred_{destino}_E0_0.npz') as p0:
        mask = datos['grupo_mask'] & (datos['y'] < 9) & (p0['pred'] < 9)
        y, bloque = datos['y'][mask], datos['bloques'][mask]
    unicos, inverso = np.unique(bloque, return_inverse=True)
    matrices = np.zeros((len(unicos), 2, len(semillas), 9, 9), dtype=np.int64)
    for i, exp in enumerate(('E0', 'E2b')):
        for j, semilla in enumerate(semillas):
            with np.load(carpeta / f'pred_{destino}_{exp}_{semilla}.npz') as archivo:
                pred = archivo['pred'][mask]
            if (pred >= 9).any():
                raise ValueError('Las poblaciones no son idénticas')
            codigo = inverso * 81 + y.astype(int) * 9 + pred.astype(int)
            matrices[:, i, j] = np.bincount(codigo, minlength=len(unicos)*81).reshape(-1, 9, 9)
    parametros = _etapa()['evaluacion']['intervalos']
    remuestras = _indices_remuestreo(len(unicos), parametros['remuestreos'], parametros['semilla'])
    pesos = np.stack([np.bincount(r, minlength=len(unicos)) for r in remuestras]).astype(float)
    replica = (pesos @ matrices.reshape(len(unicos), -1)).reshape((len(remuestras), 2, len(semillas), 9, 9))
    f1 = _f1_matrices(replica)
    # No se recalculan estimaciones puntuales publicadas: solo intervalos nuevos.
    with np.errstate(invalid='ignore'):
        total = np.nansum(f1, axis=2)
        n = np.isfinite(f1).sum(axis=2)
        medias = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
    diferencia = medias[:, 1] - medias[:, 0]
    salida = {}
    for clase in range(10):
        v = diferencia[:, clase]
        v = v[np.isfinite(v)]
        salida['macro' if clase == 9 else str(clase)] = np.quantile(v, [.025, .975]).tolist() if len(v) else [None, None]
    return salida


def decision_exploratoria(exp):
    if exp not in ('E2', 'E2b'):
        raise ValueError('Candidato no autorizado')
    decision = json.loads((METRICAS / 'decision.json').read_text())
    cfg, reglas = _config(), _parametros_plan()
    base = decision['bases']['E0']
    d1, d2, d3 = [], [], []
    for destino in ('sc_prueba', 'isabela', 'fernandina'):
        contrastes = pd.read_csv(METRICAS / f'contrastes_{destino}.csv', dtype={'clase': str})
        e2 = contrastes[contrastes.contraste == 'E2-E0'].set_index('clase')
        if exp == 'E2b':
            adicional = contrastes[contrastes.contraste == 'E2b-E2'].set_index('clase')
            intervalos = intervalos_e2b(destino)
        def obtener(clase):
            fila = e2.loc[clase]
            valor = float(fila.delta)
            if exp == 'E2b':
                valor += float(adicional.loc[clase].delta)
                lo, hi = intervalos[clase]
            else:
                lo, hi = float(fila.ic95_inferior), float(fila.ic95_superior)
            return valor, lo, hi
        valor, lo, hi = obtener('macro')
        desv = next(x['desv_base'] for x in base['D1']['destinos'] if x['destino'] == destino)
        d1.append({'destino': destino, 'delta': valor, 'ic95_inferior': lo, 'ic95_superior': hi,
                   'desv_base': desv, 'cumple': bool(lo is not None and valor >= cfg['delta'] and lo > 0 and lo > desv)})
        for item in (x for x in base['D2']['clases'] if x['destino'] == destino):
            valor, lo, hi = obtener(str(item['clase']))
            valido = np.isfinite(valor) and lo is not None and np.isfinite(lo)
            d2.append({'destino': destino, 'clase': item['clase'], 'proporcion': item['proporcion'],
                       'delta': valor if np.isfinite(valor) else None, 'ic95_inferior': lo if valido else None,
                       'ic95_superior': hi if valido else None,
                       'cumple': bool(valido and valor >= -cfg['delta'] and lo >= reglas['ic_d2_min'])})
        independiente = pd.read_csv(METRICAS / f'resumen_independiente_{destino}.csv')
        fuentes = ['WorldCover intersection Esri'] + (['manual photointerpretation'] if destino != 'sc_prueba' else [])
        for fuente in fuentes:
            filas = independiente[(independiente.fuente == fuente) & (independiente.clase == 'macro_con_soporte')].set_index('experimento')
            f0, candidato = float(filas.loc['E0', 'f1_mean']), float(filas.loc[exp, 'f1_mean'])
            delta = candidato - f0
            d3.append({'destino': destino, 'fuente': fuente, 'f1_base': f0, 'f1_candidato': candidato,
                       'delta': delta, 'cumple': bool(np.isfinite(delta) and delta >= -cfg['delta'])})
    entrenamiento = json.loads((METRICAS / f'entrenamiento_{exp}_{cfg["semilla_muestra"]}.json').read_text())
    clases = []
    for item in base['D4']['clases']:
        c, n = item['clase'], item['base']
        nuevo, disponible = entrenamiento['conteos_clase'][c], entrenamiento['retenidos_clase'][c]
        clases.append({'clase': c, 'base': n, 'candidato': nuevo, 'disponible': disponible,
                       'cumple': bool(nuevo >= reglas['factor_raro']*n or nuevo == disponible)})
    d4 = all(x['cumple'] for x in clases) and len(entrenamiento['anios_built']) >= reglas['anios_built']
    control = pd.read_csv(METRICAS / 'control_fernandina_semillas.csv')
    area = lambda e: float(control[(control.territorio == 'evaluation blocks') & (control.experimento == e)].media.sum())
    n0, nc = area('E0'), area(exp)
    checks = {'D1': sum(x['cumple'] for x in d1) >= reglas['destinos_minimos'],
              'D2': all(x['cumple'] for x in d2), 'D3': all(x['cumple'] for x in d3),
              'D4': bool(d4), 'D5': bool(nc <= n0)}
    return {'candidato': exp, 'post_hoc': True, 'no_confirmatorio': True,
            'advertencia': 'selected on the same targets after seeing them; hypothesis only',
            'D1': {'cumple': checks['D1'], 'destinos': d1}, 'D2': {'cumple': checks['D2'], 'clases': d2},
            'D3': {'cumple': checks['D3'], 'fuentes': d3}, 'D4': {'cumple': checks['D4'], 'clases': clases,
            'anios_built': entrenamiento['anios_built']}, 'D5': {'cumple': checks['D5'], 'e0_pixeles': n0,
            'candidato_pixeles': nc}, 'resultado_hipotetico': veredicto(checks)}


def guardar_decisiones_exploratorias():
    verificar_congelado()
    rutas = [METRICAS / f'decision_exploratoria_{e}.json' for e in ('E2', 'E2b')]
    if any(p.exists() for p in rutas):
        raise FileExistsError(next(p for p in rutas if p.exists()))
    for exp, ruta in zip(('E2', 'E2b'), rutas):
        resultado = decision_exploratoria(exp)
        with ruta.open('x') as f:
            json.dump(resultado, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write('\n')
        print(exp, resultado['resultado_hipotetico'], flush=True)


def _markdown(tabla):
    def formatear(valor):
        if isinstance(valor, (float, np.floating)):
            return f'{valor:.3f}' if np.isfinite(valor) else 'not available'
        return str(valor).replace('|', '\\|')
    cabecera = '| ' + ' | '.join(map(str, tabla.columns)) + ' |'
    separador = '| ' + ' | '.join(['---'] * len(tabla.columns)) + ' |'
    filas = ['| ' + ' | '.join(formatear(v) for v in fila) + ' |' for fila in tabla.itertuples(index=False, name=None)]
    return '\n'.join([cabecera, separador, *filas])


def generar_informe_corregido():
    """Genera únicamente texto y tablas a partir de métricas existentes."""
    decision = json.loads((METRICAS / 'decision.json').read_text())
    seleccion = json.loads((METRICAS / 'seleccion.json').read_text())
    nombres = _clases()
    datos = {'E0': json.loads((RAIZ / _config()['presupuesto_fuente']).read_text())}
    for exp in ('E1', 'E2', 'E2b', 'E3', 'E3_seedmuestra'):
        datos[exp] = json.loads((METRICAS / f'entrenamiento_{exp}_{_config()["semilla_muestra"]}.json').read_text())
    soporte = pd.DataFrame({'class': nombres, **{exp: v['conteos_clase'] for exp, v in datos.items()}})
    texto = ['# Stage 19B: preregistered v4 evaluation',
             f"Selection: Q* = {seleccion['Q*']}; q* = {seleccion['q*']}.",
             '**E2, E2b and E3_seedmuestra: control / exploratory (post hoc; not a preregistered decision candidate).**',
             '## Training support by class (sample seed from the frozen configuration)', _markdown(soporte),
             '## Ablation and interaction: P_todos agreement with Dynamic World']
    etiquetas = {'sc_prueba': 'San Cristóbal test 2024', 'isabela': 'Isabela evaluation 2024', 'fernandina': 'Fernandina evaluation 2024'}
    for destino in etiquetas:
        d = pd.read_csv(METRICAS / f'contrastes_{destino}.csv', dtype={'clase':str})
        d = d[(d.clase == 'macro') & d.contraste.isin(['E1-E0', 'E2-E0', 'E3-E0', 'E2b-E2', 'interaccion_E0'])].copy()
        d['contraste'] = d.contraste.replace({'interaccion_E0': 'interaction (E3−E2)−(E1−E0)'})
        texto += [f'### {etiquetas[destino]}', _markdown(d[['contraste','delta','ic95_inferior','ic95_superior']])]
    texto += ['## Independent and semi-independent references']
    for destino in etiquetas:
        d = pd.read_csv(METRICAS / f'resumen_independiente_{destino}.csv')
        d = d[(d.clase == 'macro_con_soporte') & d.experimento.isin(['E0','E2','E2b','E3'])]
        texto += [f'### {etiquetas[destino]}', _markdown(d[['fuente','experimento','f1_mean','f1_std']])]
    texto += ['Manual estimates use stratified weights; Wilson intervals are descriptive because points have a minimum spatial separation.',
              'The previous Isabela audit uses P_ret_v3; P_todos uses all valid pixels with clean Dynamic World labels.',
              '## Preregistered decision: values and intervals']
    for base, detalles in decision['bases'].items():
        filas = []
        for d in detalles['D1']['destinos']:
            filas.append({'criterion':'D1', 'destination':etiquetas[d['destino']], 'class/source':'macro', 'value':d['delta'],
                          'CI lower':d['ic95_inferior'], 'CI upper':d['ic95_superior'], 'passes':d['cumple']})
        for d in detalles['D2']['clases']:
            c = pd.read_csv(METRICAS / f'contrastes_{d["destino"]}.csv', dtype={'clase':str})
            f = c[(c.contraste == f'E3-{base}') & (c.clase == str(d['clase']))].iloc[0]
            filas.append({'criterion':'D2', 'destination':etiquetas[d['destino']], 'class/source':nombres[d['clase']], 'value':d['delta'],
                          'CI lower':d['ic95_inferior'], 'CI upper':f.ic95_superior, 'passes':d['cumple']})
        for d in detalles['D3']['fuentes']:
            filas.append({'criterion':'D3', 'destination':etiquetas[d['destino']], 'class/source':d['fuente'], 'value':d['delta'],
                          'CI lower':None, 'CI upper':None, 'passes':d['cumple']})
        for d in detalles['D4']['clases']:
            filas.append({'criterion':'D4', 'destination':'training', 'class/source':nombres[d['clase']],
                          'value':f"{d['base']} → {d['e3']} (available {d['disponible']})", 'CI lower':None, 'CI upper':None, 'passes':d['cumple']})
        filas.append({'criterion':'D4', 'destination':'training', 'class/source':'built years',
                      'value': ', '.join(map(str, detalles['D4']['anios_built'])), 'CI lower':None, 'CI upper':None,
                      'passes':len(detalles['D4']['anios_built']) >= _parametros_plan()['anios_built']})
        d5 = detalles['D5']
        filas.append({'criterion':'D5', 'destination':etiquetas['fernandina'], 'class/source':'crops + built',
                      'value':f"{d5['e0_pixeles']:.3f} → {d5['e3_pixeles']:.3f}", 'CI lower':None, 'CI upper':None, 'passes':d5['cumple']})
        texto += [f'### Compared with {base}', _markdown(pd.DataFrame(filas)),
                  'D5 seed ranges refer to crops + built counts on the same predicted pixels.',
                  _markdown(pd.DataFrame([{'experiment':exp, 'min':v['min'], 'max':v['max']} for exp,v in d5['rangos_por_semilla'].items()])),
                  f"Seed ranges overlap: {d5['rangos_solapados']}.",
                  _markdown(pd.DataFrame([{'criterion':k, 'passes':detalles[k]['cumple']} for k in ('D1','D2','D3','D4','D5')]))]
    texto.append(f"Verdict: **{decision['veredicto']}**.")
    (RAIZ / 'results/v4_informe.md').write_text('\n\n'.join(texto) + '\n')
