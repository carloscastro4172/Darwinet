"""Inventario documental y figuras de las precondiciones de la etapa 19B.1."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .dw_v4_figuras import COLORES, _guardar
from .ieee_plots import usar_estilo_ieee

RAIZ = Path(__file__).resolve().parents[2]
SALIDA = Path('results/metrics/v4_tamano')
PLAN = Path('docs/plans/76-etapa-19b1-filtro-vs-tamano-preregistro.md')
FIGURAS = ('v4t_disponibilidad', 'v4t_elegibilidad')


def inventariar_destinos(raiz=RAIZ):
    """Cruza evidencia publicada y nombres de archivos, sin abrir rásteres."""
    etapa = yaml.safe_load((raiz / 'configs/stage1b.yaml').read_text())
    cobertura_path = 'results/stage1b_mediciones/G10_cobertura_obs_feb_may.csv'
    dv2_path = 'results/stage1b_mediciones/G9_dynamic_world_cobertura_DV2_media_probabilidad.csv'
    calidad_path = 'results/metrics/dw_calidad.json'
    cobertura = pd.read_csv(raiz / cobertura_path)
    observados = cobertura.dropna(subset=['fraccion_con_min_obs'])
    cobertura_pares = set(zip(observados.isla, observados.anio))
    dv2 = pd.read_csv(raiz / dv2_path)
    dv2_pares = set(zip(dv2.isla, dv2.anio))
    calidad = json.loads((raiz / calidad_path).read_text())['years']
    embudo_path = 'results/metrics/auditoria_9c_embudo.csv'
    embudo = pd.read_csv(raiz / embudo_path)
    embudo_grupos = set(zip(embudo.isla, embudo.anio, embudo.grupo))
    filas = []
    for isla in etapa['dw_mensual']['islas']:
        grupo = 'prueba' if isla == etapa['islas']['calibracion'] else 'evaluacion'
        clave_bloques = 'sc' if grupo == 'prueba' else isla
        teselas = Counter(int(p.stem.removeprefix(f'dw_mensual_{isla}_').split('-')[0])
                          for p in (raiz / 'DARWINET_DATASET').glob(f'dw_mensual_{isla}_*.tif'))
        compuestos = raiz / 'data/interim/1b'
        anios = set(teselas) | {int(a) for a in calidad.get(isla, {})}
        anios.update(cobertura.loc[cobertura.isla.eq(isla), 'anio'])
        anios.update(int(p.stem.removeprefix(f'{isla}_').split('_')[0])
                     for p in compuestos.glob(f'{isla}_*_calida.tif'))
        for anio in sorted(anios):
            limpieza = f'results/metrics/dw_limpieza_{isla}_{anio}.json'
            evidencia = []
            if (isla, anio) in cobertura_pares:
                evidencia.append(cobertura_path)
            if str(anio) in calidad.get(isla, {}):
                evidencia.append(calidad_path)
            if (raiz / limpieza).is_file():
                evidencia.append(limpieza)
            if (isla, anio) in dv2_pares:
                evidencia.append(dv2_path)
            if (isla, anio, grupo) in embudo_grupos:
                evidencia.append(embudo_path)
            insumos = {
                'landsat_calida': f'data/interim/1b/{isla}_{anio}_calida.tif',
                'landsat_garua': f'data/interim/1b/{isla}_{anio}_garua.tif',
                'dem': f'data/interim/dem30/{isla}_elevacion.tif',
                'pendiente': f'data/interim/dem30/{isla}_pendiente.tif',
                'dw_cubo': f'data/processed/dw_cubo/{isla}_{anio}.npz',
                'dw_limpio': f'data/processed/dw_limpio/{isla}_{anio}.npz',
                'referencia_3c': f'data/reference/referencias_{isla}_30m.tif',
                'aoi': etapa['islas']['aoi'][isla],
                'particion': f'results/stage1b_registro/particiones_{clave_bloques}.csv',
            }
            faltantes = [nombre for nombre, ruta in insumos.items() if not (raiz / ruta).is_file()]
            filas.append({
                'isla': isla, 'grupo': grupo, 'anio': anio,
                'clasificacion': 'visto',
                'tipo_acceso': 'analisis_previo' if evidencia else 'sin_certificacion_de_independencia',
                'evidencia': ' | '.join(evidencia),
                'teselas_dw_mensual_locales': teselas[anio],
                'insumos_listos': not faltantes,
                'insumos_faltantes': ' | '.join(faltantes),
            })
    return pd.DataFrame(filas)


def resumir_precondiciones(libro, viabilidad, destinos_minimos):
    elegibles = libro[libro.clasificacion.eq('no_visto') & libro.insumos_listos]
    islas = sorted(elegibles.isla.unique())
    hay_destinos = len(islas) >= destinos_minimos
    hay_rango = viabilidad['rango_comun_viable']
    motivos = []
    if not hay_destinos:
        motivos.append('destinos_confirmatorios_insuficientes')
    if not hay_rango:
        motivos.append('rango_comun_insuficiente')
    return {
        'estado': 'inconclusa_no_evaluable' if motivos else 'precondiciones_cumplidas',
        'destinos_confirmatorios_minimos': destinos_minimos,
        'islas_confirmatorias': islas,
        'isla_anios_inventariados': len(libro),
        'isla_anios_con_insumos_listos': int(libro.insumos_listos.sum()),
        'isla_anios_confirmatorios': len(elegibles),
        'rango_comun_viable': hay_rango,
        'motivos': motivos,
    }


def _figura_disponibilidad(libro):
    fig, ax = plt.subplots(figsize=(7.16, 2.6), layout='constrained')
    islas = list(libro.isla.unique())
    fila = libro.isla.map({isla: i for i, isla in enumerate(islas)})
    analizado = libro.tipo_acceso.eq('analisis_previo')
    estados = (
        (analizado & libro.insumos_listos, '#0072B2', 'Previously analyzed, inputs present'),
        (analizado & ~libro.insumos_listos, '#D55E00', 'Previously analyzed, inputs incomplete'),
        (~analizado, '#777777', 'Prior access unverified'),
    )
    for mascara, color, etiqueta in estados:
        ax.scatter(libro.anio[mascara], fila[mascara], marker='s', color=color, label=etiqueta, s=55)
    anios = sorted(libro.anio.unique())
    ax.set_xticks(anios, labels=anios, rotation=45)
    ax.set_yticks(range(len(islas)), [isla.replace('_', ' ').title() for isla in islas])
    ax.invert_yaxis()
    ax.set_xlabel('Calendar year')
    ax.set_title(f'Local inventory of evaluation inputs ({len(libro)} island-years)')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.33), ncols=2, frameon=False)
    _guardar(fig, FIGURAS[0])


def _figura_elegibilidad(v, soporte):
    fig, (ax_total, ax_clase) = plt.subplots(1, 2, figsize=(7.16, 3.1), layout='constrained')
    filtros = ['v3', 'alt']
    ax_total.barh(filtros, [v['n_elegibles'][filtro] for filtro in filtros], color='#0072B2', alpha=0.75)
    ax_total.axvline(v['n0'], color='black', linestyle=':', label='Baseline training size')
    if v['rango_comun_viable']:
        ax_total.axvspan(v['n0'], v['n_comun'], color='#E69F00', alpha=0.22, label='Common size range')
    ax_total.set_xlabel('Eligible training pixels')
    ax_total.ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
    ax_total.legend(frameon=False)
    filas = np.arange(len(soporte))
    for filtro, marcador, variacion in [('v3', 'o', -0.13), ('alt', 's', 0.13)]:
        ax_clase.scatter(soporte[filtro], filas + variacion, c=COLORES, marker=marcador,
                         edgecolors='#333333', linewidths=0.4, label=filtro)
    ax_clase.set_xscale('symlog', linthresh=1)
    ax_clase.set_yticks(filas, soporte.clase.str.replace('_', ' '))
    ax_clase.invert_yaxis()
    ax_clase.set_xlabel('Eligible training pixels by clean class')
    ax_clase.legend(frameon=False)
    fig.suptitle(f"Training eligibility, before sampling ({v['n_pool_entradas_validas']:,} valid pixels)")
    _guardar(fig, FIGURAS[1])


def guardar_entrega():
    """Publica el inventario y las figuras de precondiciones una sola vez."""
    carpeta = RAIZ / SALIDA
    rutas = [carpeta / nombre for nombre in (
        'ledger_acceso.csv', 'soporte_elegible.csv', 'pool_por_anio.csv', 'decision_precondiciones.json',
    )]
    figuras = [RAIZ / f'results/figures/{nombre}.{ext}' for nombre in FIGURAS for ext in ('pdf', 'png')]
    existente = next((ruta for ruta in [rutas[3], *figuras] if ruta.exists()), None)
    if existente is not None:
        raise FileExistsError(existente)
    cfg = yaml.safe_load((RAIZ / 'configs/dw_v4_tamano.yaml').read_text())
    v = json.loads((carpeta / 'viabilidad.json').read_text())
    libro = inventariar_destinos()
    decision = resumir_precondiciones(libro, v, cfg['destinos_confirmatorios_minimos'])
    decision['plan'] = str(PLAN)
    decision['sha256_plan'] = sha256((RAIZ / PLAN).read_bytes()).hexdigest()
    soporte = (pd.DataFrame(v['elegibles_por_clase_limpia']).reindex(v['clases'])
               .rename_axis('clase').reset_index())
    tablas = (libro, soporte, pd.DataFrame(v['por_anio']))
    for ruta, tabla in zip(rutas[:3], tablas, strict=True):
        csv = tabla.to_csv(index=False)
        if ruta.exists():
            if ruta.read_text(encoding='utf-8') != csv:
                raise FileExistsError(ruta)
        else:
            with ruta.open('x', encoding='utf-8') as archivo:
                archivo.write(csv)
    usar_estilo_ieee()
    _figura_disponibilidad(libro)
    _figura_elegibilidad(v, soporte)
    with rutas[3].open('x', encoding='utf-8') as archivo:
        json.dump(decision, archivo, ensure_ascii=False, indent=2)
        archivo.write('\n')


if __name__ == '__main__':
    guardar_entrega()
