"""Piloto de resolución temporal: ventanas, etiquetas, entrenamiento y concordancia con Dynamic World."""
import argparse
import csv
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml
from affine import Affine
from rasterio.windows import Window

from . import NODATA
from . import dw_descarga_local as dw
from . import resolucion_compuestos as rc
from .dw_cubo import RAIZ, a_tres_clases
from .dw_datos import cargar_isla
from .dw_estudiante import entrenar
from .dw_evaluacion import intervalos_desde_matrices
from .mlp import Standardizer, predict_proba
from .split import block_indices

CONFIGURACIONES = {'anual14': 'anio', 'anual8': 'anio', 'mensual8': 'mes', 'trimestral8': 'trimestre', 'movil12': 'movil12'}
ANIOS_ENTRENAMIENTO = (2018, 2019, 2020, 2022)
ANIO_VALIDACION = 2023
ANIO_PRUEBA = 2024
PRESUPUESTO = 30000
ALTO_FRANJA = 128
CARPETA_VENTANAS = RAIZ / 'DARWINET_DATASET/landsat_ventanas'
CARPETA_VOTOS = RAIZ / 'DARWINET_DATASET'
SALIDA = RAIZ / 'results/metrics/resolucion_temporal'
MODELOS = RAIZ / 'results/models/resolucion_temporal'
CLASES = (1, 2, 3)
CAMPOS_MUESTRA = ('x', 'y', 'bloque', 'fila', 'columna')
GRUPO_EVALUACION = {'san_cristobal': 'prueba', 'isabela': 'evaluacion', 'fernandina': 'evaluacion'}


def ventanas_de_configuracion(nombre, anio):
    """Ventanas de salida de una configuración en un año (las móviles que cruzan años fuera del piloto no entran)."""
    return [v for v in rc.ventanas_admitidas(anio) if v.tipo == CONFIGURACIONES[nombre]]


def meses_de(ventana):
    (anio_i, mes_i), (anio_f, mes_f) = ventana.inicio, ventana.fin
    return [(n // 12, n % 12 + 1) for n in range(anio_i * 12 + mes_i - 1, anio_f * 12 + mes_f)]


def etiqueta_de_ventana(votos_por_mes, ventana):
    """Clase de 3 niveles con más votos de Dynamic World en los meses de la ventana; 255 si ninguno votó."""
    suma = sum(votos_por_mes[par].astype(np.int32) for par in meses_de(ventana))
    con_voto = suma.sum(axis=0) > 0
    etiqueta = a_tres_clases(np.where(con_voto, suma.argmax(axis=0), 255))
    etiqueta[~con_voto] = 255
    return etiqueta, con_voto


def cuotas_por_ventana(ventanas, disponibles, presupuesto=PRESUPUESTO):
    """Reparte el presupuesto por igual y redistribuye el sobrante de las ventanas con menos píxeles que su cuota."""
    disponibles = np.asarray(disponibles, dtype=int)
    if len(ventanas) != len(disponibles):
        raise ValueError('Debe indicarse disponibilidad para cada ventana')
    cuotas = np.zeros(len(ventanas), dtype=int)
    activos = set(range(len(ventanas)))
    restante = presupuesto
    while activos and restante:
        base, extra = divmod(restante, len(activos))
        reparto = {i: base + (orden < extra) for orden, i in enumerate(sorted(activos))}
        saturados = [i for i in activos if disponibles[i] - cuotas[i] <= reparto[i]]
        if not saturados:
            for i, cuota in reparto.items():
                cuotas[i] += cuota
            restante = 0
            break
        for i in saturados:
            asignado = max(0, disponibles[i] - cuotas[i])
            cuotas[i] += asignado
            restante -= asignado
            activos.remove(i)
    return cuotas.tolist(), restante


def pixeles_comunes(validez_por_configuracion):
    mascaras = [np.asarray(validez, dtype=bool) for validez in validez_por_configuracion]
    if not mascaras:
        raise ValueError('Se requiere al menos una configuración')
    return np.logical_and.reduce(mascaras)


@lru_cache(maxsize=None)
def contexto_isla(isla):
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    rejilla = rc.rejilla_30m(isla)
    return {'forma': (int(rejilla.ventana.height), int(rejilla.ventana.width)), 'transformada': rejilla.transformada,
            'tierra': rc.tierra_de_isla(isla), 'bloque_m': cfg['particiones']['bloque_m'],
            'particion': RAIZ / 'results/stage1b_registro' / ('particiones_sc.csv' if isla == 'san_cristobal' else f'particiones_{isla}.csv')}


@lru_cache(maxsize=None)
def claves_de_bloques(isla, grupo):
    with open(contexto_isla(isla)['particion'], encoding='utf-8', newline='') as archivo:
        return np.array(sorted(int(f['bloque_x']) * 1000003 + int(f['bloque_y'])
                               for f in csv.DictReader(archivo) if f['grupo'] == grupo), dtype=np.int64)


def leer_filas(piezas, bandas, fila0, fila1, ancho, dtype, relleno):
    """Lee las filas [fila0, fila1) de una rejilla repartida en teselas; `bandas` empieza en 1."""
    salida = np.full((len(bandas), fila1 - fila0, ancho), relleno, dtype=dtype)
    for ruta, ventana in piezas:
        desde, hasta = max(fila0, int(ventana.row_off)), min(fila1, int(ventana.row_off + ventana.height))
        if desde >= hasta:
            continue
        with rasterio.open(ruta) as raster:
            leida = raster.read(indexes=list(bandas), window=Window(0, desde - ventana.row_off, ventana.width, hasta - desde))
        salida[:, desde - fila0:hasta - fila0, int(ventana.col_off):int(ventana.col_off + ventana.width)] = leida
    return salida


def votos_de_meses(isla, anio, meses, fila0, fila1, ancho):
    """Votos de DW de cada mes de `meses` agregados de 10 m a la rejilla de 30 m (suma de los 3×3 píxeles de cada celda).

    La rejilla de 10 m de cada isla está desplazada respecto a la de 30 m (10 m en Fernandina, 20 m en San Cristóbal).
    Los meses se leen de una vez: el GeoTIFF está intercalado por píxel, así que cada lectura descomprime los 12 meses.
    """
    ancho10, alto10, x10, y10 = dw.REJILLAS[isla]
    t30 = contexto_isla(isla)['transformada']
    desfase_col, desfase_fila = round((x10 - t30.c) / 10), round((t30.f - y10) / 10)
    desde, hasta = 3 * fila0 - desfase_fila, 3 * fila1 - desfase_fila
    piezas = [(CARPETA_VOTOS / t.nombre, t.ventana) for t in dw.plan_teselas(isla, anio)]
    primero, ultimo = min(meses), max(meses)
    leido = leer_filas(piezas, range((primero - 1) * 9 + 1, ultimo * 9 + 1), max(desde, 0), min(hasta, alto10), ancho10, np.uint8, 0)
    utiles = min(ancho10, 3 * ancho - desfase_col)
    primera = max(desde, 0) - desde
    votos = {}
    for mes in meses:
        rejilla = np.zeros((9, hasta - desde, 3 * ancho), dtype=np.uint16)
        del_mes = leido[(mes - primero) * 9:(mes - primero + 1) * 9]
        rejilla[:, primera:primera + leido.shape[1], desfase_col:desfase_col + utiles] = del_mes[:, :, :utiles]
        votos[mes] = rejilla.reshape(9, fila1 - fila0, 3, ancho, 3).sum(axis=(2, 4), dtype=np.uint32)
    return votos


def leer_relieve(rasters, fila0, fila1, ancho):
    return [r.read(1, window=Window(0, fila0, ancho, fila1 - fila0), masked=True).astype('float32').filled(np.nan) for r in rasters]


def entrada_valida(compuesto, relieve):
    """Seis bandas con dato, al menos una observación y relieve: la validez de entrada de una ventana."""
    return (compuesto[:6] != NODATA).all(axis=0) & (compuesto[6] >= 1) & np.isfinite(relieve[0]) & np.isfinite(relieve[1])


def piezas_de_ventanas(isla, anio, ventanas):
    """Teselas de compuesto de cada ventana: `{ventana: [(ruta, ventana_de_la_tesela), ...]}`."""
    teselas = rc.plan_teselas(isla, anio)
    return {v: [(CARPETA_VENTANAS / t.tesela.nombre, t.tesela.ventana) for t in teselas if t.ventana == v] for v in ventanas}


def cuentas_de_franja(base, con_voto, con_entrada):
    return {'n_referencia': int((base & con_voto).sum()), 'n_sin_entrada': int((base & con_voto & ~con_entrada).sum()),
            'n_sin_voto': int((base & ~con_voto).sum()), 'n_base': int(base.sum())}


def limites_de_franjas(ctx, alineadas):
    """Pares (fila0, fila1) de las franjas; alineadas: cada franja abarca dos filas de bloques completas (la primera puede ser parcial)."""
    alto = ctx['forma'][0]
    if not alineadas:
        return [(fila0, min(alto, fila0 + ALTO_FRANJA)) for fila0 in range(0, alto, ALTO_FRANJA)]
    _, by = block_indices((alto, 1), ctx['transformada'], ctx['bloque_m'])
    bordes = [0, *(np.flatnonzero(np.diff(by[:, 0])) + 1).tolist()][::2] + [alto]
    return list(zip(bordes[:-1], bordes[1:]))


def franjas_de_ventanas(isla, anio, ventanas, grupo, extras=None, comunes=None, alineadas=False):
    """Por franja de filas rinde `{'fila0', 'fila1', 'base_grupo', 'bloque', 'ventanas': [(ventana, franja), ...]}`.

    La franja de cada ventana trae todos los píxeles con entrada válida (sin imputar), con `en_grupo`, `con_voto` y `es_comun` por píxel;
    `y` vale 255 donde Dynamic World no votó. Los compuestos y los votos de cada franja se leen una vez para todas las ventanas.
    `extras` (booleano de la rejilla) añade píxeles fuera del grupo; `comunes`, si se da, suma las cuentas restringidas a esos píxeles.
    Con `alineadas`, ningún bloque de 1920 m queda partido entre dos franjas (las U-Net necesitan el bloque entero).
    """
    ctx = contexto_isla(isla)
    alto, ancho = ctx['forma']
    piezas = piezas_de_ventanas(isla, anio, ventanas)
    claves = claves_de_bloques(isla, grupo)
    with rasterio.open(RAIZ / f'data/interim/dem30/{isla}_elevacion.tif') as elevacion, \
            rasterio.open(RAIZ / f'data/interim/dem30/{isla}_pendiente.tif') as pendiente:
        for fila0, fila1 in limites_de_franjas(ctx, alineadas):
            bx, by = block_indices((fila1 - fila0, ancho), ctx['transformada'] * Affine.translation(0, fila0), ctx['bloque_m'])
            bloque = bx * 1000003 + by
            base_grupo = ctx['tierra'][fila0:fila1] & np.isin(bloque, claves)
            base = base_grupo | (ctx['tierra'][fila0:fila1] & extras[fila0:fila1]) if extras is not None else base_grupo
            if not base.any():
                continue
            relieve = leer_relieve((elevacion, pendiente), fila0, fila1, ancho)
            meses_por_anio = {}
            for v in ventanas:
                for a, m in meses_de(v):
                    meses_por_anio.setdefault(a, set()).add(m)
            votos = {(a, m): v for a, meses in meses_por_anio.items()
                     for m, v in votos_de_meses(isla, a, sorted(meses), fila0, fila1, ancho).items()}
            comun_franja = comunes[fila0:fila1] if comunes is not None else None
            pares = []
            for v in ventanas:
                compuesto = leer_filas(piezas[v], range(1, 8), fila0, fila1, ancho, np.int16, NODATA)
                etiqueta, con_voto = etiqueta_de_ventana({par: votos[par] for par in meses_de(v)}, v)
                con_entrada = entrada_valida(compuesto, relieve)
                valido = base & con_entrada
                fila, columna = np.nonzero(valido)
                x = np.column_stack([compuesto[i][valido] / 10000 for i in range(6)] + [r[valido] for r in relieve]).astype('float32')
                franja = {'x': x, 'y': etiqueta[valido].astype('int64'), 'bloque': bloque[valido], 'fila': fila + fila0, 'columna': columna,
                          'en_grupo': base_grupo[valido], 'con_voto': con_voto[valido],
                          'es_comun': comun_franja[valido] if comun_franja is not None else np.ones(len(fila), dtype=bool),
                          **cuentas_de_franja(base_grupo, con_voto, con_entrada)}
                if comun_franja is not None:
                    franja['cuentas_comunes'] = cuentas_de_franja(base_grupo & comun_franja, con_voto, con_entrada)
                pares.append((v, franja))
            yield {'fila0': fila0, 'fila1': fila1, 'base_grupo': base_grupo, 'bloque': bloque, 'ventanas': pares}


def franjas_de_ventana(isla, anio, ventana, grupo):
    """Genera, por franja de filas, los píxeles válidos de una ventana en los bloques de `grupo` (sin imputar)."""
    for franja_de_filas in franjas_de_ventanas(isla, anio, [ventana], grupo):
        _, franja = franja_de_filas['ventanas'][0]
        usar = franja['en_grupo'] & franja['con_voto']
        yield {**{clave: franja[clave][usar] for clave in ('x', 'y', 'bloque', 'fila', 'columna')},
               **{clave: franja[clave] for clave in ('n_referencia', 'n_sin_entrada', 'n_sin_voto', 'n_base')}}


@lru_cache(maxsize=None)
def contar_base(isla, grupo):
    """Píxeles de tierra de los bloques del grupo: el denominador de la cobertura, igual para toda configuración."""
    ctx = contexto_isla(isla)
    alto, ancho = ctx['forma']
    claves = claves_de_bloques(isla, grupo)
    total = 0
    for fila0 in range(0, alto, ALTO_FRANJA):
        fila1 = min(alto, fila0 + ALTO_FRANJA)
        bx, by = block_indices((fila1 - fila0, ancho), ctx['transformada'] * Affine.translation(0, fila0), ctx['bloque_m'])
        total += int((ctx['tierra'][fila0:fila1] & np.isin(bx * 1000003 + by, claves)).sum())
    return total


def datos_anual14(isla, anios, grupo, **opciones):
    """Cargador original de las 14 variables, sin los píxeles sin ningún voto de DW en el año (como el baseline)."""
    datos = cargar_isla(isla, anios, grupo, **opciones)
    con_voto = np.isin(datos['cruda'], CLASES)
    return {clave: datos[clave][con_voto] for clave in ('x', 'cruda', 'bloque')}, int((~con_voto).sum())


def franjas_de_evaluacion(nombre, isla, anio, ventana, grupo):
    if nombre != 'anual14':
        yield from franjas_de_ventana(isla, anio, ventana, grupo)
        return
    datos, sin_voto = datos_anual14(isla, [anio], grupo)
    yield {'x': datos['x'], 'y': datos['cruda'], 'bloque': datos['bloque'], 'n_referencia': len(datos['cruda']),
           'n_sin_entrada': 0, 'n_sin_voto': sin_voto}


def candidatos_de_ventana(isla, anio, ventana, grupo, tope, rng):
    """Retiene hasta `tope` píxeles al azar por franja, más el total válido de cada franja (muestreo exacto posterior)."""
    partes, totales = [], []
    for franja in franjas_de_ventana(isla, anio, ventana, grupo):
        n = len(franja['y'])
        if n:
            elegidos = rng.choice(n, min(n, tope), replace=False)
            partes.append({clave: franja[clave][elegidos] for clave in CAMPOS_MUESTRA})
            totales.append(n)
    return partes, np.array(totales, dtype=int)


def muestra_uniforme(partes, totales, cuota, rng):
    """Muestra sin reemplazo, uniforme sobre todos los píxeles válidos, a partir de los candidatos por franja."""
    if cuota == 0:
        return {clave: partes[0][clave][:0] for clave in partes[0]} if partes else {}
    por_franja = rng.multivariate_hypergeometric(totales, cuota)
    return {clave: np.concatenate([p[clave][:k] for p, k in zip(partes, por_franja)]) for clave in partes[0]}


def datos_de_entrenamiento(nombre, semilla, detalle=False):
    """Muestra de entrenamiento de San Cristóbal con el mismo presupuesto por año en todas las configuraciones.

    Con `detalle=True` añade un cuarto resultado, `{'fila', 'columna', 'anio', 'ventana'}` alineado con `x` e `y`; la muestra es la misma.
    """
    if nombre == 'anual14':
        if detalle:
            raise ValueError('anual14 no tiene ventanas')
        datos, sin_voto = datos_anual14('san_cristobal', ANIOS_ENTRENAMIENTO, 'entrenamiento', maximo_por_anio=PRESUPUESTO, semilla=semilla)
        return datos['x'], datos['cruda'], {'anios': list(ANIOS_ENTRENAMIENTO), 'sin_voto_descartados': sin_voto}
    rng = np.random.default_rng(semilla)
    muestras, informe = [], {}
    for anio in ANIOS_ENTRENAMIENTO:
        ventanas = ventanas_de_configuracion(nombre, anio)
        candidatos = [candidatos_de_ventana('san_cristobal', anio, v, 'entrenamiento', PRESUPUESTO, rng) for v in ventanas]
        disponibles = [int(totales.sum()) for _, totales in candidatos]
        cuotas, deficit = cuotas_por_ventana(ventanas, disponibles)
        for orden, ((partes, totales), cuota) in enumerate(zip(candidatos, cuotas)):
            if cuota:
                muestra = muestra_uniforme(partes, totales, cuota, rng)
                muestras.append({**muestra, 'anio': np.full(len(muestra['y']), anio), 'ventana': np.full(len(muestra['y']), orden)})
        informe[anio] = {'ventanas': len(ventanas), 'disponibles': disponibles, 'cuotas': cuotas, 'deficit': deficit}
    x, y = (np.concatenate([m[clave] for m in muestras]) for clave in ('x', 'y'))
    if not detalle:
        return x, y, informe
    return x, y, informe, {clave: np.concatenate([m[clave] for m in muestras]) for clave in ('fila', 'columna', 'anio', 'ventana')}


def datos_de_validacion(nombre):
    """Todos los píxeles-ventana válidos de San Cristóbal 2023 (sin submuestreo)."""
    if nombre == 'anual14':
        datos, _ = datos_anual14('san_cristobal', [ANIO_VALIDACION], 'validacion')
        return datos['x'], datos['cruda']
    franjas = [f for v in ventanas_de_configuracion(nombre, ANIO_VALIDACION)
               for f in franjas_de_ventana('san_cristobal', ANIO_VALIDACION, v, 'validacion') if len(f['y'])]
    return np.concatenate([f['x'] for f in franjas]), np.concatenate([f['y'] for f in franjas])


def n_bandas_estandarizadas(nombre):
    return 12 if nombre == 'anual14' else 6


def estandarizar(estandarizador, x, n_bandas):
    x = x.copy()
    x[:, :n_bandas] = estandarizador(x[:, :n_bandas])
    return x


def entrenar_configuracion(nombre, semilla):
    """MLP-CE de la configuración; el estandarizador se ajusta solo con las muestras de entrenamiento."""
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())['estudiante']
    x, y, informe = datos_de_entrenamiento(nombre, semilla)
    xv, yv = datos_de_validacion(nombre)
    n = n_bandas_estandarizadas(nombre)
    estandarizador = Standardizer.fit(x[:, :n])
    modelo, historia = entrenar(estandarizar(estandarizador, x, n), y, np.ones(len(y), dtype='float32'),
                                estandarizar(estandarizador, xv, n), yv, cfg, semilla, 'ce')
    return modelo, estandarizador, {'n_entrenamiento': int(len(y)), 'n_validacion': int(len(yv)), 'muestreo': informe, **historia}


def metricas_de_matriz(matriz):
    matriz = np.asarray(matriz, dtype=float)
    soporte, predichos, tp = matriz.sum(axis=1), matriz.sum(axis=0), np.diag(matriz)
    f1 = np.divide(2 * tp, soporte + predichos, out=np.zeros(3), where=(soporte + predichos) > 0)
    recall = np.divide(tp, soporte, out=np.zeros(3), where=soporte > 0)
    esperado = (soporte * predichos).sum() / matriz.sum() ** 2
    kappa = (tp.sum() / matriz.sum() - esperado) / (1 - esperado) if esperado != 1 else None
    return {'f1_macro': float(f1.mean()), 'kappa': kappa, 'exactitud_balanceada': float(recall[soporte > 0].mean()),
            'f1_por_clase': f1.tolist(), 'recall_por_clase': recall.tolist(), 'soporte': soporte.tolist(), 'confusion': matriz.tolist()}


def acumular(matrices, bloque, y, pred):
    """Suma las matrices de confusión por bloque (clave = identificador de bloque)."""
    codigo = (y - 1) * 3 + pred - 1
    for clave in np.unique(bloque):
        cuenta = np.bincount(codigo[bloque == clave], minlength=9).reshape(3, 3)
        matrices[int(clave)] = matrices.get(int(clave), 0) + cuenta


def resumir_capa1(nombre, isla, anio, grupo, ventanas, acumulados, base, remuestreos, semilla):
    """Resultado de la capa 1 a partir de `acumulados = [(ventana, matrices_por_bloque, cuentas)]`, una entrada por ventana."""
    total, por_ventana = {}, []
    for ventana, propias, cuentas in acumulados:
        for clave, matriz in propias.items():
            total[clave] = total.get(clave, 0) + matriz
        metricas = metricas_de_matriz(sum(propias.values())) if propias else {}
        por_ventana.append({'ventana': f'{ventana.tipo}{ventana.indice:02d}', **cuentas, **metricas})
    matrices = np.array(list(total.values()))
    validos = sum(f['n_validos'] for f in por_ventana)
    return {'configuracion': nombre, 'isla': isla, 'anio': anio, 'grupo': grupo, 'medida': 'concordancia_con_dynamic_world',
            'pooled': {**metricas_de_matriz(matrices.sum(axis=0)), **intervalos_desde_matrices(matrices, remuestreos, semilla)},
            'promedio_por_ventana': {'f1_macro': float(np.mean([f['f1_macro'] for f in por_ventana if 'f1_macro' in f]))},
            'n_pixeles_base': base, 'salidas_por_anio': len(ventanas),
            'ventanas_validas_medias_por_pixel': validos / base, 'cobertura_media_por_ventana': validos / (base * len(ventanas)),
            'por_ventana': por_ventana}


def evaluar_capa1(modelo, estandarizador, nombre, isla, anio, remuestreos=1000, semilla=0):
    """Concordancia con Dynamic World de cada ventana, sobre los píxeles válidos de la configuración (no es exactitud).

    anual14 usa su cargador propio: no cuenta n_sin_entrada (la validez de entrada la decide ese cargador).
    """
    n = n_bandas_estandarizadas(nombre)
    grupo = GRUPO_EVALUACION[isla]
    ventanas = ventanas_de_configuracion(nombre, anio)
    acumulados = []
    for ventana in ventanas:
        propias, cuentas = {}, dict.fromkeys(('n_referencia', 'n_validos', 'n_sin_entrada', 'n_sin_voto'), 0)
        for franja in franjas_de_evaluacion(nombre, isla, anio, ventana, grupo):
            for clave in ('n_referencia', 'n_sin_entrada', 'n_sin_voto'):
                cuentas[clave] += franja[clave]
            if len(franja['y']):
                pred = predict_proba(modelo, estandarizar(estandarizador, franja['x'], n), device='cpu').argmax(axis=1) + 1
                acumular(propias, franja['bloque'], franja['y'], pred)
                cuentas['n_validos'] += len(franja['y'])
        acumulados.append((ventana, propias, cuentas))
    return resumir_capa1(nombre, isla, anio, grupo, ventanas, acumulados, contar_base(isla, grupo), remuestreos, semilla)


def correr(nombre, semilla):
    """Entrena una configuración y evalúa la capa 1 en San Cristóbal 2024 y, sin ver esas islas, en Isabela y Fernandina."""
    inicio = time.perf_counter()
    modelo, estandarizador, entrenamiento = entrenar_configuracion(nombre, semilla)
    MODELOS.mkdir(parents=True, exist_ok=True)
    estandarizador.to_json(MODELOS / f'{nombre}_s{semilla}_estandarizador.json')
    torch.save(modelo.state_dict(), MODELOS / f'{nombre}_s{semilla}.pt')
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())['evaluacion']['intervalos']
    resultado = {'configuracion': nombre, 'semilla': semilla, 'entrenamiento': entrenamiento,
                 'capa1': {isla: evaluar_capa1(modelo, estandarizador, nombre, isla, ANIO_PRUEBA, cfg['remuestreos'], cfg['semilla'])
                           for isla in GRUPO_EVALUACION},
                 'segundos': time.perf_counter() - inicio}
    SALIDA.mkdir(parents=True, exist_ok=True)
    (SALIDA / f'piloto_capa1_{nombre}_s{semilla}.json').write_text(json.dumps(resultado, indent=2, default=float))
    return resultado


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--configuracion', required=True, choices=list(CONFIGURACIONES))
    parser.add_argument('--semilla', type=int, required=True)
    args = parser.parse_args()
    correr(args.configuracion, args.semilla)


if __name__ == '__main__':
    main()
