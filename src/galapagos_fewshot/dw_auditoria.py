"""Read-only diagnostics for the nine-class Dynamic World products."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from sklearn.metrics import confusion_matrix

from .dw_cubo import moda_anual

RAIZ = Path(__file__).resolve().parents[2]


def _protocolo():
    with (RAIZ / 'configs/dw_destilacion.yaml').open() as archivo:
        return yaml.safe_load(archivo)['anios_protocolo']


def verificar_insumos():
    """Check each protocol cube and clean label grid before analysis."""
    verificados = {}
    for isla, anios in _protocolo().items():
        for anio in anios:
            rutas = [RAIZ / 'data/processed' / carpeta / f'{isla}_{anio}.npz'
                     for carpeta in ('dw_cubo', 'dw_limpio')]
            for ruta in rutas:
                if not ruta.is_file():
                    raise FileNotFoundError(ruta)
            with np.load(rutas[0]) as cubo, np.load(rutas[1]) as limpio:
                if not {'tierra', 'conteos', 'meses_validos', 'transform', 'crs'} <= set(cubo.files) or not {'etiquetas9', 'retenido', 'confianza', 'transform', 'crs'} <= set(limpio.files):
                    raise ValueError(f'Faltan campos de rejilla: {isla} {anio}')
                forma = cubo['tierra'].shape
                if (cubo['conteos'].shape != (9, *forma)
                        or cubo['meses_validos'].shape != forma
                        or any(limpio[k].shape != forma for k in ('etiquetas9', 'retenido', 'confianza'))
                        or not np.array_equal(cubo['transform'], limpio['transform'])
                        or str(cubo['crs']) != str(limpio['crs'])):
                    raise ValueError(f'Rejillas incompatibles: {isla} {anio}')
                verificados[f'{isla}_{anio}'] = {'forma': forma, 'tierra': int(cubo['tierra'].sum())}
    return verificados


def transicion_crudo_limpio(isla, anio):
    ruta = RAIZ / 'data/processed'
    with np.load(ruta / 'dw_cubo' / f'{isla}_{anio}.npz') as cubo, np.load(ruta / 'dw_limpio' / f'{isla}_{anio}.npz') as limpio:
        crudo = moda_anual(cubo['conteos'])
        final = limpio['etiquetas9']
        valido = cubo['tierra'].astype(bool) & (crudo < 9) & (final < 9)
        return confusion_matrix(crudo[valido], final[valido], labels=range(9))


def metricas_por_clase(conf):
    matriz = np.asarray(conf)
    if matriz.shape != (9, 9) or np.any(matriz < 0):
        raise ValueError('Se requiere una matriz 9×9 de conteos no negativos')
    referencia, prediccion = matriz.sum(axis=1), matriz.sum(axis=0)
    aciertos = matriz.diagonal()
    filas = []
    for clase in range(9):
        soporte, predicho, tp = referencia[clase], prediccion[clase], aciertos[clase]
        def cociente(num, den):
            return float(num / den) if den else np.nan
        filas.append({'clase': clase, 'soporte_ref': soporte, 'soporte_pred': predicho,
                      'precision': cociente(tp, predicho) if soporte else np.nan,
                      'recall': cociente(tp, soporte),
                      'f1': cociente(2 * tp, soporte + predicho) if soporte else np.nan,
                      'iou': cociente(tp, soporte + predicho - tp) if soporte else np.nan,
                      'soporte_cero': bool(soporte == 0), 'n_clases_promediadas': np.nan})
    tabla = pd.DataFrame(filas)
    presentes = tabla[tabla.soporte_ref > 0]
    agregado = {'clase': 'macro_con_soporte', 'soporte_ref': int(referencia.sum()),
                'soporte_pred': int(prediccion.sum()), 'soporte_cero': presentes.empty,
                'n_clases_promediadas': len(presentes)}
    for columna in ('precision', 'recall', 'f1', 'iou'):
        agregado[columna] = presentes[columna].mean()
        agregado[f'n_clases_promediadas_{columna}'] = int(presentes[columna].notna().sum())
    return pd.concat([tabla, pd.DataFrame([agregado])], ignore_index=True)


def tamano_muestra(semiancho, p=0.5, confianza=0.95):
    """Conservative normal-approximation sample size for planning."""
    if not (0 < semiancho < 1 and 0 <= p <= 1 and 0 < confianza < 1):
        raise ValueError('Parámetros de muestreo fuera de rango')
    z = 1.96 if confianza == 0.95 else norm.ppf((1 + confianza) / 2)
    return int(np.ceil(z * z * p * (1 - p) / semiancho ** 2))


def diagnostico_resolucion(isla, anio, clase):
    """Summarize fractional votes on the existing 30 m land grid."""
    if not 0 <= clase < 9:
        raise ValueError('Clase fuera del rango 0–8')
    ruta = RAIZ / 'data/processed/dw_cubo' / f'{isla}_{anio}.npz'
    with np.load(ruta) as archivo:
        votos = archivo['conteos']
        tierra = archivo['tierra'].astype(bool)
    total = votos.sum(axis=0)
    proporcion = np.divide(votos[clase], total, out=np.zeros_like(total, dtype=float), where=total > 0)
    maximos = votos.max(axis=0)
    moda = moda_anual(votos)
    modal = tierra & (moda == clase)
    empate = tierra & (total > 0) & (votos[clase] == maximos) & ((votos == maximos).sum(axis=0) > 1)
    orden = np.argsort(-votos.astype('float32'), axis=0, kind='stable')
    segundas = np.bincount(orden[1][modal], minlength=9)
    conteos_10m = votos_modales_10m(isla, anio)
    n10 = int(conteos_10m[clase]) if conteos_10m is not None else None
    return {'isla': isla, 'anio': anio, 'clase': clase, 'denominador_tierra': int(tierra.sum()),
            'algun_voto': int((tierra & (votos[clase] > 0)).sum()),
            **{f'proporcion_ge_{limite}': int((tierra & (proporcion >= limite)).sum())
               for limite in (0.1, 0.3, 0.5)},
            'modal_30m': int(modal.sum()), 'empate_maximo': int(empate.sum()),
            'modal_y_empate': int((modal & empate).sum()),
            'segunda_clase_mas_votada': int(segundas.argmax()) if modal.any() else None,
            'segunda_clase_conteos': segundas.tolist(),
            'veces_segunda_clase': int((tierra & (total > 0) & (orden[1] == clase)).sum()),
            'modal_10m': n10, 'razon_conteo_px': n10 / int(modal.sum()) if n10 is not None and modal.any() else None,
            'razon_area_10m_30m': n10 / (9 * int(modal.sum())) if n10 is not None and modal.any() else None,
            'motivo_10m': None if n10 is not None else 'No hay archivos locales de 10 m.'}


def embudo_clase(isla, anio, clase, *, umbrales=None, tau=None, sin_reglas_fisicas=False):
    """Follow raw modal pixels through each filter, separately for each spatial group."""
    import json
    from affine import Affine
    from .dw_cubo import entropia_votos, f_valid, mascara_tau
    from .dw_datos import cargar_isla
    from .dw_limpieza import mascara_bloques

    if anio not in _protocolo().get(isla, ()) or not 0 <= clase < 9:
        raise ValueError('Isla, año o clase fuera del protocolo')
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    if umbrales is None:
        umbrales = json.loads((RAIZ / 'results/metrics/dw_umbrales_entrenamiento.json').read_text())['umbrales']
    if tau is None:
        tau = cfg['tau_principal']
    ruta = RAIZ / 'data/processed'
    with np.load(ruta / 'dw_cubo' / f'{isla}_{anio}.npz') as cubo, np.load(ruta / 'dw_limpio' / f'{isla}_{anio}.npz') as limpio:
        votos = cubo['conteos']
        tierra = cubo['tierra'].astype(bool)
        modal = moda_anual(votos)
        transformada = Affine(*cubo['transform'])
        valido = mascara_tau(f_valid(cubo['meses_validos']), tau)
        entropia = entropia_votos(votos)
        final = modal if sin_reglas_fisicas else limpio['etiquetas9']
        grupos = ('entrenamiento', 'validacion', 'prueba') if isla == 'san_cristobal' else ('adaptacion', 'evaluacion')
        particion = 'sc' if isla == 'san_cristobal' else isla
        tabla = {}
        for grupo in grupos:
            bloques = mascara_bloques(tierra.shape, transformada, etapa['particiones']['bloque_m'],
                                     RAIZ / 'results/stage1b_registro' / f'particiones_{particion}.csv', grupo)
            m0 = tierra & (modal == clase)
            m1 = m0 & valido
            m2 = m1 & bloques
            umbral = umbrales.get(str(clase), umbrales.get(clase))
            m3 = m2 & (entropia <= umbral) if umbral is not None else np.zeros_like(m2)
            m4 = m3 & (final == clase)
            datos = cargar_isla(isla, [anio], grupo)
            m5 = np.zeros_like(m4)
            m5[datos['fila'], datos['columna']] = True
            mascaras = [m0, m1, m2, m3, m4]
            nombres = ['moda_30m', 'tau', 'bloques_grupo', 'entropia', 'reglas_fisicas']
            if isla == 'san_cristobal' and grupo == 'entrenamiento' and anio in etapa['anios']['entrenamiento']:
                muestra = _muestra_estudiante()
                seleccion_anio = muestra['anio'] == anio
                seleccion = np.zeros_like(m4)
                seleccion[muestra['fila'][seleccion_anio], muestra['columna'][seleccion_anio]] = True
                mascaras.append(m4 & m5 & seleccion)
                nombres.append('muestreo_px_por_anio')
            mascaras.append(mascaras[-1] & m5)
            nombres.append('estudiante_entrenamiento')
            conteos = [int(m.sum()) for m in mascaras]
            tabla[grupo] = [{'etapa': nombre, 'n': n,
                              'fraccion_del_anterior': n / conteos[i-1] if i and conteos[i-1] else np.nan}
                             for i, (nombre, n) in enumerate(zip(nombres, conteos))]
    return {'isla': isla, 'anio': anio, 'clase': clase, 'denominador_tierra': int(tierra.sum()), 'grupos': tabla}



def _muestra_estudiante():
    from .dw_datos import cargar_isla
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    return cargar_isla('san_cristobal', cfg['anios']['entrenamiento'], 'entrenamiento',
                       maximo_por_anio=cfg['muestreo']['px_entrenamiento_por_anio'])


def _clases():
    from .dw_mensual import _clases as clases
    return clases()


def _datos_evaluacion(isla):
    from .dw_datos import cargar_isla
    from .mlp import Standardizer
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer_9c.json')
    grupo = 'prueba' if isla == 'san_cristobal' else 'evaluacion'
    return cargar_isla(isla, [2024], grupo, normalizador)


def _predecir(datos, semilla):
    import pickle
    from .dw_transferencia import zero_shot
    with (RAIZ / f'results/models/dw_student_limpio_sce_{semilla}_9c.pkl').open('rb') as archivo:
        modelo = pickle.load(archivo)
    return zero_shot(modelo, datos['x'], clases_dw=True)


def comparaciones_9c(isla):
    datos = _datos_evaluacion(isla)
    matrices = {'limpio_vs_crudo': [], 'estudiante_vs_limpio': [], 'estudiante_vs_crudo': []}
    crudo, limpio = datos['cruda9'], datos['y9']
    valido = (crudo < 9) & (limpio < 9)
    retenido = valido & datos['retenido']
    matriz = confusion_matrix(crudo[valido], limpio[valido], labels=range(9))
    semillas = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())['estudiante']['semillas']
    for semilla in semillas:
        pred = _predecir(datos, semilla)
        matrices['limpio_vs_crudo'].append(matriz)
        matrices['estudiante_vs_limpio'].append(confusion_matrix(limpio[retenido], pred[retenido], labels=range(9)))
        matrices['estudiante_vs_crudo'].append(confusion_matrix(crudo[valido], pred[valido], labels=range(9)))
    salida = {}
    for nombre, conjunto in matrices.items():
        tablas = []
        for semilla, matriz in zip(semillas, conjunto):
            tabla = metricas_por_clase(matriz)
            tabla['semilla'] = semilla
            tabla['rotulo'] = 'agreement with Dynamic World'
            tabla['sesgo_retenidos'] = ('evaluated only on retained pixels (low entropy, high temporal coverage); optimistic' if nombre == 'estudiante_vs_limpio' else '')
            tabla['n_retenido'] = int(retenido.sum()) if nombre == 'estudiante_vs_limpio' else np.nan
            tablas.append(tabla)
        salida[nombre] = pd.concat(tablas, ignore_index=True)
    return salida, matrices


def wilson(aciertos, total, confianza=.95):
    if total < 0 or aciertos < 0 or aciertos > total:
        raise ValueError('Conteos inválidos')
    if not total:
        return np.nan, np.nan
    z = norm.ppf((1 + confianza) / 2)
    p = aciertos / total
    den = 1 + z*z/total
    centro = (p + z*z/(2*total))/den
    margen = z*np.sqrt(p*(1-p)/total + z*z/(4*total*total))/den
    return max(0.0, centro-margen), min(1.0, centro+margen)


def inventario_independiente():
    import rasterio
    from .dw_cubo import a_tres_clases
    clases = _clases()
    destinos = a_tres_clases(np.arange(len(clases)))
    # A macroclass distinguishes a DW class only when it has a single member.
    unica = {c: (destinos == destinos[c]).sum() == 1 for c in range(len(clases))}
    filas = []
    for isla in _protocolo():
        ruta = RAIZ / 'data/reference' / f'referencias_{isla}_30m.tif'
        with rasterio.open(ruta) as src:
            ref = src.read(1, masked=True)
            n = int(np.isin(ref.filled(0), [1, 2, 3]).sum())
        for c, clase in enumerate(clases):
            filas.append(dict(isla=isla, clase=clase, fuente='WorldCover intersection Esri',
                              n_puntos_o_pixeles=n, puede_evaluar=unica[c], rotulo='independent validation'))
        ruta_manual = RAIZ / 'data/reference/validacion' / f'puntos_ciegos_{isla}_etiquetado.csv'
        if ruta_manual.exists():
            n = int(pd.read_csv(ruta_manual).clase_real.isin([1, 2, 3]).sum())
            for c, clase in enumerate(clases):
                filas.append(dict(isla=isla, clase=clase, fuente='manual photointerpretation',
                                  n_puntos_o_pixeles=n, puede_evaluar=unica[c], rotulo='independent validation'))
    return pd.DataFrame(filas)


def validacion_independiente_3c(isla):
    from .dw_cubo import a_tres_clases
    from .validacion_evaluar import validar_etiquetas, estimar_srs
    base = RAIZ / 'data/reference/validacion'
    maestra = pd.read_csv(base / f'tabla_maestra_{isla}.csv')
    etiquetas = pd.read_csv(base / f'puntos_ciegos_{isla}_etiquetado.csv')
    datos = validar_etiquetas(maestra, etiquetas).merge(pd.read_csv(base / f'tabla_modelo9_{isla}.csv'), on='point_id', validate='one_to_one')
    with np.load(RAIZ / f'data/processed/dw_limpio/{isla}_2024.npz') as limpio:
        datos['clase_limpio'] = a_tres_clases(limpio['etiquetas9'][datos.fila.to_numpy(), datos.columna.to_numpy()])
    datos['clase_dw'] = a_tres_clases(datos.clase_dw9.to_numpy())
    datos['clase_modelo'] = a_tres_clases(datos.clase_modelo9.to_numpy())
    excluidos = int((datos.clase_real == 4).sum())
    filas = []
    for mapa, columna in [('DW raw', 'clase_dw'), ('DW clean', 'clase_limpio'), ('student', 'clase_modelo')]:
        auxiliar = datos.copy()
        auxiliar['clase_modelo'] = auxiliar[columna]
        est = estimar_srs(auxiliar, 'clase_modelo')
        validos = auxiliar[auxiliar.clase_real.isin([1, 2, 3])]
        for clase in (1, 2, 3):
            tp = int(((validos.clase_real == clase) & (validos.clase_modelo == clase)).sum())
            nref = int((validos.clase_real == clase).sum())
            npred = int((validos.clase_modelo == clase).sum())
            precision = est[f'UA_{clase}']['estimacion']
            recall = est[f'PA_{clase}']['estimacion']
            f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else np.nan
            lo, hi = wilson(tp, nref)
            plo, phi = wilson(tp, npred)
            filas.append(dict(isla=isla, mapa=mapa, clase=clase, soporte=nref, soporte_pred=npred,
                              precision=precision, precision_muestral=tp/npred if npred else np.nan, precision_wilson_inferior=plo, precision_wilson_superior=phi, recall=recall, recall_muestral=tp/nref if nref else np.nan, f1=f1, oa=est['OA']['estimacion'],
                              recall_wilson_inferior=lo, recall_wilson_superior=hi,
                              excluidos_codigo_4=excluidos, rotulo='independent validation (3 macroclasses)',
                              nota='Student uses previously selected crudo_ce model; Wilson uses unweighted proportions; descriptive only: stratified spatial sample'))
    return pd.DataFrame(filas)


def perfil_clase(isla, anio, clase):
    from scipy import ndimage
    from .dw_cubo import entropia_votos
    from .dw_limpieza import cargar_dem
    with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo:
        tierra = cubo['tierra'].astype(bool)
        modal = moda_anual(cubo['conteos'])
        mascara = tierra & (modal == clase)
        entropia = entropia_votos(cubo['conteos'])
        meses = cubo['meses_validos']
    dem, _ = cargar_dem(isla)
    etiquetas, n = ndimage.label(mascara, structure=np.ones((3, 3)))
    tamanos = np.bincount(etiquetas.ravel(), minlength=n+1)[1:]
    resultado = {'isla': isla, 'anio': anio, 'clase': clase, 'n': int(mascara.sum()), 'denominador_tierra': int(tierra.sum()),
                 'componentes': int(n), 'componentes_menores_4_fraccion_px': float(tamanos[tamanos < 4].sum()/mascara.sum()) if mascara.any() else np.nan}
    for nombre, valores in [('elevacion', dem['elevacion'][mascara]), ('pendiente', dem['pendiente'][mascara]),
                            ('entropia', entropia[mascara]), ('meses', meses[mascara]), ('componente', tamanos)]:
        valores = valores[np.isfinite(valores)]
        for q in (10, 50, 90):
            resultado[f'{nombre}_p{q}'] = float(np.percentile(valores, q)) if len(valores) else np.nan
    if clase == 0:
        dist = ndimage.distance_transform_edt(tierra, sampling=30)[mascara]
        resultado['distancia_borde_mediana_m'] = float(np.median(dist)) if len(dist) else np.nan
        resultado['fraccion_distancia_borde_menor_100m'] = float(np.mean(dist < 100)) if len(dist) else np.nan
    return resultado


def agua_por_isla():
    tabla = pd.read_csv(RAIZ / 'results/metrics/dw_agua_por_isla.csv')
    perfiles = {isla: perfil_clase(isla, 2024, 0) for isla in tabla.isla.unique()}
    tabla['agua_dw_fraccion_menos_100m_borde'] = tabla.isla.map(lambda isla: perfiles[isla]['fraccion_distancia_borde_menor_100m'])
    tabla['agua_dw_elevacion_mediana_m'] = tabla.isla.map(lambda isla: perfiles[isla]['elevacion_p50'])
    nuevos = []
    for isla in tabla.isla.unique():
        datos = _datos_evaluacion(isla)
        agua = _predecir(datos, 0) == 0
        n = len(agua)
        elevacion = datos['x'][:, 12]
        nuevos.append(dict(isla=isla, grupo='prueba' if isla == 'san_cristobal' else 'evaluacion',
                           fuente='estudiante_semilla_0', n_validos=n, n_agua=int(agua.sum()),
                           porcentaje_agua=100*agua.mean() if n else np.nan,
                           porcentaje_agua_bajo_100m=100*np.mean(elevacion[agua] < 100) if agua.any() else np.nan,
                           agua_dw_fraccion_menos_100m_borde=perfiles[isla]['fraccion_distancia_borde_menor_100m'],
                           agua_dw_elevacion_mediana_m=perfiles[isla]['elevacion_p50']))
    tabla = pd.concat([tabla, pd.DataFrame(nuevos)], ignore_index=True)
    tabla['rotulo'] = 'agreement with Dynamic World / independent validation'
    return tabla


def control_fernandina():
    import pickle
    import rasterio
    from contextlib import ExitStack
    from .dw_datos import cargar_isla
    from .mlp import Standardizer
    from .validacion_preparar import predecir_rejilla
    normer = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer_9c.json')
    protocolo = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    with (RAIZ / 'results/models/dw_student_limpio_sce_0_9c.pkl').open('rb') as f:
        modelo = pickle.load(f)
    filas = []
    for anio in _protocolo()['fernandina']:
        datos = cargar_isla('fernandina', [anio], 'evaluacion', normer)
        pred = _predecir(datos, 0)
        with np.load(RAIZ / f'data/processed/dw_cubo/fernandina_{anio}.npz') as cubo, np.load(RAIZ / f'data/processed/dw_limpio/fernandina_{anio}.npz') as limpio:
            tierra = cubo['tierra'].astype(bool)
            modal = moda_anual(cubo['conteos'])
            final = limpio['etiquetas9']
            area_px = abs(float(cubo['transform'][0] * cubo['transform'][4])) / 1e6
            with ExitStack() as stack:
                rutas = [RAIZ / f'data/interim/1b/fernandina_{anio}_{t}.tif' for t in ('calida','garua')]
                rutas += [RAIZ / f'data/interim/dem30/fernandina_{c}.tif' for c in ('elevacion','pendiente')]
                fuentes = [stack.enter_context(rasterio.open(r)) for r in rutas]
                pred_total = predecir_rejilla(fuentes, tierra, modal, protocolo, modelo, normer, nueve_clases=True)
            evaluacion = np.zeros_like(tierra)
            evaluacion[datos['fila'], datos['columna']] = True
            for bloque, base, pred_grid in [('student evaluation', evaluacion, None), ('full land', tierra, pred_total)]:
                n_base = int(base.sum()); area = n_base * area_px
                n_faltan = int((base & (pred_total == 255)).sum()) if pred_grid is not None else 0
                for clase in (4, 6):
                    n_est = int((pred == clase).sum()) if pred_grid is None else int((base & (pred_total == clase)).sum())
                    for fuente, n in [('DW raw', int((base & (modal == clase)).sum())),
                                      ('DW clean', int((base & (final == clase)).sum())), ('student', n_est)]:
                        incompleto = fuente == 'student' and n_faltan > 0
                        filas.append(dict(anio=anio, clase=_clases()[clase], bloque=bloque, fuente=fuente,
                                          n=n if not incompleto else np.nan, n_observado=n, n_pixeles_base=n_base,
                                          n_sin_prediccion=n_faltan if fuente == 'student' else 0,
                                          denominador_km2=area, px_por_km2=n/area if area and not incompleto else np.nan,
                                          nota='Full-land student count unavailable where predictors are missing' if incompleto else '',
                                          rotulo='agreement with Dynamic World / control'))
    return pd.DataFrame(filas)


def componentes_asentamientos(isla):
    from scipy import ndimage
    union = None
    tierra = None
    resolucion = None
    for anio in _protocolo()[isla]:
        with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo:
            actual = cubo['tierra'].astype(bool)
            mascara = actual & (moda_anual(cubo['conteos']) == 6)
            if union is None:
                union, tierra = mascara, actual
                resolucion = abs(float(cubo['transform'][0]))
            else:
                if tierra.shape != actual.shape or not np.array_equal(tierra, actual):
                    raise ValueError('Las máscaras terrestres no coinciden entre años')
                union |= mascara
    etiquetas, cantidad = ndimage.label(union, structure=np.ones((3, 3)))
    conteos = np.bincount(etiquetas.ravel(), minlength=cantidad+1)
    minimo = yaml.safe_load((RAIZ / 'configs/auditoria_9c.yaml').read_text())['asentamiento_min_px']
    ids = sorted((i for i in range(1, cantidad+1) if conteos[i] >= minimo), key=lambda i: (-conteos[i], i))
    return etiquetas, ids, conteos, tierra, resolucion


def marco_de_muestreo(isla):
    from scipy import ndimage
    from affine import Affine
    from .dw_cubo import entropia_votos
    import json
    anio = max(_protocolo()[isla])
    ruta_manual = RAIZ / 'data/reference/validacion' / f'tabla_maestra_{isla}.csv'
    puntos = pd.read_csv(ruta_manual) if ruta_manual.exists() else pd.DataFrame(columns=['fila', 'columna'])
    umbrales = json.loads((RAIZ / 'results/metrics/dw_umbrales_entrenamiento.json').read_text())['umbrales']
    with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo, np.load(RAIZ / f'data/processed/dw_limpio/{isla}_{anio}.npz') as limpio:
        tierra = cubo['tierra'].astype(bool)
        moda = moda_anual(cubo['conteos'])
        h = entropia_votos(cubo['conteos'])
        retenido = limpio['retenido'].astype(bool)
        resolucion = abs(Affine(*cubo['transform']).a)
        disponibles = tierra & (moda < 9)
        if len(puntos):
            libres = np.ones(tierra.shape, dtype=bool)
            libres[puntos.fila.to_numpy(), puntos.columna.to_numpy()] = False
            disponibles &= ndimage.distance_transform_edt(libres, sampling=resolucion) >= 100
        etiquetas_asentamiento, ids, _, _, _ = componentes_asentamientos(isla)
        componentes = np.isin(etiquetas_asentamiento, ids)
        distancia = ndimage.distance_transform_edt(~componentes, sampling=resolucion) if componentes.any() else np.full(tierra.shape, np.inf)
        proximidades = [('within component', componentes), ('within 500 m', ~componentes & (distancia <= 500)), ('farther than 500 m', distancia > 500)]
        filas = []
        for clase, nombre in enumerate(_clases()):
            umbral = umbrales.get(str(clase), np.nan)
            for lado, m in [('inside', moda == clase), ('outside', moda != clase)]:
                for ret, r in [('retained', retenido), ('not retained', ~retenido)]:
                    for nivel, e in [('low', h <= umbral), ('high', h > umbral)]:
                        for proximidad, zona in (proximidades if nombre == 'built' else [('not applicable', tierra)]):
                            filas.append(dict(isla=isla, anio=anio, clase=nombre, lado=lado, retencion=ret,
                                              entropia=nivel, proximidad_asentamiento=proximidad,
                                              n_disponible=int((disponibles & m & r & e & zona).sum()),
                                              distancia_minima_m=100, estado='frame only; no points generated',
                                              nota='Excludes existing manual points within 100 m; future few-shot locations not supplied',
                                              rotulo='independent validation'))
    return pd.DataFrame(filas)


def generar_resultados():
    """Compute audit outputs only; never rewrite the source products."""
    import json
    from affine import Affine
    from .dw_cubo import entropia_votos, f_valid
    from .dw_datos import cargar_isla
    from .dw_limpieza import mascara_bloques
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    auditoria = yaml.safe_load((RAIZ / 'configs/auditoria_9c.yaml').read_text())
    umbrales = json.loads((RAIZ / 'results/metrics/dw_umbrales_entrenamiento.json').read_text())['umbrales']
    destino = RAIZ / 'results/metrics'
    destino.mkdir(parents=True, exist_ok=True)
    verificar_insumos()
    embudo, resolucion, composicion, perfiles, entropias = [], [], [], [], []
    for isla, anios in _protocolo().items():
        grupos = ('entrenamiento', 'validacion', 'prueba') if isla == 'san_cristobal' else ('adaptacion', 'evaluacion')
        for anio in anios:
            print(f'auditoria: {isla} {anio}', flush=True)
            with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo, np.load(RAIZ / f'data/processed/dw_limpio/{isla}_{anio}.npz') as limpio:
                votos = cubo['conteos']
                tierra = cubo['tierra'].astype(bool)
                modal = moda_anual(votos)
                final = limpio['etiquetas9']
                retenido = limpio['retenido'].astype(bool)
                h = entropia_votos(votos)
                fv = f_valid(cubo['meses_validos'])
                votos_total = votos.sum(axis=0)
                maxima = votos.max(axis=0)
                empate = (votos == maxima).sum(axis=0) > 1
                orden = np.argsort(-votos.astype('float32'), axis=0, kind='stable')
                transform = Affine(*cubo['transform'])
                partida = RAIZ / 'results/stage1b_registro' / f"particiones_{'sc' if isla == 'san_cristobal' else isla}.csv"
                mascaras_grupo = {}
                for grupo in grupos:
                    bloques = mascara_bloques(tierra.shape, transform, etapa['particiones']['bloque_m'], partida, grupo)
                    datos = cargar_isla(isla, [anio], grupo)
                    entradas = np.zeros_like(tierra)
                    entradas[datos['fila'], datos['columna']] = True
                    mascaras_grupo[grupo] = (bloques, entradas)
                    del datos
                for c, nombre in enumerate(_clases()):
                    m = tierra & (modal == c)
                    total_tierra = int(tierra.sum())
                    prop = np.divide(votos[c], votos_total, out=np.zeros_like(votos_total, dtype='float32'), where=votos_total > 0)
                    segunda = np.bincount(orden[1][m], minlength=9)
                    resolucion.append(dict(isla=isla, anio=anio, clase=nombre, denominador_tierra=total_tierra,
                        algun_voto=int((tierra & (votos[c]>0)).sum()), **{f'proporcion_ge_{v}': int((tierra & (prop>=v)).sum()) for v in (.1,.3,.5)},
                        modal_30m=int(m.sum()), empate_maximo=int((tierra & (votos_total>0) & (votos[c]==maxima) & empate).sum()),
                        modal_y_empate=int((m & empate).sum()), segunda_clase_mas_votada=_clases()[int(segunda.argmax())] if m.any() else None,
                        veces_segunda_clase=int((tierra & (votos_total>0) & (orden[1]==c)).sum()),
                        modal_10m=None, motivo_10m='available raster; annual 10m aggregation not yet computed', rotulo='agreement with Dynamic World'))
                    for fuente, sel in [('raw', m), ('clean', tierra & (final == c)), ('retained original', m & retenido), ('retained clean', tierra & (final == c) & retenido)]:
                        composicion.append(dict(isla=isla, anio=anio, clase=nombre, fuente=fuente, n=int(sel.sum()), denominador_tierra=total_tierra, rotulo='agreement with Dynamic World'))
                    if isla == 'san_cristobal' and anio in etapa['anios']['entrenamiento']:
                        x = h[m & mascaras_grupo['entrenamiento'][0] & (fv >= cfg['tau_principal'])]
                        if len(x):
                            for q in np.linspace(0, 1, 101):
                                entropias.append(dict(anio=anio, clase=nombre, cuantil=q, entropia=float(np.quantile(x,q)), n=len(x), umbral=umbrales.get(str(c)), rotulo='agreement with Dynamic World'))
                    if c not in (0,4,6,7):
                        continue
                    for grupo, (bloques, entradas) in mascaras_grupo.items():
                        for tau in sorted(set([cfg['tau_principal']] + auditoria['tau'])):
                            for estricto in auditoria['umbral_estricto']:
                                base = m & (fv >= tau) & bloques
                                umbral = umbrales.get(str(c), np.nan)
                                e = h < umbral if estricto else h <= umbral
                                masks = (m, m & (fv >= tau), base, base & e, base & e & (final == c), base & e & (final == c) & entradas)
                                nums = [int(v.sum()) for v in masks]
                                for i, (paso, n) in enumerate(zip(('moda_30m','tau','bloques_grupo','entropia','reglas_fisicas','estudiante_entrenamiento'), nums)):
                                    embudo.append(dict(isla=isla, anio=anio, clase=nombre, grupo=grupo, etapa=paso, n=n,
                                        fraccion_del_anterior=n/nums[i-1] if i and nums[i-1] else np.nan,
                                        denominador_tierra=total_tierra, tau=tau, umbral_estricto=estricto,
                                        exploratorio=bool(tau != cfg['tau_principal'] or estricto), rotulo='agreement with Dynamic World'))
                del orden, votos
            for c in (0,4,6,7):
                perfiles.append(perfil_clase(isla, anio, c))
    pd.DataFrame(embudo).to_csv(destino / 'auditoria_9c_embudo.csv', index=False)
    pd.DataFrame(resolucion).to_csv(destino / 'auditoria_9c_resolucion.csv', index=False)
    pd.DataFrame(composicion).to_csv(destino / 'auditoria_9c_distribucion.csv', index=False)
    pd.DataFrame(entropias).to_csv(destino / 'auditoria_9c_entropia.csv', index=False)
    tabla = pd.DataFrame(perfiles)
    for c in (0,4,6,7):
        tabla[tabla.clase == c].to_csv(destino / f'auditoria_9c_perfil_{_clases()[c]}.csv', index=False)
    corregir_embudo()
    return destino


def generar_complementos():
    import json
    salida = RAIZ / 'results/metrics'
    inventario_independiente().to_csv(salida / 'auditoria_9c_inventario_independiente.csv', index=False)
    agua_por_isla().to_csv(salida / 'auditoria_9c_agua.csv', index=False)
    for isla in ('isabela', 'fernandina'):
        validacion_independiente_3c(isla).to_csv(salida / f'auditoria_9c_validacion_3c_{isla}.csv', index=False)
    marcos = []
    config = yaml.safe_load((RAIZ / 'configs/auditoria_9c.yaml').read_text())
    for isla in _protocolo():
        marco = marco_de_muestreo(isla)
        for ancho in config['semiancho_ic']:
            tabla = marco.copy()
            tabla['semiancho'] = ancho
            tabla['n_requerido'] = tamano_muestra(ancho, confianza=config['confianza'])
            marcos.append(tabla)
    pd.concat(marcos, ignore_index=True).to_csv(salida / 'auditoria_9c_diseno_muestreo.csv', index=False)
    matrices = {}
    for isla in _protocolo():
        print(f'comparaciones: {isla}', flush=True)
        transicion = transicion_crudo_limpio(isla, 2024)
        filas = []
        for i in range(9):
            for j in range(9):
                filas.append(dict(isla=isla, anio=2024, crudo=_clases()[i], limpio=_clases()[j], n=int(transicion[i,j]),
                                  fraccion_fila=float(transicion[i,j]/transicion[i].sum()) if transicion[i].sum() else np.nan,
                                  rotulo='agreement with Dynamic World'))
        pd.DataFrame(filas).to_csv(salida / f'auditoria_9c_transicion_{isla}.csv', index=False)
        comparaciones, matriz = comparaciones_9c(isla)
        matrices[isla] = {k: [v.tolist() for v in conjunto] for k, conjunto in matriz.items()}
        for nombre, tabla in comparaciones.items():
            tabla.to_csv(salida / f'auditoria_9c_metricas_{isla}_{nombre}.csv', index=False)
            resumen = tabla.groupby('clase')[['precision', 'recall', 'f1', 'iou']].agg(['mean', 'std'])
            resumen.to_csv(salida / f'auditoria_9c_resumen_semillas_{isla}_{nombre}.csv')
    (salida / 'auditoria_9c_matrices.json').write_text(json.dumps(matrices, indent=2) + '\n')
    control_fernandina().to_csv(salida / 'auditoria_9c_control_fernandina.csv', index=False)


def votos_modales_10m(isla, anio):
    """Count annual modal classes in local ten-metre tiles, restricted to land."""
    import json
    import rasterio
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from rasterio.windows import Window, transform as window_transform
    from shapely.geometry import shape, mapping, Polygon
    rutas = sorted((RAIZ / 'DARWINET_DATASET').glob(f'dw_mensual_{isla}_{anio}*.tif'))
    if not rutas:
        return None
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    contenido = json.loads((RAIZ / cfg['islas']['aoi'][isla]).read_text())
    geom = shape(contenido['geometry'] if contenido['type'] == 'Feature' else contenido)
    exteriores = [Polygon(p.exterior) for p in (geom.geoms if geom.geom_type == 'MultiPolygon' else [geom])]
    conteos = np.zeros(9, dtype=np.int64)
    for ruta in rutas:
        with rasterio.open(ruta) as src:
            if src.count != 108 or src.res != (10.0, 10.0):
                raise ValueError(f'Producto de 10 m inesperado: {ruta}')
            geoms = [transform_geom('EPSG:4326', src.crs, mapping(p)) for p in exteriores]
            for fila in range(0, src.height, 512):
                for col in range(0, src.width, 512):
                    window = Window(col, fila, min(512, src.width-col), min(512, src.height-fila))
                    forma = (int(window.height), int(window.width))
                    tierra = geometry_mask(geoms, out_shape=forma, transform=window_transform(window, src.transform), invert=True)
                    if not tierra.any():
                        continue
                    anual = np.zeros((9, *forma), dtype='float32')
                    for mes in range(12):
                        mensual = src.read(indexes=list(range(mes*9+1, mes*9+10)), window=window, masked=True)
                        anual += mensual.filled(0)
                    moda = moda_anual(anual)
                    conteos += np.bincount(moda[tierra & (moda < 9)], minlength=9)
    return conteos


def agregar_resolucion_10m():
    ruta = RAIZ / 'results/metrics/auditoria_9c_resolucion.csv'
    tabla = pd.read_csv(ruta)
    for isla, anios in _protocolo().items():
        for anio in anios:
            print(f'resolucion 10m: {isla} {anio}', flush=True)
            conteos = votos_modales_10m(isla, anio)
            if conteos is None:
                continue
            for c, nombre in enumerate(_clases()):
                seleccion = (tabla.isla == isla) & (tabla.anio == anio) & (tabla.clase == nombre)
                tabla.loc[seleccion, 'modal_10m'] = conteos[c]
                tabla.loc[seleccion, 'motivo_10m'] = ''
                base = tabla.loc[seleccion, 'modal_30m'].iloc[0]
                tabla.loc[seleccion, 'razon_conteo_px'] = conteos[c] / base if base else np.nan
                tabla.loc[seleccion, 'razon_area_10m_30m'] = conteos[c] / (9 * base) if base else np.nan
            tabla.to_csv(ruta, index=False)


def generar_enfoque():
    from .dw_cubo import entropia_votos
    salida = RAIZ / 'results/metrics'
    embudo = pd.read_csv(salida / 'auditoria_9c_embudo.csv')
    embudo = embudo[~embudo.exploratorio]
    filas, cero = [], []
    for claves, grupo in embudo.groupby(['isla','anio','clase','grupo'], sort=False):
        n = grupo.n.to_numpy()
        if len(n) not in (6, 7): raise ValueError('Embudo incompleto')
        perdidas = n[:-1] - n[1:]
        orden = np.argsort(perdidas)[::-1]
        margen = (perdidas[orden[0]] - perdidas[orden[1]]) / n[0] if n[0] else 0
        filas.append(dict(zip(('isla','anio','clase','grupo'), claves), etapa_dominante=grupo.etapa.iloc[orden[0]+1] if margen > .1 else 'not attributable to one cause',
                          diferencia_del_total_inicial=margen, rotulo='agreement with Dynamic World'))
    pd.DataFrame(filas).to_csv(salida / 'auditoria_9c_atribucion.csv', index=False)
    for isla, anios in _protocolo().items():
        for anio in anios:
            with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo, np.load(RAIZ / f'data/processed/dw_limpio/{isla}_{anio}.npz') as limpio:
                tierra = cubo['tierra'].astype(bool)
                modal = moda_anual(cubo['conteos'])
                h = entropia_votos(cubo['conteos'])
                m = tierra & (modal == 6)
                final = tierra & (limpio['etiquetas9'] == 6)
                retenido = limpio['retenido'].astype(bool)
                cero.append(dict(isla=isla, anio=anio, denominador_tierra=int(tierra.sum()), built_modal=int(m.sum()),
                                 built_h_cero=int((m & (h == 0)).sum()), fraccion_h_cero=float((m & (h == 0)).sum()/m.sum()) if m.any() else np.nan,
                                 retenido_moda_original=int((m & retenido).sum()), retenido_etiqueta_final=int((final & retenido).sum()),
                                 interseccion=int((m & final & retenido).sum()), rotulo='agreement with Dynamic World'))
    pd.DataFrame(cero).to_csv(salida / 'auditoria_9c_built_entropia.csv', index=False)


def corregir_embudo():
    """Reproduce the joint RNG sampling and update audit-only funnel tables."""
    import json
    from .dw_cubo import entropia_votos, f_valid
    from .dw_datos import cargar_isla
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    anios = etapa['anios']['entrenamiento']
    muestra = _muestra_estudiante()
    con_tope = np.bincount(muestra['y9'][muestra['retenido']], minlength=9)
    esperado = json.loads((RAIZ / 'results/metrics/dw_student_limpio_sce_0_9c.json').read_text())['conteos_clase']
    if not np.array_equal(con_tope, esperado):
        raise ValueError(f'Soporte del estudiante no coincide: {con_tope.tolist()} != {esperado}')
    sin_tope = np.zeros(9, dtype='int64')
    for anio in anios:
        datos = cargar_isla('san_cristobal', [anio], 'entrenamiento')
        sin_tope += np.bincount(datos['y9'][datos['retenido']], minlength=9)
    salida = RAIZ / 'results/metrics'
    pd.DataFrame({'clase': _clases(), 'n_retenido_sin_tope': sin_tope, 'n_con_tope': con_tope,
                  'fraccion_perdida_por_tope': np.divide(sin_tope-con_tope, sin_tope, out=np.full(9, np.nan), where=sin_tope>0),
                  'rotulo': 'agreement with Dynamic World'}).to_csv(salida / 'auditoria_9c_embudo_estudiante.csv', index=False)
    ruta = salida / 'auditoria_9c_embudo.csv'
    tabla = pd.read_csv(ruta)
    tabla = tabla[tabla.etapa != 'muestreo_px_por_anio'].copy()
    nuevas = []
    umbrales = json.loads((salida / 'dw_umbrales_entrenamiento.json').read_text())['umbrales']
    for anio in anios:
        sel = muestra['anio'] == anio
        filas, cols = muestra['fila'][sel], muestra['columna'][sel]
        with np.load(RAIZ / f'data/processed/dw_cubo/san_cristobal_{anio}.npz') as cubo, np.load(RAIZ / f'data/processed/dw_limpio/san_cristobal_{anio}.npz') as limpio:
            original = moda_anual(cubo['conteos'])[filas, cols]
            entropia = entropia_votos(cubo['conteos'])[filas, cols]
            validez = f_valid(cubo['meses_validos'])[filas, cols]
            limpio9 = limpio['etiquetas9'][filas, cols]
            for c in (0, 4, 6, 7):
                nombre = _clases()[c]
                for tau in sorted(set([cfg['tau_principal']] + yaml.safe_load((RAIZ / 'configs/auditoria_9c.yaml').read_text())['tau'])):
                    for estricto in (True, False):
                        idx = ((tabla.isla == 'san_cristobal') & (tabla.anio == anio) & (tabla.clase == nombre) &
                               (tabla.grupo == 'entrenamiento') & (tabla.tau == tau) & (tabla.umbral_estricto == estricto))
                        previo = tabla.loc[idx & (tabla.etapa == 'reglas_fisicas'), 'n'].iloc[0]
                        filtro_h = entropia < umbrales[str(c)] if estricto else entropia <= umbrales[str(c)]
                        n = int(((original == c) & (limpio9 == c) & (validez >= tau) & filtro_h).sum())
                        registro = tabla.loc[idx & (tabla.etapa == 'estudiante_entrenamiento')].iloc[0].copy()
                        registro['etapa'], registro['n'] = 'muestreo_px_por_anio', n
                        registro['fraccion_del_anterior'] = n/previo if previo else np.nan
                        nuevas.append(registro)
                        tabla.loc[idx & (tabla.etapa == 'estudiante_entrenamiento'), ['n', 'fraccion_del_anterior']] = [n, 1.0 if n else np.nan]
    tabla = pd.concat([tabla, pd.DataFrame(nuevas)], ignore_index=True)
    orden = ['moda_30m', 'tau', 'bloques_grupo', 'entropia', 'reglas_fisicas', 'muestreo_px_por_anio', 'estudiante_entrenamiento']
    tabla['orden_etapa'] = tabla.etapa.map({n:i for i,n in enumerate(orden)})
    tabla.sort_values(['isla', 'anio', 'clase', 'grupo', 'tau', 'umbral_estricto', 'orden_etapa']).drop(columns='orden_etapa').to_csv(ruta, index=False)
    return con_tope


def corregir_salidas_secundarias():
    salida = RAIZ / 'results/metrics'
    ruta = salida / 'auditoria_9c_resolucion.csv'
    tabla = pd.read_csv(ruta).rename(columns={'razon_modal_10m_30m':'razon_conteo_px'})
    tabla['razon_area_10m_30m'] = tabla['razon_conteo_px'] / 9
    tabla.to_csv(ruta, index=False)
    ruta = salida / 'auditoria_9c_comparacion_poblaciones.csv'
    tabla = pd.read_csv(ruta).drop(columns=['f1_macro_previo_referencia'], errors='ignore')
    tabla.to_csv(ruta, index=False)
    for isla in _protocolo():
        for nombre in ('limpio_vs_crudo', 'estudiante_vs_limpio', 'estudiante_vs_crudo'):
            ruta = salida / f'auditoria_9c_metricas_{isla}_{nombre}.csv'
            tabla = pd.read_csv(ruta)
            tabla['sesgo_retenidos'] = 'evaluated only on retained pixels (low entropy, high temporal coverage); optimistic' if nombre == 'estudiante_vs_limpio' else ''
            tabla['n_retenido'] = tabla.groupby('semilla').soporte_ref.transform('max') if nombre == 'estudiante_vs_limpio' else np.nan
            tabla.to_csv(ruta, index=False)
    control_fernandina().to_csv(salida / 'auditoria_9c_control_fernandina.csv', index=False)
    marcos, componentes = [], []
    cfg = yaml.safe_load((RAIZ / 'configs/auditoria_9c.yaml').read_text())
    for isla in _protocolo():
        print(f'asentamientos: {isla}', flush=True)
        etiquetas, ids, conteos, _, resolucion = componentes_asentamientos(isla)
        for orden, id_componente in enumerate(ids[:3], 1):
            componentes.append(dict(isla=isla, orden=orden, id_componente=id_componente, n_pixeles=int(conteos[id_componente]),
                                    area_km2=float(conteos[id_componente]*resolucion**2/1e6),
                                    rotulo='agreement with Dynamic World'))
        marco = marco_de_muestreo(isla)
        for d in cfg['semiancho_ic']:
            parte = marco.copy(); parte['semiancho'] = d; parte['n_requerido'] = tamano_muestra(d, confianza=cfg['confianza']); marcos.append(parte)
    pd.DataFrame(componentes).to_csv(salida / 'auditoria_9c_asentamientos.csv', index=False)
    pd.concat(marcos, ignore_index=True).to_csv(salida / 'auditoria_9c_diseno_muestreo.csv', index=False)
