"""Estimación estratificada para muestras aleatorias simples por estrato.

La selección con distancia mínima de validacion_muestreo no satisface esta
hipótesis; no usar estos intervalos como inferencia válida para esa muestra.
"""
import numpy as np
import pandas as pd


def validar_etiquetas(maestra, etiquetas):
    obligatorias = {'point_id', 'clase_real', 'fuente_vhr'}
    if not obligatorias.issubset(etiquetas.columns):
        raise ValueError('Faltan columnas obligatorias en las etiquetas')
    if maestra.point_id.duplicated().any() or etiquetas.point_id.duplicated().any():
        raise ValueError('Hay identificadores duplicados')
    if set(maestra.point_id) != set(etiquetas.point_id):
        raise ValueError('Los identificadores no coinciden con la tabla maestra')
    valores = etiquetas.clase_real.replace(r'^\s*$', np.nan, regex=True)
    clases = pd.to_numeric(valores, errors='coerce')
    if (valores.notna() & ~clases.isin([1, 2, 3, 4])).any():
        raise ValueError('clase_real debe ser 1, 2, 3 o 4')
    sin_fuente = etiquetas.fuente_vhr.isna() | etiquetas.fuente_vhr.astype(str).str.strip().eq('')
    if (clases.notna() & sin_fuente).any():
        raise ValueError('fuente_vhr es obligatoria para los puntos etiquetados')
    resultado = maestra.merge(etiquetas[list(obligatorias)], on='point_id', validate='one_to_one')
    resultado['clase_real'] = pd.to_numeric(resultado.clase_real.replace(r'^\s*$', np.nan, regex=True)).astype('Int64')
    return resultado


def estimar_srs(datos, columna_mapa):
    """Matriz de áreas e IC analíticos bajo muestreo aleatorio simple estratificado."""
    if columna_mapa not in ('clase_dw', 'clase_modelo'):
        raise ValueError('Mapa desconocido')
    grupos = list(datos.groupby('estrato', sort=True))
    if not grupos:
        raise ValueError('No hay estratos muestreados')
    areas = {}
    for nombre, grupo in grupos:
        if grupo.N_h.nunique() != 1 or grupo.W_h.nunique() != 1:
            raise ValueError(f'Pesos inconsistentes en {nombre}')
        areas[nombre] = float(grupo.W_h.iloc[0])
    total = sum(areas.values())
    if total <= 0:
        raise ValueError('Área total inválida')
    usados = [(nombre, grupo[grupo.clase_real.isin([1, 2, 3])]) for nombre, grupo in grupos]
    for nombre, grupo in usados:
        if len(grupo) < 2:
            raise ValueError(f'Estrato {nombre}: {len(grupo)} puntos válidos; faltan {2-len(grupo)} para el mínimo de 2')
        if len(grupo) > grupo.N_h.iloc[0]:
            raise ValueError(f'Estrato {nombre} con n_h inválido')
    def razon(fn_y, fn_x):
        Y = X = 0.0
        elementos = []
        for nombre, grupo in usados:
            peso = areas[nombre] / total
            y, x = fn_y(grupo).astype(float), fn_x(grupo).astype(float)
            Y += peso * np.mean(y)
            X += peso * np.mean(x)
            elementos.append((peso, grupo, y, x))
        if X == 0:
            return {'estimacion': None, 'ic95': None}
        valor = Y / X
        var = 0.0
        for peso, grupo, y, x in elementos:
            n = len(grupo)
            residuo = y - valor * x
            var += peso**2 * (1 - n / grupo.N_h.iloc[0]) * np.var(residuo, ddof=1) / n
        delta = 1.96 * np.sqrt(max(0.0, var)) / X
        return {'estimacion': float(valor), 'ic95': [float(max(0, valor-delta)), float(min(1, valor+delta))]}
    matriz = np.zeros((3, 3))
    conteos = np.zeros((3, 3), dtype=int)
    for nombre, grupo in usados:
        for i in range(1, 4):
            for j in range(1, 4):
                n = ((grupo[columna_mapa] == i) & (grupo.clase_real == j)).sum()
                conteos[i-1, j-1] += n
                matriz[i-1, j-1] += areas[nombre] / total * n / len(grupo)
    resultado = {'matriz_area': matriz.tolist(), 'matriz_conteos': conteos.tolist(),
                 'indeterminados': {nombre: int((grupo.clase_real == 4).sum()) for nombre, grupo in grupos}}
    unos = lambda g: np.ones(len(g))
    resultado['OA'] = razon(lambda g: (g[columna_mapa] == g.clase_real).to_numpy(), unos)
    for clase in range(1, 4):
        y = lambda g, c=clase: ((g[columna_mapa] == c) & (g.clase_real == c)).to_numpy()
        resultado[f'UA_{clase}'] = razon(y, lambda g, c=clase: (g[columna_mapa] == c).to_numpy())
        resultado[f'PA_{clase}'] = razon(y, lambda g, c=clase: (g.clase_real == c).to_numpy())
        resultado[f'area_referencia_{clase}'] = razon(lambda g, c=clase: (g.clase_real == c).to_numpy(), unos)
    return resultado


def bootstrap_estratificado(datos, columna_mapa, replicas, semilla):
    """Bootstrap por estrato; contraste aproximado bajo separación espacial."""
    rng = np.random.default_rng(semilla)
    grupos = list(datos.groupby('estrato', sort=True))
    total = sum(float(g.W_h.iloc[0]) for _, g in grupos)
    matrices = np.zeros((replicas, 3, 3))
    for nombre, grupo in grupos:
        peso = float(grupo.W_h.iloc[0]) / total
        g = grupo[grupo.clase_real.isin([1, 2, 3])]
        if len(g) < 2:
            raise ValueError(f'Estrato {nombre} con n_h insuficiente')
        indices = rng.integers(0, len(g), size=(replicas, len(g)))
        mapa = g[columna_mapa].to_numpy()[indices]
        ref = g.clase_real.to_numpy()[indices]
        for i in range(1, 4):
            for j in range(1, 4):
                matrices[:, i-1, j-1] += peso * np.mean((mapa == i) & (ref == j), axis=1)
    diagonal = matrices[:, range(3), range(3)]
    valores = {'OA': diagonal.sum(axis=1)}
    for i in range(3):
        with np.errstate(divide='ignore', invalid='ignore'):
            valores[f'UA_{i+1}'] = diagonal[:, i] / matrices[:, i, :].sum(axis=1)
            valores[f'PA_{i+1}'] = diagonal[:, i] / matrices[:, :, i].sum(axis=1)
        valores[f'area_referencia_{i+1}'] = matrices[:, :, i].sum(axis=1)
    return {k: (np.nanquantile(v, [.025, .975]).tolist() if np.isfinite(v).any() else None) for k, v in valores.items()}


def _leer_etiquetas(ruta):
    from pathlib import Path
    ruta = Path(ruta)
    if ruta.suffix.lower() == '.csv':
        return pd.read_csv(ruta)
    if ruta.suffix.lower() in ('.gpkg', '.geojson'):
        import geopandas as gpd
        return pd.DataFrame(gpd.read_file(ruta).drop(columns='geometry'))
    raise ValueError('Formato de etiquetas no admitido')


def analisis_fisico(datos):
    """Pendiente del DEM de 30 m y reflectancia Landsat; Wilson y Mann–Whitney."""
    from scipy.stats import mannwhitneyu
    datos = datos[datos.clase_real.notna()]
    grupos = {'E1': datos[datos.estrato == 'E1'], 'E2': datos[datos.estrato == 'E2'], 'E4a': datos[datos.estrato == 'E4a'],
              'water_reference': datos[datos.clase_real == 3], 'rock_reference': datos[datos.clase_real == 1]}
    for clase in (1, 2, 3, 4):
        grupos[f'E1_reference_{clase}'] = datos[(datos.estrato == 'E1') & (datos.clase_real == clase)]
    filas = []
    for nombre, grupo in grupos.items():
        pendiente = grupo.pendiente.dropna().to_numpy()
        fila = {'grupo': nombre, 'n': len(pendiente), 'pendiente_mediana': np.median(pendiente) if len(pendiente) else np.nan,
                'pendiente_q25': np.quantile(pendiente, .25) if len(pendiente) else np.nan,
                'pendiente_q75': np.quantile(pendiente, .75) if len(pendiente) else np.nan}
        for umbral in (5, 15):
            n = len(pendiente)
            if n:
                p = np.mean(pendiente > umbral)
                z = 1.96
                centro = (p + z*z/(2*n))/(1 + z*z/n)
                margen = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
                fila.update({f'fraccion_mayor_{umbral}': p, f'ic_inferior_{umbral}': max(0, centro-margen), f'ic_superior_{umbral}': min(1, centro+margen)})
        for columna in grupo.columns:
            if columna == 'elevacion' or columna.startswith(('calida_', 'garua_')):
                valores = grupo[columna].dropna()
                for nombre_est, valor in (('mean', valores.mean()), ('median', valores.median()), ('q25', valores.quantile(.25)), ('q75', valores.quantile(.75))):
                    fila[f'{nombre_est}_{columna}'] = valor
        for temporada in ('calida', 'garua'):
            verde, swir = f'{temporada}_green', f'{temporada}_swir1'
            if verde in grupo and swir in grupo:
                denominador = grupo[verde] + grupo[swir]
                mndwi = ((grupo[verde] - grupo[swir]) / denominador.replace(0, np.nan)).dropna()
                fila[f'median_{temporada}_mndwi'] = mndwi.median()
        filas.append(fila)
    pruebas = {}
    e1 = grupos['E1'].pendiente.dropna()
    for nombre in ('water_reference', 'rock_reference', 'E4a'):
        otro_grupo = grupos[nombre]
        if nombre != 'E4a':
            otro_grupo = otro_grupo[otro_grupo.estrato != 'E1']
        otro = otro_grupo.pendiente.dropna()
        pruebas[nombre] = float(mannwhitneyu(e1, otro, alternative='two-sided').pvalue) if len(e1) and len(otro) else None
    return pd.DataFrame(filas), pruebas


def avance_etiquetado(datos):
    """Progress includes indeterminate labels as labeled, but not as valid."""
    return datos.groupby('estrato', sort=True).clase_real.agg(
        labeled=lambda x: int(x.notna().sum()), unlabeled=lambda x: int(x.isna().sum()),
        indeterminate=lambda x: int(x.eq(4).sum()))


def composicion_referencia(datos):
    filas = []
    for estrato in ('E1', 'E4a'):
        grupo = datos.loc[(datos.estrato == estrato) & datos.clase_real.notna(), 'clase_real']
        n = len(grupo)
        for clase, nombre in enumerate(('Rock/lava', 'Vegetation', 'Water', 'Indeterminate'), 1):
            k = int(grupo.eq(clase).sum())
            if n:
                p, z = k / n, 1.96
                centro = (p + z*z/(2*n))/(1 + z*z/n)
                margen = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
                lo, hi = max(0., centro-margen), min(1., centro+margen)
            else:
                p = lo = hi = np.nan
            filas.append(dict(stratum=estrato, reference=nombre, count=k, labeled=n,
                              percent=100*p, wilson_lower_percent=100*lo, wilson_upper_percent=100*hi))
    return pd.DataFrame(filas)


def guardar_revision(isla, datos):
    """Persist progress and reference composition even before estimation is possible."""
    from .dw_cubo import RAIZ
    destino = RAIZ / 'results/metrics'
    destino.mkdir(parents=True, exist_ok=True)
    avance_etiquetado(datos).to_csv(destino / f'validacion_avance_{isla}.csv')
    composicion_referencia(datos).to_csv(destino / f'validacion_composicion_{isla}.csv', index=False)


def tabla_metricas(resultados):
    filas = []
    for mapa, metricas in resultados['mapas'].items():
        for clave in ['OA'] + [f'{m}_{i}' for m in ('UA', 'PA') for i in (1, 2, 3)]:
            valor = metricas[clave]
            filas.append(dict(map=mapa.upper(), metric=clave, estimate=valor['estimacion'],
                              srs_95=valor['ic95'], bootstrap_95=valor['ic_bootstrap'],
                              water=clave in ('UA_3', 'PA_3')))
    return pd.DataFrame(filas)


def agregar_clases_modelo(datos):
    """Convierte códigos DW 0..8 en las tres clases de validación manual."""
    from .dw_cubo import a_tres_clases
    from .dw_mensual import _clases
    valores = datos['clase_modelo'].to_numpy()
    if not np.isin(valores, np.arange(len(_clases()))).all():
        raise ValueError('Códigos DW inválidos para la validación manual')
    convertido = datos.copy()
    convertido['clase_modelo'] = a_tres_clases(valores)
    return convertido


def evaluar_isla(isla, ruta_etiquetas, *, modelo_nueve_clases=False):
    """Evalúa etiquetas y guarda resultados; IC SRS son aproximados por distancia mínima."""
    import json
    import yaml
    from .dw_cubo import RAIZ
    from .validacion_graficas import figuras_evaluacion
    base = RAIZ / 'data/reference/validacion'
    maestra = pd.read_csv(base / f'tabla_maestra_{isla}.csv')
    meta = json.loads((base / f'muestreo_{isla}.json').read_text())
    datos = validar_etiquetas(maestra, _leer_etiquetas(ruta_etiquetas))
    if modelo_nueve_clases:
        ruta9 = base / f'tabla_modelo9_{isla}.csv'
        if not ruta9.exists():
            raise FileNotFoundError(f'Falta tabla_modelo9: {ruta9}')
        tabla9 = pd.read_csv(ruta9)
        if tabla9.point_id.duplicated().any() or set(tabla9.point_id) != set(datos.point_id):
            raise ValueError('Identificadores de tabla_modelo9 no coinciden con la tabla maestra')
        datos = datos.rename(columns={'clase_modelo': 'clase_modelo_v2'})
        datos = datos.merge(tabla9, on='point_id', validate='one_to_one')
        from .dw_cubo import a_tres_clases
        for mapa in ('modelo', 'dw'):
            valores = datos[f'clase_{mapa}9'].to_numpy()
            if not np.isin(valores, np.arange(9)).all():
                raise ValueError(f'Códigos de {mapa} inválidos en tabla_modelo9')
            datos[f'clase_{mapa}'] = a_tres_clases(valores)
        meta9 = json.loads((base / f'muestreo_{isla}_9c.json').read_text())
    for estrato, info in meta['estratos'].items():
        if info['N_h'] and (datos.estrato == estrato).sum() < 2:
            raise ValueError(f'Estrato {estrato} con menos de dos puntos; no se puede estimar')
    cfg = yaml.safe_load((RAIZ / 'configs/validacion_puntos.yaml').read_text())
    progreso = avance_etiquetado(datos)
    resultados = {'isla': isla, 'etiquetado_parcial': bool(datos.clase_real.isna().any()),
                  'avance': progreso.to_dict(orient='index'), 'ic_aproximado_por_distancia_minima': True,
                  'nota': 'IC SRS y bootstrap aproximados: la distancia mínima altera el diseño; clase 4 excluida.',
                  'fuente_pendiente': 'DEM 30 m', 'mapas': {}}
    if modelo_nueve_clases:
        resultados['nota'] += ' Mismos puntos y estratos definidos con v2; los pesos W_h no cambian.'
    for mapa, col in (('modelo', 'clase_modelo'), ('dw', 'clase_dw')):
        est = estimar_srs(datos, col)
        boot = bootstrap_estratificado(datos, col, cfg['bootstrap_replicas'], cfg['semilla'])
        for clave, ic in boot.items():
            est[clave]['ic_bootstrap'] = ic
        area = sum(v['area_m2'] for v in meta['estratos'].values())
        est['area_total_m2'] = area
        conteos_mapa = np.asarray((meta9 if modelo_nueve_clases else meta)['area_mapeada_pixeles'][mapa], dtype=float)
        if modelo_nueve_clases:
            from .dw_cubo import a_tres_clases
            from .dw_mensual import _clases
            if len(conteos_mapa) != len(_clases()):
                raise ValueError('Área mapeada del modelo no contiene las nueve clases')
            destinos = a_tres_clases(np.arange(len(_clases())))
            conteos_mapa = np.array([conteos_mapa[destinos == clase].sum() for clase in (1, 2, 3)])
        est['area_mapeada_proporcion'] = (conteos_mapa / conteos_mapa.sum()).tolist()
        for clase in (1, 2, 3):
            p = est[f'area_referencia_{clase}']
            p['area_m2'] = p['estimacion'] * area
            p['ic95_area_m2'] = [v * area for v in p['ic95']]
        cotas = []
        for acierto in (False, True):
            valor = 0
            for estrato, grupo in datos.groupby('estrato'):
                grupo = grupo[grupo.clase_real.notna()]
                y = (grupo[col] == grupo.clase_real).to_numpy(dtype=bool).copy()
                y[grupo.clase_real.to_numpy() == 4] = acierto
                valor += meta['estratos'][estrato]['area_m2'] / area * y.mean()
            cotas.append(float(valor))
        est['OA_sensibilidad_indeterminados'] = cotas
        resultados['mapas'][mapa] = est
    resultados['agua_dw_referencia_agua'] = resultados['mapas']['dw']['UA_3']
    fisica, pruebas = analisis_fisico(datos)
    resultados['mann_whitney_p'] = pruebas
    resultados['mann_whitney_nota'] = 'Comparaciones con E1: las clases de referencia excluyen E1 para evitar muestras superpuestas; interpretación descriptiva.'
    destino = RAIZ / 'results/metrics'
    destino.mkdir(parents=True, exist_ok=True)
    sufijo = '_9c' if modelo_nueve_clases else ''
    (destino / f'validacion_{isla}{sufijo}.json').write_text(json.dumps(resultados, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    fisica.to_csv(destino / f'validacion_fisica_{isla}{sufijo}.csv', index=False)
    if not modelo_nueve_clases:
        guardar_revision(isla, datos)
    tabla_metricas(resultados).to_csv(destino / f'validacion_metricas_{isla}{sufijo}.csv', index=False)
    if modelo_nueve_clases:
        filas = []
        for mapa in ('modelo', 'dw'):
            for estrato in ['todos'] + sorted(datos.estrato.unique().tolist()):
                grupo = datos if estrato == 'todos' else datos[datos.estrato == estrato]
                for clase in range(9):
                    cuenta = {'mapa': mapa, 'estrato': estrato, 'clase9': clase}
                    cuenta.update({f'referencia_{ref}': int(((grupo[f'clase_{mapa}9'] == clase) & (grupo.clase_real == ref)).sum()) for ref in (1, 2, 3, 4)})
                    cuenta['roca_modelo_v2_vegetacion'] = int(((grupo[f'clase_{mapa}9'] == clase) & (grupo.clase_modelo_v2 == 2) & (grupo.clase_real == 1)).sum())
                    filas.append(cuenta)
        pd.DataFrame(filas).to_csv(destino / f'validacion_modelo9_vs_ref_{isla}.csv', index=False)
    else:
        figuras_evaluacion(isla, datos, resultados)
    return resultados
