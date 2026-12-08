"""Reglas locales del piloto de viabilidad de Dynamic World.

Las clases originales van de 0 a 8; -1 representa un píxel sin dato.
Las macroclases son suelo/roca=1, vegetación=2 y agua=3; 0 es excluido.
"""

from datetime import date, timedelta

import numpy as np


def mapear_clases(clases):
    clases = np.asarray(clases)
    if np.any((clases < -1) | (clases > 8)):
        raise ValueError('Clase Dynamic World fuera del rango -1 a 8.')
    mapa = np.array([3, 2, 2, 2, 2, 2, 0, 1, 0])
    return np.where(clases == -1, -1, mapa[np.maximum(clases, 0)])


def mapear_leyenda_cuatro(clases):
    clases = np.asarray(clases)
    if np.any((clases < -1) | (clases > 8)):
        raise ValueError('Clase Dynamic World fuera del rango -1 a 8.')
    mapa = np.array([4, 2, 3, 3, 3, 3, 1, 1, 0])
    return np.where(clases == -1, -1, mapa[np.maximum(clases, 0)])


def mayoria_temporada(etiquetas, probabilidades, umbral, minimo=3):
    etiquetas = np.asarray(etiquetas)
    probabilidades = np.asarray(probabilidades)
    if etiquetas.shape != probabilidades.shape or etiquetas.ndim < 2:
        raise ValueError('Las etiquetas y probabilidades deben compartir dimensiones.')
    validas = (probabilidades >= umbral) & (etiquetas >= 0) & (etiquetas <= 8)
    conteos = validas.sum(axis=0)
    frecuencias = np.stack([((etiquetas == clase) & validas).sum(axis=0) for clase in range(9)])
    clases = np.where(conteos >= minimo, frecuencias.argmax(axis=0), -1)
    return clases, conteos


def reducir_30m(clases, minimo=5):
    clases = np.asarray(clases)
    if clases.ndim != 2 or clases.shape[0] % 3 or clases.shape[1] % 3:
        raise ValueError('La rejilla debe tener dimensiones múltiplos de tres.')
    if np.any((clases < -1) | (clases > 8)):
        raise ValueError('Clase fuera del rango -1 a 8.')
    bloques = clases.reshape(clases.shape[0] // 3, 3, clases.shape[1] // 3, 3)
    frecuencias = np.stack([(bloques == clase).sum(axis=(1, 3)) for clase in range(9)])
    return np.where((bloques >= 0).sum(axis=(1, 3)) >= minimo, frecuencias.argmax(axis=0), -1)


def mascara_ventana(fechas, anio, inicio, fin):
    """Selecciona fechas dentro de la temporada, con extremos inclusivos."""
    comienzo = date.fromisoformat(f'{anio}-{inicio}')
    cierre = date.fromisoformat(f'{anio}-{fin}')
    return np.array([comienzo <= date.fromisoformat(str(fecha)[:10]) <= cierre
                     for fecha in fechas], dtype=bool)


def mndwi_agua(verde, swir1):
    """Referencia auxiliar: MNDWI > 0, con valores no válidos excluidos."""
    verde, swir1 = np.broadcast_arrays(np.asarray(verde, dtype=float),
                                       np.asarray(swir1, dtype=float))
    denominador = verde + swir1
    indice = np.full(verde.shape, np.nan)
    np.divide(verde - swir1, denominador, out=indice, where=denominador != 0)
    return indice > 0


def filtrar_temporada(coleccion, anio, inicio, fin):
    """Aplica a Earth Engine el intervalo de temporada con fin exclusivo."""
    comienzo = date.fromisoformat(f'{anio}-{inicio}')
    cierre = date.fromisoformat(f'{anio}-{fin}') + timedelta(days=1)
    return coleccion.filterDate(comienzo.isoformat(), cierre.isoformat())


def seleccionar_bloques(bloques, n=5):
    """Selecciona bloques de entrenamiento sin reemplazo, o todos si n es None."""
    entrenamiento = bloques.loc[bloques['grupo'] == 'entrenamiento']
    if n is None:
        return entrenamiento.copy()
    indices = np.random.default_rng(0).choice(len(entrenamiento), n, replace=False)
    return entrenamiento.iloc[indices].copy()


def resumir_bloque(dw, esri, agua, interior):
    macro = mapear_clases(dw)
    valido = interior & (macro > 0)
    comparable_esri = valido & (esri > 0)
    comparable_agua = valido & (agua >= 0)
    resultado = {nombre: int((interior & (macro == clase)).sum())
                 for clase, nombre in ((1, 'suelo_roca'), (2, 'vegetacion'), (3, 'agua'))}
    resultado.update({
        'excluido_built': int((interior & (dw == 6)).sum()),
        'excluido_snow_ice': int((interior & (dw == 8)).sum()),
        'sin_dato': int((interior & (dw == -1)).sum()),
        'pixeles_aoi': int(interior.sum()),
        'comparables_esri': int(comparable_esri.sum()),
        'acuerdos_esri': int((comparable_esri & (macro == esri)).sum()),
        'comparables_mndwi': int(comparable_agua.sum()),
        'acuerdos_mndwi': int((comparable_agua & ((macro == 3) == (agua == 1))).sum()),
    })
    total = resultado['pixeles_aoi']
    for nombre in ('suelo_roca', 'vegetacion', 'agua'):
        resultado[f'cobertura_{nombre}'] = resultado[nombre] / total if total else None
    resultado['fraccion_excluida'] = (resultado['excluido_built'] + resultado['excluido_snow_ice']) / total if total else None
    for referencia in ('esri', 'mndwi'):
        n = resultado[f'comparables_{referencia}']
        resultado[f'concordancia_{referencia}'] = resultado[f'acuerdos_{referencia}'] / n if n else None
    return resultado


def procesar_escenas(etiquetas, probabilidades, esri, agua, interior):
    filas = []
    for umbral in (0.5, 0.6, 0.8):
        if len(etiquetas):
            clases, _ = mayoria_temporada(etiquetas, probabilidades, umbral)
            reducido = reducir_30m(clases)
        else:
            reducido = np.full(interior.shape, -1)
        filas.append({'umbral': umbral, **resumir_bloque(reducido, esri, agua, interior)})
    return filas


def guardar_resultados(filas, raiz, carpeta='results/dw_piloto', prefijo='dw_piloto'):
    import json
    from pathlib import Path
    import pandas as pd
    import matplotlib.pyplot as plt

    raiz = Path(raiz)
    salida = raiz / carpeta
    figuras = raiz / 'results/figures'
    salida.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)
    datos = pd.DataFrame(filas)
    datos.to_csv(salida / 'resultados.csv', index=False)
    (salida / 'resultados.json').write_text(json.dumps(filas, indent=2, ensure_ascii=False), encoding='utf-8')
    datos['cobertura'] = (datos.suelo_roca + datos.vegetacion + datos.agua) / datos.pixeles_aoi.replace(0, np.nan)
    datos['concordancia_mndwi'] = datos.acuerdos_mndwi / datos.comparables_mndwi.replace(0, np.nan)
    for columna, nombre, titulo in [('cobertura', 'cobertura', 'Cobertura por umbral y temporada'),
                                    ('concordancia_mndwi', 'mndwi', 'Concordancia con MNDWI')]:
        fig, ax = plt.subplots()
        datos.groupby(['temporada', 'umbral'])[columna].mean().unstack(0).plot.bar(ax=ax)
        ax.set(title=titulo, ylabel='Fracción', ylim=(0, 1))
        fig.tight_layout()
        fig.savefig(figuras / f'{prefijo}_{nombre}.png', dpi=150)
        plt.close(fig)
    agrupado = datos.groupby(['bloque_x', 'bloque_y'])[['suelo_roca', 'vegetacion', 'agua']].sum()
    fig, ax = plt.subplots()
    agrupado.plot.bar(stacked=True, ax=ax)
    ax.set(title='Distribución de clases por bloque', ylabel='Píxeles acumulados')
    fig.tight_layout()
    fig.savefig(figuras / f'{prefijo}_clases.png', dpi=150)
    plt.close(fig)
    resumen = datos.to_string(index=False)
    (salida / 'resumen.md').write_text(
        '# Piloto Dynamic World\n\nConcordancias descriptivas, no precisión. '
        'MNDWI y Esri no son etiquetas independientes de referencia. '
        'Sin dato y escenas ausentes se conservan en la tabla.\n\n```\n' + resumen + '\n```\n',
        encoding='utf-8')


def procesar_modos(modos, esri, agua, interior):
    return [{'umbral': umbral, **resumir_bloque(reducir_30m(modo), esri, agua, interior)}
            for umbral, modo in zip((0.5, 0.6, 0.8), modos)]


def _descargar(imagen, crs, transformacion, lado):
    import requests
    from rasterio.io import MemoryFile
    url = imagen.getDownloadURL({'crs': crs, 'crs_transform': list(transformacion)[:6],
                                 'dimensions': [lado, lado], 'format': 'GEO_TIFF'})
    respuesta = requests.get(url, timeout=300)
    respuesta.raise_for_status()
    with MemoryFile(respuesta.content) as memoria, memoria.open() as raster:
        return raster.read()


def ejecutar(raiz, n_bloques=5, carpeta='results/dw_piloto', prefijo='dw_piloto'):
    import os
    from pathlib import Path
    import ee
    import pandas as pd
    import yaml
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from shapely.geometry import box, mapping
    from shapely.ops import transform as transformar
    from darwinet.exportar_gee import mascara_qa
    from darwinet.referencias import _leer_capa, _teselas, mapear_clases as mapear_esri
    from galapagos_fewshot.stage1b_registro import _aoi_proyectada

    raiz = Path(raiz)
    cfg = yaml.safe_load((raiz / 'configs/stage1b.yaml').read_text())
    referencia = yaml.safe_load((raiz / 'configs/base.yaml').read_text())['referencias']
    bloques = seleccionar_bloques(pd.read_csv(raiz / cfg['particiones']['archivos_congelados']['sc']), n=n_bloques)
    crs = cfg['islas']['crs']['san_cristobal']
    aoi = _aoi_proyectada(raiz / cfg['islas']['aoi']['san_cristobal'], crs)
    a_geografico = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform
    lado_m = cfg['particiones']['bloque_m']
    lado30 = lado_m // 30
    ee.Initialize(project=os.environ['EE_PROJECT'])
    filas = []
    for bloque in bloques.itertuples():
        izquierda, abajo = bloque.bloque_x * lado_m, bloque.bloque_y * lado_m
        arriba = abajo + lado_m
        geom = box(izquierda, abajo, izquierda + lado_m, arriba)
        area = aoi.intersection(geom)
        region = ee.Geometry(mapping(transformar(a_geografico, geom)))
        tr30, tr10 = from_origin(izquierda, arriba, 30, 30), from_origin(izquierda, arriba, 10, 10)
        interior = geometry_mask([mapping(area)], out_shape=(lado30, lado30), transform=tr30, invert=True)
        bbox = transformar(a_geografico, geom).bounds
        for anio in (2017, 2019):
            esri_cfg = dict(referencia, esri=dict(referencia['esri'], anio=anio))
            try:
                urls = _teselas(esri_cfg, bbox, nombres=('esri',))[0]
            except ValueError as error:
                if 'No se encontraron teselas para esri' not in str(error):
                    raise
                urls = []
            bruto = _leer_capa(urls, crs, tr30, (lado30, lado30))
            traduccion = {'suelo_roca': 1, 'vegetacion': 2, 'agua': 3, 'sin_dato': 0}
            esri = mapear_esri(bruto, {k: traduccion[v] for k, v in cfg['macroclases']['esri'].items()})
            for temporada, fechas in cfg['composicion']['temporadas'].items():
                dw = filtrar_temporada(ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(region), anio, **fechas)
                n_dw = dw.size().getInfo()
                modos = np.full((3, lado30 * 3, lado30 * 3), -1, dtype=int)
                if n_dw:
                    bandas = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops',
                              'shrub_and_scrub', 'built', 'bare', 'snow_and_ice']
                    imagenes = []
                    for umbral in (0.5, 0.6, 0.8):
                        def filtrar(imagen):
                            return imagen.select('label').updateMask(imagen.select(bandas).reduce(ee.Reducer.max()).gte(umbral))
                        validas = dw.map(filtrar)
                        imagenes.append(validas.mode().updateMask(validas.count().gte(3)).unmask(-1).rename('dw').toInt16())
                    modos = _descargar(ee.Image.cat(imagenes).rename(['u05', 'u06', 'u08']), crs, tr10, lado30 * 3)
                sensores = cfg['composicion']['sensores']
                landsat = ee.ImageCollection(sensores[0])
                for sensor in sensores[1:]:
                    landsat = landsat.merge(ee.ImageCollection(sensor))
                landsat = filtrar_temporada(landsat.filterBounds(region), anio, **fechas)
                n_landsat = landsat.size().getInfo()
                agua = np.full((lado30, lado30), -1, dtype=int)
                if n_landsat:
                    escala, bandas_agua = cfg['composicion']['escala'], cfg['agua']['mndwi']
                    def preparar(imagen):
                        mascara = mascara_qa(imagen.select('QA_PIXEL'), imagen.select('QA_RADSAT'))
                        return imagen.select([bandas_agua['verde'], bandas_agua['swir1']]).multiply(escala['multiplicador']).add(escala['desplazamiento']).updateMask(mascara)
                    compuesto = landsat.map(preparar).median()
                    verde, swir = compuesto.select(bandas_agua['verde']), compuesto.select(bandas_agua['swir1'])
                    indice = verde.subtract(swir).divide(verde.add(swir)).updateMask(verde.add(swir).neq(0))
                    agua = _descargar(indice.gt(cfg['agua']['umbral']).unmask(-1).toInt16(), crs, tr30, lado30)[0]
                for fila in procesar_modos(modos, esri, agua, interior):
                    filas.append(dict(bloque_x=int(bloque.bloque_x), bloque_y=int(bloque.bloque_y),
                                      anio=anio, temporada=temporada, escenas_dw=n_dw,
                                      escenas_landsat=n_landsat, **fila))
    guardar_resultados(filas, raiz, carpeta=carpeta, prefijo=prefijo)
    return filas


def main(argumentos=None):
    import argparse
    from pathlib import Path
    from dotenv import load_dotenv
    parser = argparse.ArgumentParser()
    parser.add_argument('--completo', action='store_true')
    opciones = parser.parse_args(argumentos)
    raiz = Path(__file__).resolve().parents[2]
    load_dotenv(raiz / '.env')
    if opciones.completo:
        carpeta = 'results/dw_piloto_completo'
        filas = ejecutar(raiz, n_bloques=None, carpeta=carpeta, prefijo='dw_piloto_completo')
    else:
        carpeta = 'results/dw_piloto'
        filas = ejecutar(raiz)
    print(f'Piloto guardado: {len(filas)} filas en {carpeta}/')


if __name__ == '__main__':
    main()
