"""Extracción por bloque de etiquetas Dynamic World y reflectancias Landsat."""

from pathlib import Path
import warnings

import numpy as np

from galapagos_fewshot.dynamic_world_piloto import (
    _descargar, filtrar_temporada, mapear_clases, mapear_leyenda_cuatro, mayoria_temporada,
    reducir_30m, seleccionar_bloques,
)


def etiquetas_modo(modo, leyenda=3):
    if leyenda not in (3, 4):
        raise ValueError('La leyenda debe ser 3 o 4.')
    reducido = reducir_30m(modo)
    if leyenda == 3:
        macro = mapear_clases(reducido)
        return np.where(macro == 0, -1, macro).astype(np.int8)
    return mapear_leyenda_cuatro(reducido).astype(np.int8)


def etiquetas_temporada(etiquetas, probabilidades, umbral=0.5, leyenda=3):
    modo, _ = mayoria_temporada(etiquetas, probabilidades, umbral)
    return etiquetas_modo(modo, leyenda=leyenda)


def mezclar_bandas(escenas):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        return np.nanmedian(np.asarray(escenas, dtype=np.float32), axis=0).astype(np.float32)


def guardar_bloque(carpeta, bloque_x, bloque_y, anio, temporadas, escenas_dw,
                   escenas_landsat, etiquetas, entradas, *, conteos=None, mar=None):
    carpeta = Path(carpeta) / str(anio)
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / f'bloque_{bloque_x}_{bloque_y}.npz'
    if conteos is not None and (mar is None or np.shape(mar) != np.shape(entradas)[-2:]):
        raise ValueError('La máscara de mar debe coincidir con la rejilla de entradas.')
    etiquetas_o_conteos = ({'etiquetas': np.asarray(etiquetas, dtype=np.int8)} if conteos is None
                           else {'conteos': np.asarray(conteos, dtype=np.uint8), 'mar': np.asarray(mar, dtype=bool)})
    np.savez_compressed(ruta, **etiquetas_o_conteos,
                        entradas=np.asarray(entradas, dtype=np.float32),
                        bloque_x=bloque_x, bloque_y=bloque_y, anio=anio,
                        temporadas=np.asarray(temporadas), escenas_dw=escenas_dw,
                        escenas_landsat=escenas_landsat)
    return ruta


def extraer(raiz, bloques, anios, carpeta, *, evaluacion=False, isla='san_cristobal', grupo=None, conteos=False, mascara='actual'):
    import os
    import ee
    import pandas as pd
    import yaml
    from pyproj import Transformer
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin
    from shapely.geometry import box, mapping
    from shapely.ops import transform as transformar
    from darwinet.exportar_gee import compuerta_b2, mascara_qa, mascara_qa_confianza
    from galapagos_fewshot.stage1b_registro import _aoi_proyectada

    raiz = Path(raiz)
    if mascara not in ('actual', 'confianza', 'confianza_b2'):
        raise ValueError('Máscara desconocida.')
    funcion_mascara = mascara_qa if mascara == 'actual' else mascara_qa_confianza
    if conteos and (Path(carpeta).resolve() == (raiz / 'data/interim/entrenamiento').resolve()
                    or (raiz / 'data/interim/entrenamiento').resolve() in Path(carpeta).resolve().parents):
        raise ValueError('Los conteos no pueden sobrescribir el entrenamiento existente.')
    cfg = yaml.safe_load((raiz / 'configs/stage1b.yaml').read_text())
    leyenda = cfg.get('referencia_dynamic_world', {}).get('leyenda', 3)
    if evaluacion:
        pares = {('san_cristobal', 'prueba'): ('sc', 'sc_prueba'),
                 ('isabela', 'evaluacion'): ('isabela', 'isabela_evaluacion')}
        if (isla, grupo) not in pares:
            raise ValueError('Isla o grupo no autorizado para evaluación.')
        particion, evaluacion_cfg = pares[isla, grupo]
    else:
        if isla != 'san_cristobal' or grupo not in (None, 'entrenamiento', 'validacion'):
            raise ValueError('Isla o grupo no autorizado para entrenamiento.')
        particion = 'sc'
    congelados = pd.read_csv(raiz / cfg['particiones']['archivos_congelados'][particion])
    seleccion = congelados.grupo == grupo if evaluacion else congelados.grupo != 'prueba'
    permitidos = set(map(tuple, congelados.loc[seleccion, ['bloque_x', 'bloque_y']].to_numpy()))
    if isinstance(bloques, pd.DataFrame):
        bloques = list(bloques[['bloque_x', 'bloque_y']].itertuples(index=False, name=None))
    else:
        bloques = [tuple(bloque) for bloque in bloques]
    anios = list(anios)
    if not set(bloques) <= permitidos:
        raise ValueError('Bloques no autorizados: solo entrenamiento y validación de San Cristóbal.')
    if (evaluacion and (not anios or not set(anios) <= set(cfg['evaluacion'][evaluacion_cfg]['anios']))) or (
        not evaluacion and set(anios) & {2021, 2024, 2025}
    ):
        raise ValueError('Año excluido o reservado para el punto de control.')

    crs = cfg['islas']['crs'][isla]
    aoi = _aoi_proyectada(raiz / cfg['islas']['aoi'][isla], crs)
    a_geografico = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True).transform
    lado_m = cfg['particiones']['bloque_m']
    lado = lado_m // 30
    composicion = cfg['composicion']
    temporadas = list(composicion['temporadas'])
    bandas_dw = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops',
                 'shrub_and_scrub', 'built', 'bare', 'snow_and_ice']
    ee.Initialize(project=os.environ['EE_PROJECT'])
    rutas = []
    for x, y in bloques:
        x, y = int(x), int(y)
        izquierda, abajo = x * lado_m, y * lado_m
        arriba = abajo + lado_m
        geom = box(izquierda, abajo, izquierda + lado_m, arriba)
        area = aoi.intersection(geom)
        region = ee.Geometry(mapping(transformar(a_geografico, geom)))
        tr30 = from_origin(izquierda, arriba, 30, 30)
        tr10 = from_origin(izquierda, arriba, 10, 10)
        interior = geometry_mask([mapping(area)], out_shape=(lado, lado), transform=tr30, invert=True)
        if conteos:
            dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').mosaic().unmask(0, False).lte(0)
            mar = _descargar(dem.toInt16(), crs, tr30, lado)[0].astype(bool)
        for anio in anios:
            etiquetas, entradas, conteos_dw, conteos_landsat = [], [], [], []
            conteos_temporadas = []
            for fechas in composicion['temporadas'].values():
                dw = filtrar_temporada(ee.ImageCollection(cfg['referencia_dynamic_world']['coleccion']).filterBounds(region), anio, **fechas)
                n_dw = dw.size().getInfo()
                conteos_dw.append(n_dw)
                etiqueta = np.full((lado, lado), -1, dtype=np.int8)
                conteo = np.zeros((9, lado * 3, lado * 3), dtype=np.uint8) if conteos else None
                if n_dw:
                    def filtrar(imagen):
                        return imagen.select('label').updateMask(imagen.select(bandas_dw).reduce(ee.Reducer.max()).gte(0.5))
                    validas = dw.map(filtrar)
                    if conteos:
                        imagenes = [validas.map(lambda imagen: imagen.eq(clase)).sum().unmask(0).rename(f'clase_{clase}')
                                    for clase in range(9)]
                        descargados = _descargar(ee.Image.cat(imagenes).toInt16(), crs, tr10, lado * 3)
                        if np.any((descargados < 0) | (descargados > 255)):
                            raise ValueError('Conteos fuera del rango uint8.')
                        conteo = descargados.astype(np.uint8)
                    else:
                        minimo = composicion['min_observaciones_por_pixel_temporada_anio']
                        modo = validas.mode().updateMask(validas.count().gte(minimo)).unmask(-1).toInt16()
                        etiqueta = etiquetas_modo(_descargar(modo, crs, tr10, lado * 3)[0], leyenda=leyenda)
                etiqueta[~interior] = -1
                etiquetas.append(etiqueta)
                if conteos:
                    conteo[:, ~np.repeat(np.repeat(interior, 3, axis=0), 3, axis=1)] = 0
                    conteos_temporadas.append(conteo)
                landsat = ee.ImageCollection(composicion['sensores'][0])
                for sensor in composicion['sensores'][1:]:
                    landsat = landsat.merge(ee.ImageCollection(sensor))
                landsat = filtrar_temporada(landsat.filterBounds(region), anio, **fechas)
                n_landsat = landsat.size().getInfo()
                conteos_landsat.append(n_landsat)
                entrada = np.full((len(composicion['bandas']), lado, lado), np.nan, dtype=np.float32)
                if n_landsat:
                    escala = composicion['escala']
                    def preparar(imagen):
                        mascara_escena = funcion_mascara(imagen.select('QA_PIXEL'), imagen.select('QA_RADSAT'))
                        imagen = imagen.select(composicion['bandas']).multiply(escala['multiplicador']).add(escala['desplazamiento']).updateMask(mascara_escena)
                        return compuerta_b2(imagen) if mascara == 'confianza_b2' else imagen
                    compuesto = landsat.map(preparar).median().unmask(-9999).toFloat()
                    entrada = _descargar(compuesto, crs, tr30, lado).astype(np.float32)
                    entrada[entrada == -9999] = np.nan
                entrada[:, ~interior] = np.nan
                entradas.append(entrada)
            rutas.append(guardar_bloque(carpeta, x, y, anio, temporadas, conteos_dw,
                                        conteos_landsat, etiquetas, entradas,
                                        conteos=conteos_temporadas if conteos else None,
                                        mar=mar if conteos else None))
    return rutas


def main(argumentos=None):
    import argparse
    import pandas as pd
    import yaml
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser()
    parser.add_argument('--grupo', required=True, choices=['entrenamiento', 'validacion', 'prueba', 'evaluacion'])
    parser.add_argument('--anios', required=True, nargs='+', type=int)
    parser.add_argument('--evaluacion', action='store_true')
    parser.add_argument('--conteos', action='store_true')
    parser.add_argument('--mascara', choices=['actual', 'confianza', 'confianza_b2'], default='actual')
    parser.add_argument('--salida', type=Path)
    opciones = parser.parse_args(argumentos)
    if opciones.evaluacion and opciones.grupo not in ('prueba', 'evaluacion'):
        parser.error('El modo de evaluación requiere el grupo prueba o evaluacion.')
    if not opciones.evaluacion and opciones.grupo == 'evaluacion':
        parser.error('El grupo evaluacion requiere --evaluacion.')
    raiz = Path(__file__).resolve().parents[2]
    load_dotenv(raiz / '.env')
    cfg = yaml.safe_load((raiz / 'configs/stage1b.yaml').read_text())
    isla = 'isabela' if opciones.grupo == 'evaluacion' else 'san_cristobal'
    particion = 'isabela' if isla == 'isabela' else 'sc'
    bloques = pd.read_csv(raiz / cfg['particiones']['archivos_congelados'][particion])
    if opciones.grupo == 'entrenamiento':
        bloques = seleccionar_bloques(bloques, n=None)
    else:
        bloques = bloques.loc[bloques.grupo == opciones.grupo]
    if opciones.salida and not opciones.conteos:
        parser.error('--salida requiere --conteos.')
    if opciones.conteos and opciones.evaluacion:
        parser.error('--conteos está limitado a entrenamiento y validación.')
    mascara_opciones = {'mascara': opciones.mascara} if opciones.mascara != 'actual' else {}
    if opciones.conteos:
        carpeta = opciones.salida or raiz / 'data/interim/entrenamiento_conteos'
        rutas = extraer(raiz, bloques, opciones.anios, carpeta, conteos=True, **mascara_opciones)
    elif opciones.evaluacion:
        carpeta = raiz / 'data/interim/evaluacion' / isla / opciones.grupo
        rutas = extraer(raiz, bloques, opciones.anios, carpeta, evaluacion=True,
                        isla=isla, grupo=opciones.grupo, **mascara_opciones)
    else:
        carpeta = raiz / 'data/interim/entrenamiento' / opciones.grupo
        rutas = extraer(raiz, bloques, opciones.anios, carpeta, **mascara_opciones)
    print(f'Archivos guardados: {len(rutas)} en {carpeta}')


if __name__ == '__main__':
    main()
