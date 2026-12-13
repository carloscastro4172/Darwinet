"""Agregación de votos mensuales a la rejilla Landsat."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import rasterio
from rasterio.windows import Window, transform as transform_ventana
from rasterio.warp import reproject, Resampling

RAIZ = Path(__file__).resolve().parents[2]
SIN_DATO = 255


def entropia_votos(conteos):
    votos = np.asarray(conteos)
    total = votos.sum(axis=0, dtype='float32')
    h = np.zeros_like(total, dtype='float32')
    for clase in votos:
        p = np.divide(clase, total, out=np.zeros_like(total), where=total > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            h -= np.where(p > 0, p * np.log(p), 0)
    return np.where(total > 0, np.clip(h / np.log(9), 0, 1), np.nan)



def f_valid(meses_validos):
    return np.asarray(meses_validos) / 12


def mascara_tau(validez, tau):
    return np.asarray(validez) >= tau


def moda_anual(conteos):
    votos = np.asarray(conteos)
    return np.where(votos.sum(axis=0) > 0, votos.argmax(axis=0), SIN_DATO).astype('uint8')


def a_tres_clases(clase9):
    clases = np.asarray(clase9)
    salida = np.zeros(clases.shape, dtype='uint8')
    for clase, destino in enumerate((3, 2, 2, 2, 2, 2, 1, 1, 1)):
        salida[clases == clase] = destino
    return salida



def mascara_terrestre(ruta, forma, transformada, crs):
    import json
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from shapely.geometry import shape, mapping, Polygon
    contenido = json.loads(Path(ruta).read_text(encoding='utf-8'))
    geometria = shape(contenido['geometry'] if contenido['type'] == 'Feature' else contenido)
    exteriores = [Polygon(p.exterior) for p in (geometria.geoms if geometria.geom_type == 'MultiPolygon' else [geometria])]
    geometrias = [transform_geom('EPSG:4326', crs, mapping(poligono)) for poligono in exteriores]
    return geometry_mask(geometrias, out_shape=forma, transform=transformada, invert=True)

def cubo_anio(isla, anio, carpeta, carpeta_salida=None):
    from .dw_descarga_local import plan_teselas, teselas_ok
    teselas = plan_teselas(isla, anio)
    faltantes = [t.nombre for t in teselas if not teselas_ok(carpeta, t)]
    if faltantes:
        raise FileNotFoundError('Año incompleto; faltan o son inválidas: ' + ', '.join(faltantes))
    compuestos = sorted((RAIZ / 'data/interim/1b').glob(f'{isla}_*_calida.tif'))
    if not compuestos:
        raise FileNotFoundError(f'No hay compuesto Landsat para {isla}')
    from .dw_descarga_local import REJILLAS
    ancho, alto, _, _ = REJILLAS[isla]
    carpeta_temporal = RAIZ / 'data/processed'
    carpeta_temporal.mkdir(parents=True, exist_ok=True)
    with rasterio.open(compuestos[0]) as referencia, tempfile.TemporaryDirectory(dir=carpeta_temporal) as temporal:
        ruta = Path(temporal) / 'agregado.tif'
        with rasterio.open(ruta, 'w', driver='GTiff', width=ancho, height=alto, count=23,
                           dtype='float32', crs=teselas[0].crs, transform=teselas[0].transformada,
                           tiled=True, compress='deflate') as destino:
            for tesela in teselas:
                with rasterio.open(Path(carpeta) / tesela.nombre) as fuente:
                    if fuente.transform != tesela.transformada or fuente.crs != rasterio.crs.CRS.from_user_input(tesela.crs):
                        raise ValueError(f'georreferencia inválida en {tesela.nombre}')
                    for fila in range(0, fuente.height, 128):
                        ventana = Window(0, fila, fuente.width, min(128, fuente.height - fila))
                        mensual = fuente.read(window=ventana).reshape(12, 9, int(ventana.height), fuente.width)
                        anual = mensual.sum(axis=0, dtype='uint32')
                        valido = mensual.sum(axis=1, dtype='uint32') > 0
                        moda = anual.argmax(axis=0)
                        coincide = ((mensual.argmax(axis=1) == moda) & valido).sum(axis=0)
                        concordancia = np.divide(coincide, valido.sum(axis=0), out=np.zeros_like(coincide, dtype='float32'), where=valido.sum(axis=0) > 0)
                        capas = np.concatenate((anual, valido, concordancia[None], valido.any(axis=0)[None])).astype('float32')
                        destino.write(capas, window=Window(tesela.ventana.col_off, tesela.ventana.row_off + fila, ventana.width, ventana.height))
        with rasterio.open(ruta) as fuente:
            capas30 = np.zeros((23, referencia.height, referencia.width), dtype='float32')
            for banda in range(23):
                reproject(rasterio.band(fuente, banda + 1), capas30[banda], src_transform=fuente.transform,
                          src_crs=fuente.crs, dst_transform=referencia.transform, dst_crs=referencia.crs,
                          resampling=Resampling.average)
        ruta_aoi = RAIZ / 'data/reference' / f'aoi_{isla}.geojson'
        tierra = mascara_terrestre(ruta_aoi, referencia.shape, referencia.transform, referencia.crs)
        capas30[:, ~tierra] = 0
        mensual30 = capas30[9:21]
        vacio = np.zeros(mensual30.shape[1:], dtype='uint16')
        for mes in range(12):
            vacio |= (mensual30[mes] == 0).astype('uint16') << mes
        destino = Path(carpeta_salida) if carpeta_salida else RAIZ / 'data/processed/dw_cubo'
        salida = destino / f'{isla}_{anio}.npz'
        salida.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(salida, conteos=capas30[:9], meses_validos=mensual30.sum(axis=0),
                            cobertura_mensual=mensual30, vacio_mensual=vacio, concordancia=capas30[21], tierra=tierra,
                            transform=np.array(referencia.transform[:6]), crs=str(referencia.crs))
    return salida


def main():
    from .manifiesto_dw import _anios
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', required=True)
    parser.add_argument('--anios', required=True)
    parser.add_argument('--carpeta', default=str(RAIZ / 'DARWINET_DATASET'))
    parser.add_argument('--salida')
    args = parser.parse_args()
    for anio in _anios(args.anios):
        try:
            print(cubo_anio(args.isla, anio, args.carpeta, args.salida))
        except FileNotFoundError as error:
            print(f'{anio}: {error}')


if __name__ == '__main__':
    main()
