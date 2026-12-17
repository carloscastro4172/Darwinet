"""Exportación de puntos ciegos sin divulgar estratos ni predicciones."""
from pathlib import Path
import xml.etree.ElementTree as ET

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.warp import transform
from shapely.geometry import Point


def exportar(isla, puntos, resumen, dw, modelo, pendiente, elevacion, reflectancia,
             crs, carpeta, semilla):
    carpeta = Path(carpeta)
    if list(carpeta.glob('*_etiquetado.*')):
        raise FileExistsError('Existe un archivo etiquetado; se aborta la exportación')
    carpeta.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(puntos))
    ids = rng.permutation(np.arange(1, len(puntos) + 1))
    filas = []
    for posicion, indice in enumerate(orden):
        fila, col, estrato, x, y = puntos[indice]
        lon, lat = transform(crs, 'EPSG:4326', [x], [y])
        registro = dict(point_id=f'P{ids[posicion]:06d}', lon=lon[0], lat=lat[0],
                        x=x, y=y, fila=fila, columna=col, estrato=estrato,
                        clase_dw=int(dw[fila, col]), clase_modelo=int(modelo[fila, col]),
                        N_h=resumen[estrato]['N_h'], W_h=resumen[estrato]['area_m2'],
                        pendiente=float(pendiente[fila, col]), elevacion=float(elevacion[fila, col]))
        for banda, capa in reflectancia.items():
            registro[banda] = float(capa[fila, col])
        filas.append(registro)
    maestra = pd.DataFrame(filas)
    maestra.to_csv(carpeta / f'tabla_maestra_{isla}.csv', index=False)
    ciega = maestra[['point_id', 'lon', 'lat']].copy()
    ciega['enlace_vhr'] = [f'https://www.google.com/maps/@?api=1&map_action=map&center={lat},{lon}&zoom=19&basemap=satellite' for lon, lat in zip(ciega.lon, ciega.lat)]
    for campo in ('clase_real', 'fuente_vhr', 'notas'):
        ciega[campo] = ''
    prefijo = carpeta / f'puntos_ciegos_{isla}'
    ciega.to_csv(prefijo.with_suffix('.csv'), index=False)
    geo = gpd.GeoDataFrame(ciega, geometry=[Point(xy) for xy in zip(ciega.lon, ciega.lat)], crs='EPSG:4326')
    geo.to_file(prefijo.with_suffix('.gpkg'), driver='GPKG', index=False)
    geo.to_file(prefijo.with_suffix('.geojson'), driver='GeoJSON', index=False)
    ns = 'http://www.opengis.net/kml/2.2'
    ET.register_namespace('', ns)
    raiz = ET.Element(f'{{{ns}}}kml')
    documento = ET.SubElement(raiz, f'{{{ns}}}Document')
    for registro in ciega.itertuples():
        marca = ET.SubElement(documento, f'{{{ns}}}Placemark')
        ET.SubElement(marca, f'{{{ns}}}name').text = registro.point_id
        punto = ET.SubElement(marca, f'{{{ns}}}Point')
        ET.SubElement(punto, f'{{{ns}}}coordinates').text = f'{registro.lon},{registro.lat}'
    ET.ElementTree(raiz).write(prefijo.with_suffix('.kml'), encoding='utf-8', xml_declaration=True)
    return maestra
