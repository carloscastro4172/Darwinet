import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest
from rasterio.transform import from_origin

from galapagos_fewshot.visualizar_google_earth import (
    _guardar_png, caja_wgs84, escribir_kmz, estirar_rgb, meses_mas_claros,
)


def test_meses_ordenados_sin_enero_y_desempate_temprano():
    fracciones = {1: 1.0, 2: 0.8, 3: 0.9, 4: 0.8, 5: 0.8, 6: 0.7}
    assert meses_mas_claros(fracciones) == [2, 3, 4]
    assert meses_mas_claros(fracciones, k=2) == [2, 3]


def test_estiramiento_fijo_y_transparencia():
    bandas = np.array([[[0, 0.15, 0.4, np.nan]],
                       [[0.3, 0.15, -0.1, 0.1]],
                       [[0.15, 0.15, 0.3, 0.1]]])
    imagen = estirar_rgb(bandas)
    assert imagen.shape == (1, 4, 4)
    assert imagen.dtype == np.uint8
    assert imagen[0, 0].tolist() == [0, 255, 127, 255]
    assert imagen[0, 2].tolist() == [255, 0, 255, 255]
    assert imagen[0, 3, 3] == 0


def test_caja_geografica():
    norte, sur, este, oeste = caja_wgs84(from_origin(500000, 9900000, 30, 30),
                                          'EPSG:32716', 100, 200)
    assert norte > sur
    assert este > oeste
    assert oeste == pytest.approx(-87, abs=0.01)
    assert -2 < sur < norte < 0


def test_kmz_contiene_capas_y_png(tmp_path):
    rutas = [tmp_path / 'a.png', tmp_path / 'b.png']
    for ruta in rutas:
        ruta.write_bytes(b'png')
    destino = tmp_path / 'capas.kmz'
    escribir_kmz(destino, [('A & B', rutas[0], (2, 1, 4, 3)),
                           ('C', rutas[1], (6, 5, 8, 7))])
    with ZipFile(destino) as kmz:
        assert set(kmz.namelist()) == {'doc.kml', 'a.png', 'b.png'}
        raiz = ET.fromstring(kmz.read('doc.kml'))
        ns = {'k': 'http://www.opengis.net/kml/2.2'}
        overlays = raiz.findall('.//k:GroundOverlay', ns)
        assert len(overlays) == 2
        assert overlays[0].findtext('k:name', namespaces=ns) == 'A & B'
        assert overlays[0].findtext('k:Icon/k:href', namespaces=ns) == 'a.png'
        assert overlays[0].findtext('k:LatLonBox/k:north', namespaces=ns) == '2'


def test_png_reproyectado_con_transparencia(tmp_path):
    from PIL import Image

    bandas = np.full((3, 4, 5), 0.15, dtype=np.float32)
    bandas[:, 1, 1] = np.nan
    ruta = tmp_path / 'capa.png'
    norte, sur, este, oeste = _guardar_png(
        ruta, bandas, from_origin(500000, 9900000, 30, 30), 'EPSG:32716')
    with Image.open(ruta) as imagen:
        datos = np.asarray(imagen)
    assert datos.shape[2] == 4
    assert 0 in datos[:, :, 3] and 255 in datos[:, :, 3]
    assert norte > sur and este > oeste
