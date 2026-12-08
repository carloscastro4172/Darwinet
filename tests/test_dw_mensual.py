import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from galapagos_fewshot import dw_mensual as dw


CLASES = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops',
          'shrub_and_scrub', 'built', 'bare', 'snow_and_ice']


def test_calendario_y_bandas():
    calendario = dw.meses('2015-01', '2026-11')
    assert len(calendario) == 143
    assert calendario[0] == (2015, 1) and calendario[-1] == (2026, 11)
    bandas = dw.nombres_bandas()
    assert len(bandas) == 108
    assert bandas[:9] == [f'm01_{c}' for c in CLASES]
    assert bandas[-9:] == [f'm12_{c}' for c in CLASES]


def test_lectura_geotiff_y_numero_de_bandas(tmp_path):
    ruta = tmp_path / 'test.tif'
    datos = np.arange(108, dtype=np.uint8)[:, None, None] * np.ones((108, 2, 3), dtype=np.uint8)
    def escribir(array):
        with rasterio.open(ruta, 'w', driver='GTiff', width=3, height=2,
                           count=len(array), dtype='uint8', transform=from_origin(0, 2, 1, 1)) as dst:
            dst.write(array)
    escribir(datos)
    leido = dw.leer_anio(ruta)
    assert leido.shape == (12, 9, 2, 3)
    np.testing.assert_array_equal(leido.reshape(108, 2, 3), datos)
    escribir(datos[:-1])
    with pytest.raises(ValueError, match='108'):
        dw.leer_anio(ruta)


class Imagen:
    def __init__(self, valores):
        self.valores = np.atleast_1d(valores)
        self.uint8 = False
    def select(self, nombre):
        assert nombre == 'label'
        return self
    def eq(self, clase):
        return Imagen(self.valores == clase)
    def rename(self, nombre):
        self.nombre = nombre
        return self
    def unmask(self, *args):
        return self
    def toUint8(self):
        self.uint8 = True
        return self


class Coleccion:
    def __init__(self, escenas, mes=None):
        self.escenas, self.mes = escenas, mes
    def filterDate(self, inicio, fin):
        assert fin > inicio
        return Coleccion(self.escenas, int(inicio[5:7]))
    def size(self):
        return Numero(len(self.escenas.get(self.mes, [])))
    def map(self, funcion):
        return [funcion(Imagen(valor)) for valor in self.escenas.get(self.mes, [])]


class Numero(int):
    def lte(self, otro):
        return self <= otro


def test_conteos_indicadores_y_ceros_uint8_antes_de_sumar(monkeypatch):
    class ImageAPI:
        def __new__(cls, imagen):
            return imagen
        @staticmethod
        def constant(valor):
            return Imagen(valor)
        @staticmethod
        def cat(imagenes):
            return SimpleNamespace(bandas=imagenes)
    def sumar(imagenes):
        assert all(im.uint8 for im in imagenes), 'Los indicadores y ceros deben ser uint8 antes de sumar'
        return Imagen(sum(int(im.valores[0]) for im in imagenes))
    class ImageCollectionAPI:
        def __init__(self, imagenes):
            self.imagenes = imagenes
        @staticmethod
        def fromImages(imagenes):
            return ImageCollectionAPI(imagenes)
        def merge(self, otras):
            imagenes = otras.imagenes if isinstance(otras, ImageCollectionAPI) else otras
            return ImageCollectionAPI(self.imagenes + imagenes)
        def sum(self):
            return sumar(self.imagenes)
    def elegir(condicion, si, no):
        assert si.uint8 and no.uint8
        return si if condicion else no
    api = SimpleNamespace(Image=ImageAPI,
                          ImageCollection=ImageCollectionAPI,
                          Algorithms=SimpleNamespace(If=elegir),
                          Number=SimpleNamespace(parse=lambda valor: 0))
    monkeypatch.setattr(dw, 'ee', api)
    imagen = dw.imagen_conteos(Coleccion({1: [0, 0, 2], 2: []}), 2023, CLASES)
    assert [int(b.valores[0]) for b in imagen.bandas[:9]] == [2, 0, 1, 0, 0, 0, 0, 0, 0]
    assert all(int(b.valores[0]) == 0 for b in imagen.bandas[9:18])
    assert [b.nombre for b in imagen.bandas] == dw.nombres_bandas()


def test_tarea_no_iniciada_y_parametros(monkeypatch, tmp_path):
    ruta = tmp_path / 'aoi.geojson'
    ruta.write_text(json.dumps({'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': [0, 0]}, 'properties': {}}))
    capturado = {}
    tarea = object()
    def exportar(**kwargs):
        capturado.update(kwargs)
        return tarea
    api = SimpleNamespace(Geometry=lambda x: x, ImageCollection=lambda x: SimpleNamespace(filterBounds=lambda r: 'coleccion'),
                          batch=SimpleNamespace(Export=SimpleNamespace(image=SimpleNamespace(toDrive=exportar))))
    monkeypatch.setattr(dw, 'ee', api)
    monkeypatch.setattr(dw, 'imagen_conteos', lambda coleccion, anio, clases: 'imagen')
    cfg = {'dw_mensual': {'clases': CLASES, 'coleccion': 'DW', 'carpeta_drive': 'DARWINET', 'escala_m': 10},
           'islas': {'aoi': {'san_cristobal': str(ruta)}, 'crs': {'san_cristobal': 'EPSG:32716'}}}
    assert dw.lanzar_tarea('san_cristobal', 2023, cfg) is tarea
    assert capturado['folder'] == 'DARWINET'
    assert capturado['fileNamePrefix'] == 'dw_mensual_san_cristobal_2023'
    assert capturado['crs'] == 'EPSG:32716' and capturado['scale'] == 10


def test_desbordamiento_no_se_convierte_a_uint8(monkeypatch):
    class ImageAPI:
        def __new__(cls, imagen):
            return imagen
        @staticmethod
        def constant(valor):
            return Imagen(valor)
        @staticmethod
        def cat(imagenes):
            return imagenes
    def elegir(condicion, si, no):
        if not condicion:
            raise ValueError('más de 255 escenas')
        return si
    api = SimpleNamespace(Image=ImageAPI,
                          ImageCollection=SimpleNamespace(fromImages=lambda imgs: SimpleNamespace(merge=lambda otras: SimpleNamespace(sum=lambda: Imagen(0)))),
                          Algorithms=SimpleNamespace(If=elegir),
                          Number=SimpleNamespace(parse=lambda valor: 0))
    monkeypatch.setattr(dw, 'ee', api)
    with pytest.raises(ValueError, match='255'):
        dw.imagen_conteos(Coleccion({1: [0] * 256}), 2023, CLASES)


def test_graficas_y_metricas_sobre_raster_local(tmp_path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    carpeta = tmp_path / 'data/raw/dw_mensual'
    carpeta.mkdir(parents=True)
    ruta = carpeta / 'dw_mensual_san_cristobal_2023.tif'
    datos = np.zeros((108, 2, 2), dtype=np.uint8)
    datos[0] = [[2, 0], [0, 0]]
    datos[1] = [[0, 1], [0, 0]]
    with rasterio.open(ruta, 'w', driver='GTiff', width=2, height=2, count=108,
                       dtype='uint8', transform=from_origin(0, 2, 1, 1)) as dst:
        dst.write(datos)
    cfg = {'dw_mensual': {'inicio': '2023-01', 'fin': '2023-02',
                          'clases': CLASES, 'islas': ['san_cristobal']}}
    figuras = dw.graficar_local(tmp_path, cfg)
    assert len(figuras) == 4
    assert len(list((tmp_path / 'results/figures').glob('dw_mensual_*.png'))) == 4
    filas = json.loads((tmp_path / 'results/metrics/dw_mensual_san_cristobal.json').read_text())
    assert filas[0]['mediana_escenas'] == 0.5
    assert filas[0]['fraccion_sin_escenas'] == 0.5
    assert filas[0]['fracciones_clase'][:2] == pytest.approx([2 / 3, 1 / 3])
    assert filas[1]['fracciones_clase'] == [None] * 9
    (tmp_path / 'results/metrics/dw_mensual_san_cristobal.json').write_text('anterior')
    (tmp_path / 'results/figures/dw_mensual_san_cristobal_escenas.png').write_bytes(b'anterior')
    assert len(dw.graficar_local(tmp_path, cfg)) == 4
    assert json.loads((tmp_path / 'results/metrics/dw_mensual_san_cristobal.json').read_text()) == filas
    assert (tmp_path / 'results/figures/dw_mensual_san_cristobal_escenas.png').read_bytes().startswith(b'\x89PNG')
    plt.close('all')
