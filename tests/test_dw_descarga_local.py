from dataclasses import replace

import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window

from galapagos_fewshot import dw_descarga_local as dw


def test_plan_rejilla():
    ts = dw.plan_teselas('isabela', 2023)
    assert len(ts) == 6
    assert [(t.ventana.row_off, t.ventana.col_off, t.ventana.height, t.ventana.width) for t in ts] == [
        (0, 0, 6400, 6400), (0, 6400, 6400, 2655), (6400, 0, 6400, 6400),
        (6400, 6400, 6400, 2655), (12800, 0, 665, 6400), (12800, 6400, 665, 2655)]
    assert ts[-1].nombre == 'dw_mensual_isabela_2023-0000012800-0000006400.tif'
    assert (ts[-1].transformada.c, ts[-1].transformada.f) == (720440, 9890250)
    sc, = dw.plan_teselas('san_cristobal', 2023)
    assert sc.nombre == 'dw_mensual_san_cristobal_2023.tif'
    assert (sc.ventana.width, sc.ventana.height, sc.transformada.c, sc.transformada.f) == (4318, 3007, 207410, 9924250)


def pequena():
    return replace(dw.plan_teselas('san_cristobal', 2023)[0], ventana=Window(0, 0, 7, 5), transformada=from_origin(207410, 9924250, 10, 10))


def guardar(ruta, ancho=7, alto=5):
    with rasterio.open(ruta, 'w', driver='GTiff', width=ancho, height=alto, count=108, dtype='uint8', transform=from_origin(207410, 9924250, 10, 10)) as dst:
        dst.write(np.ones((108, alto, ancho), dtype='uint8'))


def test_validar_y_faltantes(tmp_path, monkeypatch):
    t = pequena()
    monkeypatch.setattr(dw, 'plan_teselas', lambda isla, anio: [t])
    ruta = tmp_path / t.nombre
    assert dw.faltantes(tmp_path, 'san_cristobal', [2023]) == [t]
    guardar(ruta, ancho=6)
    assert not dw.teselas_ok(tmp_path, t)
    guardar(ruta)
    assert dw.teselas_ok(tmp_path, t)
    assert dw.faltantes(tmp_path, 'san_cristobal', [2023]) == []
    ruta.write_bytes(ruta.read_bytes()[:-100])
    assert not dw.teselas_ok(tmp_path, t)


def test_ensamblado_reanudacion_y_preserva_corrupto(tmp_path, monkeypatch):
    t = pequena()
    ruta = tmp_path / t.nombre
    ruta.write_bytes(b'archivo corrupto')
    monkeypatch.setattr(dw, 'LADO_TROZO', 3)
    monkeypatch.setattr(dw, 'imagen_conteos', lambda *args: object())
    llamadas = []
    def descarga(imagen, tesela, ventana):
        llamadas.append(ventana)
        transform = rasterio.windows.transform(ventana, tesela.transformada)
        datos = np.empty((108, int(ventana.height), int(ventana.width)), dtype='uint8')
        for b in range(108):
            datos[b] = b + int(ventana.row_off) + np.arange(int(ventana.height))[:, None] + int(ventana.col_off) + np.arange(int(ventana.width))[None, :]
        with MemoryFile() as mem:
            with mem.open(driver='GTiff', width=int(ventana.width), height=int(ventana.height), count=108, dtype='uint8', crs=tesela.crs, transform=transform) as dst:
                dst.write(datos)
            return mem.read()
    monkeypatch.setattr(dw, '_descargar_trozo', descarga)
    dw.descargar_tesela(None, 2023, t, tmp_path, 2)
    assert (tmp_path / (t.nombre + '.corrupto')).read_bytes() == b'archivo corrupto'
    with rasterio.open(ruta) as ds:
        assert ds.descriptions == tuple(dw.nombres_bandas())
        assert ds.compression.value == 'LZW'
        datos = ds.read()
    expected = np.arange(108)[:, None, None] + np.arange(5)[None, :, None] + np.arange(7)[None, None, :]
    np.testing.assert_array_equal(datos, expected)
    assert len(llamadas) == 6
    dw.descargar_tesela(None, 2023, t, tmp_path, 2)
    assert len(llamadas) == 6


def test_error_se_puede_reanudar_y_conserva_original(tmp_path, monkeypatch):
    t = pequena()
    ruta = tmp_path / t.nombre
    ruta.write_bytes(b'original incompleto')
    monkeypatch.setattr(dw, 'imagen_conteos', lambda *args: object())
    def fallar(*args):
        raise RuntimeError('fallo simulado')
    monkeypatch.setattr(dw, '_descargar_trozo', fallar)
    for _ in range(2):
        with pytest.raises(RuntimeError, match='fallo simulado'):
            dw.descargar_tesela(None, 2023, t, tmp_path, 1)
        assert ruta.read_bytes() == b'original incompleto'
        assert not list(tmp_path.glob('*.parte'))


def test_peticion_reintenta_y_fija_rejilla(monkeypatch):
    t = pequena()
    ventana = Window(2, 1, 3, 4)
    monkeypatch.setattr(dw.ee, 'Geometry', type('Geometry', (), {'Rectangle': staticmethod(lambda *a, **kw: 'region')}))
    monkeypatch.setattr(dw.time, 'sleep', lambda _: None)
    parametros = []
    class Imagen:
        def getDownloadURL(self, params):
            parametros.append(params.copy())
            return 'https://example.invalid'
    class Respuesta:
        content = b'contenido simulado'
        def raise_for_status(self):
            pass
    def get(*args, **kwargs):
        if len(parametros) == 1:
            raise dw.requests.ConnectionError('simulado')
        return Respuesta()
    monkeypatch.setattr(dw.requests, 'get', get)
    assert dw._descargar_trozo(Imagen(), t, ventana) == b'contenido simulado'
    assert len(parametros) == 2
    assert parametros[-1]['dimensions'] == [3, 4]
    assert parametros[-1]['crs_transform'] == [10, 0, 207430, 0, -10, 9924240]
    assert parametros[-1]['format'] == 'GEO_TIFF'
