import json
from types import SimpleNamespace

import numpy as np
import pytest

from darwinet import inventario_gee as gee


class SCL:
    def __init__(self, valores):
        self.valores = np.asarray(valores)

    def select(self, banda):
        assert banda == 'SCL'
        return self

    def eq(self, valor):
        return SCL(self.valores == valor)

    def gte(self, valor):
        return SCL(self.valores >= valor)

    def lte(self, valor):
        return SCL(self.valores <= valor)

    def And(self, otro):
        return SCL(self.valores & otro.valores)

    def Or(self, otro):
        return SCL(self.valores | otro.valores)


def test_mascara_scl():
    resultado = gee.mascara_sin_dato(SCL([0, 4, 5, 6, 8, 9, 10, 11]))
    assert resultado.valores.tolist() == [True, False, False, False, True, True, True, False]


def test_inventario_escribe_metricas_y_complemento(monkeypatch, tmp_path):
    valor = lambda x: SimpleNamespace(getInfo=lambda: x)
    region = SimpleNamespace(area=lambda _: SimpleNamespace(divide=lambda _: valor(558.6)))
    imagen = SimpleNamespace(mask=lambda: SimpleNamespace(
        reduceRegion=lambda *args, **kwargs: valor({'B4': 0.87654})),
        visualize=lambda **kwargs: SimpleNamespace(getThumbURL=lambda kwargs: 'url'))
    coleccion = SimpleNamespace(size=lambda: valor(2), map=lambda fn: SimpleNamespace(
        aggregate_array=lambda propiedad: valor([0.2, 0.4])))
    monkeypatch.setattr(gee, 'ROOT', tmp_path)
    monkeypatch.setattr(gee, 'leer_aoi', lambda ruta: object())
    monkeypatch.setattr(gee, 'mapping', lambda geometria: {})
    monkeypatch.setattr(gee.ee, 'Geometry', lambda geometria: region)
    monkeypatch.setattr(gee, 'escenas', lambda *args: coleccion)
    monkeypatch.setattr(gee, 'compuesta', lambda *args: imagen)
    monkeypatch.setattr(gee.ee.Reducer, 'mean', lambda: 'mean')
    monkeypatch.setattr(gee, 'descargar_png', lambda url: np.zeros((1, 1, 3)))
    monkeypatch.setattr(gee, 'graficar', lambda *args: None)
    resultado = gee.inventario('san_cristobal', {'inventario': {'anio': 2023, 'nube_max': 30}})
    guardado = json.loads((tmp_path / 'results/metrics/inventario_san_cristobal_gee.json').read_text())
    assert resultado == guardado
    assert set(resultado) == {'isla', 'fuente', 'area_aoi_km2', 'numero_escenas',
        'nube_media_por_escena', 'nubosidad_por_escena', 'fraccion_pixeles_validos',
        'fraccion_sin_dato_aoi', 'escala_metrica_m', 'fecha_ejecucion'}
    assert resultado['fraccion_pixeles_validos'] == pytest.approx(0.8765)
    assert resultado['fraccion_sin_dato_aoi'] == pytest.approx(0.1235)
    assert resultado['nube_media_por_escena'] == pytest.approx(0.3)
