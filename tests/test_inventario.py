from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

from darwinet import inventario


def escena(mes, nube, geometria=None):
    return SimpleNamespace(datetime=datetime(2023, mes, 15, tzinfo=timezone.utc),
                           properties={'eo:cloud_cover': nube},
                           geometry=mapping(geometria or box(0, 0, 1, 1)))


def test_busqueda_filtra_fecha_nube_y_cobertura(monkeypatch):
    items = [escena(2, 30), escena(5, 10), escena(6, 1), escena(3, 31),
             escena(4, 1, box(0, 0, 0.5, 1))]
    class Catalogo:
        def search(self, **kwargs):
            return SimpleNamespace(items=lambda: iter(items))
    monkeypatch.setattr(inventario.Client, 'open', lambda *args, **kwargs: Catalogo())
    assert inventario.buscar_escenas([0, 0, 1, 1], 2023, 30, 'url') == items[:2]


def test_composicion_y_nubes_dentro_del_aoi(monkeypatch):
    capas = [
        (np.array([[[2, 20], [4, 8]]] * 3, dtype=float), np.array([[4, 8], [9, 4]])),
        (np.array([[[6, 40], [8, 12]]] * 3, dtype=float), np.array([[4, 4], [10, 4]])),
    ]
    monkeypatch.setattr(inventario, '_leer_escena', lambda item, *args: capas[item])
    rgb, metricas = inventario.componer([0, 1], 'EPSG:32715', from_origin(0, 2, 1, 1), (2, 2),
                                        np.array([[True, True], [True, False]]))
    np.testing.assert_allclose(rgb[:, 0, 0], [4, 4, 4])
    np.testing.assert_allclose(rgb[:, 0, 1], [40, 40, 40])
    assert np.isnan(rgb[:, 1, 0]).all()
    assert metricas['nubosidad_por_escena'] == pytest.approx([2/3, 1/3])
    assert metricas['fraccion_nube_composicion'] == pytest.approx(1/3)
    assert metricas['fraccion_pixeles_validos'] == pytest.approx(2/3)


def test_composicion_rechaza_sin_datos(monkeypatch):
    monkeypatch.setattr(inventario, '_leer_escena', lambda *args: (np.zeros((3, 1, 1)), np.zeros((1, 1))))
    with pytest.raises(ValueError, match='datos válidos'):
        inventario.componer([0], 'EPSG:32715', from_origin(0, 1, 1, 1), (1, 1), np.ones((1, 1), bool))


def test_franjas_coinciden_y_excluyen_pixeles_sin_cobertura(monkeypatch):
    transformacion = from_origin(0, 3, 1, 1)
    capas = [
        (np.array([[[2, 20], [4, 8], [10, 12]]] * 3, dtype=float),
         np.array([[4, 8], [9, 4], [0, 4]], dtype=float)),
        (np.array([[[6, 40], [8, 12], [14, 16]]] * 3, dtype=float),
         np.array([[4, 4], [10, 4], [4, 0]], dtype=float)),
    ]
    ventanas = []

    def leer(item, crs, transform, dimensiones):
        fila = round(transformacion.f - transform.f)
        ventanas.append(dimensiones[0])
        rgb, scl = capas[item]
        return rgb[:, fila:fila + dimensiones[0], :], scl[fila:fila + dimensiones[0], :]

    monkeypatch.setattr(inventario, '_leer_escena', leer)
    mascara = np.array([[True, True], [True, False], [True, True]])
    monkeypatch.setattr(inventario, '_FILAS_FRANJA', 1, raising=False)
    rgb, metricas = inventario.componer([0, 1], 'EPSG:32715', transformacion, (3, 2), mascara)
    assert ventanas == [1] * 6
    esperado = np.array([[4, 40], [np.nan, np.nan], [14, 12]])
    np.testing.assert_allclose(rgb, np.stack([esperado] * 3), equal_nan=True)
    assert metricas['nubosidad_por_escena'] == pytest.approx([1/2, 1/4])
    assert metricas['nube_media_por_escena'] == pytest.approx(3/8)
    assert metricas['fraccion_nube_composicion'] == pytest.approx(1/5)
    assert metricas['fraccion_pixeles_validos'] == pytest.approx(4/5)
    monkeypatch.setattr(inventario, '_FILAS_FRANJA', 256)
    rgb_completo, metricas_completas = inventario.componer(
        [0, 1], 'EPSG:32715', transformacion, (3, 2), mascara)
    np.testing.assert_allclose(rgb, rgb_completo, equal_nan=True)
    assert metricas == metricas_completas


def test_rejilla_usa_limites_aoi(monkeypatch, tmp_path):
    import json
    from rasterio.warp import transform_bounds

    aoi = box(-89.5, -0.9, -89.49, -0.89)
    ruta = tmp_path / 'data/reference/aoi_san_cristobal.geojson'
    ruta.parent.mkdir(parents=True)
    ruta.write_text(json.dumps(mapping(aoi)))
    config = {'referencias': {'islas': {'san_cristobal': {'bbox': [-90, -1, -89, 0]}},
                              'stac_url': 'url', 'resolucion_m': 10},
              'inventario': {'anio': 2023, 'nube_max': 30}}
    monkeypatch.setattr(inventario, 'ROOT', tmp_path)
    busquedas = []
    monkeypatch.setattr(inventario, 'buscar_escenas', lambda bbox, *args: busquedas.append(bbox) or [0])
    capturado = {}
    def componer(escenas, crs, transformacion, dimensiones, mascara):
        capturado.update(crs=crs, transformacion=transformacion, dimensiones=dimensiones)
        return None, {}
    monkeypatch.setattr(inventario, 'componer', componer)
    inventario.generar_inventario('san_cristobal', config)
    xmin, ymin, xmax, ymax = transform_bounds('EPSG:4326', capturado['crs'], *aoi.bounds, densify_pts=21)
    assert capturado['transformacion'].c == pytest.approx(xmin)
    assert capturado['transformacion'].f == pytest.approx(ymax)
    assert capturado['dimensiones'] == (int(np.ceil((ymax-ymin)/10)), int(np.ceil((xmax-xmin)/10)))
    assert busquedas == [[-90, -1, -89, 0]]


def test_san_cristobal_requiere_aoi(monkeypatch, tmp_path):
    monkeypatch.setattr(inventario, 'ROOT', tmp_path)
    config = {'referencias': {'islas': {'san_cristobal': {'bbox': [0, 0, 1, 1]}}}}
    with pytest.raises(FileNotFoundError, match='AOI de san_cristobal'):
        inventario.generar_inventario('san_cristobal', config)
