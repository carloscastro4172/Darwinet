from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
import yaml
from shapely.geometry import box, mapping

from darwinet import escena
from galapagos_fewshot import NODATA
from galapagos_fewshot.data import load_scene


def test_exportacion_sintetica(tmp_path, monkeypatch):
    config = yaml.safe_load(Path('configs/base.yaml').read_text())
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/base.yaml').write_text(yaml.safe_dump(config))
    monkeypatch.setattr(escena, 'leer_aoi', lambda ruta: box(-89.5, -0.9, -89.4, -0.8))
    monkeypatch.setattr(escena, 'buscar_escenas', lambda *args: [0, 1, 2])
    monkeypatch.setattr(escena, '_teselas', lambda *args, **kwargs: (['wc'], ['dem']))
    monkeypatch.setattr(escena, 'transform_bounds', lambda *args, **kwargs: (0, 0, 90, 60))
    monkeypatch.setattr(escena, 'transform_geom', lambda *args: mapping(box(0, 0, 60, 60)))

    def leer_escena(item, crs, transformacion, dimensiones):
        valores = np.stack([np.full(dimensiones, 10000 + item * 4000 + banda * 1000, dtype='float32')
                            for banda in range(6)])
        qa = np.zeros(dimensiones, dtype='float32')
        if item == 1:
            qa[0, 0] = 8
        qa[1, 1] = 32
        radsat = np.zeros(dimensiones, dtype='float32')
        if item == 0:
            radsat[0, 1] = 1
        return valores, qa, radsat

    def leer_capa(urls, crs, transformacion, dimensiones):
        if urls == ['dem']:
            return np.array([[2, 0, 2], [2, 2, 2]])
        patron = np.array([[60, 60, 60], [10, 10, 80], [80, 0, 0]])
        return np.tile(patron, (dimensiones[0] // 3, dimensiones[1] // 3))

    monkeypatch.setattr(escena, '_leer_escena', leer_escena)
    monkeypatch.setattr(escena, '_leer_capa', leer_capa)
    ruta = escena.exportar_escena(raiz=tmp_path)
    with rasterio.open(ruta) as raster:
        datos = raster.read()
        assert raster.count == 11
        assert raster.crs.to_epsg() == 32715
        assert raster.shape == (2, 3)
        assert raster.nodata == NODATA
        assert raster.descriptions == (*escena.ASSETS, 'n_obs', 'land', 'f_soil', 'f_veg', 'f_water')
    np.testing.assert_array_equal(datos[:6, 0, 0], [1850, 2125, 2400, 2675, 2950, 3225])
    assert datos[6, 0, 0] == 2
    assert datos[6, 0, 1] == 2  # escena 0 saturada en este píxel: se excluye
    assert datos[7, 0, 0] == 1
    assert datos[7, 0, 1] == 0
    np.testing.assert_array_equal(datos[8:, 0, 0], [33, 22, 22])
    for fila, columna in ((0, 2), (1, 1)):
        assert np.all(datos[:6, fila, columna] == NODATA)
        assert np.all(datos[8:, fila, columna] == NODATA)
        assert datos[6, fila, columna] == datos[7, fila, columna] == 0
    cargada = load_scene(ruta)
    assert cargada.shape == (2, 3)
    np.testing.assert_allclose(cargada.refl[:, 0, 0], datos[:6, 0, 0] / 10000)
    np.testing.assert_allclose(cargada.frac[:, 0, 0], [0.33, 0.22, 0.22])
    assert np.isnan(cargada.refl[:, 0, 2]).all()


def test_busqueda_filtra_plataforma_y_periodo(monkeypatch):
    def item(platform, mes, nube):
        return SimpleNamespace(properties={'platform': platform, 'eo:cloud_cover': nube},
                               datetime=datetime(2023, mes, 15, tzinfo=timezone.utc))
    items = [item('landsat-8', 2, 20), item('landsat-9', 5, 30),
             item('landsat-7', 3, 10), item('landsat-8', 6, 10), item('landsat-9', 4, 31)]
    captura = {}
    class Cliente:
        def search(self, **kwargs):
            captura.update(kwargs)
            return SimpleNamespace(items=lambda: iter(items))
    monkeypatch.setattr(escena.Client, 'open', lambda url: Cliente())
    assert escena.buscar_escenas(box(-89.5, -0.9, -89.4, -0.8), 2023, 30, 'stac') == items[:2]
    assert captura['collections'] == ['landsat-c2-l2']
    assert captura['datetime'] == '2023-02-01/2023-05-31'
