import numpy as np
import rasterio
from rasterio.transform import from_origin

from darwinet.inventario_1b import cobertura, leer_compuesto, rgb


def test_cobertura_solo_tierra(tmp_path):
    ruta = tmp_path / 'data/interim/1b'
    ruta.mkdir(parents=True)
    datos = np.ones((8, 2, 3), dtype='int16')
    datos[6] = [[3, 2, 5], [0, 3, 4]]
    datos[7] = [[1, 1, 0], [1, 1, 0]]
    with rasterio.open(ruta / 'isla_2020_calida.tif', 'w', driver='GTiff',
                       height=2, width=3, count=8, dtype='int16', nodata=-32768,
                       transform=from_origin(1, 2, 1, 1)) as dst:
        dst.write(datos)
    fila = cobertura(tmp_path, ['isla'], [2020], ['calida']).iloc[0]
    assert fila.pixeles_tierra == 4
    assert fila.fraccion_con_min_obs == 0.5


def test_rgb_normalizado_y_nodata(tmp_path):
    ruta = tmp_path / 'data/interim/1b'
    ruta.mkdir(parents=True)
    datos = np.tile(np.array([[0, 100], [200, -32768]], dtype='int16'), (8, 1, 1))
    with rasterio.open(ruta / 'isla_2020_calida.tif', 'w', driver='GTiff',
                       height=2, width=2, count=8, dtype='int16', nodata=-32768,
                       transform=from_origin(1, 2, 1, 1)) as dst:
        dst.write(datos)
    imagen = rgb(leer_compuesto('isla', 2020, 'calida', tmp_path))
    assert np.nanmin(imagen) >= 0 and np.nanmax(imagen) <= 1
    assert np.isnan(imagen[1, 1]).all()


def test_compuesto_ausente(tmp_path):
    fila = cobertura(tmp_path, ['isla'], [2020], ['garua']).iloc[0]
    assert np.isnan(fila.pixeles_tierra)
    assert np.isnan(fila.fraccion_con_min_obs)
    assert leer_compuesto('isla', 2020, 'garua', tmp_path) is None
