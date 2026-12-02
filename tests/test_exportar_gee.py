import numpy as np
from darwinet.aoi import ROOT, leer_aoi
from darwinet.exportar_gee import BANDAS, crs_aoi, mascara_qa


def test_bandas_y_crs():
    assert BANDAS == ('blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'n_obs', 'land', 'f_soil', 'f_veg', 'f_water')
    assert crs_aoi(leer_aoi(ROOT / 'data/reference/aoi_san_cristobal.geojson')) == 'EPSG:32716'
    assert crs_aoi(leer_aoi(ROOT / 'data/reference/aoi_isabela.geojson')) == 'EPSG:32715'


def test_qa():
    np.testing.assert_array_equal(mascara_qa(np.array([0, 1, 8, 16, 32, 64, 0]), np.array([0, 0, 0, 0, 0, 0, 1])), [True, False, False, False, True, True, False])
