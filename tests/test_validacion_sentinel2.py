import csv
from types import SimpleNamespace

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from galapagos_fewshot import validacion_sentinel2 as s2
from galapagos_fewshot.validacion_etiquetar import SesionEtiquetado


def test_indices_y_compuesto():
    a = np.array([[[.1, .1]], [[.2, .2]], [[.3, .3]], [[.5, .5]]], dtype='float32')
    b = a * 2
    mediana, n = s2.componer([(a, np.array([[4, 8]])), (b, np.array([[4, 4]]))], (1, 2))
    np.testing.assert_allclose(mediana[:, 0, 0], a[:, 0, 0] * 1.5)
    np.testing.assert_allclose(mediana[:, 0, 1], b[:, 0, 1])
    np.testing.assert_array_equal(n, [[2, 1]])
    ndvi, ndwi = s2.indices(a)
    assert ndvi[0, 0] == pytest.approx(.25)
    assert ndwi[0, 0] == pytest.approx(-3 / 7)
    vacio, cuenta = s2.componer([], (2, 2))
    assert np.isnan(vacio).all() and not cuenta.any()
    for clase in s2.SCL_INVALIDO:
        _, cuenta = s2.componer([(a, np.full((1, 2), clase))], (1, 2))
        assert not cuenta.any()


def test_lectura_raster_escala_offset_y_scl(tmp_path):
    assets = {}
    for nombre in (*s2.BANDAS, 'SCL'):
        ruta = tmp_path / f'{nombre}.tif'
        datos = np.full((8, 8), 4 if nombre == 'SCL' else 2000, dtype='uint16')
        with rasterio.open(ruta, 'w', driver='GTiff', width=8, height=8, count=1, dtype='uint16', crs='EPSG:32715', transform=from_origin(499960, 10000040, 10, 10), nodata=0) as dst:
            dst.write(datos, 1)
        assets[nombre] = SimpleNamespace(href=str(ruta), extra_fields={'raster:bands': [{'scale': .0001, 'offset': -.1}]})
    bandas, scl = s2._leer_escena(SimpleNamespace(assets=assets), -93, 0, 40)
    np.testing.assert_allclose(bandas, .1, atol=1e-6)
    assert (scl == 4).all()


def test_stac_cache_sin_red(tmp_path, monkeypatch):
    import pystac_client
    llamadas = []
    item = SimpleNamespace(id='a', properties={'eo:cloud_cover': 5})
    def abrir(*args, **kwargs):
        llamadas.append(1)
        return SimpleNamespace(search=lambda **kw: SimpleNamespace(items=lambda: [item]))
    monkeypatch.setattr(pystac_client.Client, 'open', abrir)
    monkeypatch.setattr(s2, '_leer_escena', lambda *a: (np.ones((4, 4, 4)), np.full((4, 4), 4)))
    config = {'anio': 2024, 'lado_m': 40, 'cloud_max': 30, 'max_escenas': 10, 'hilos': 2}
    a, n = s2.compuesto_punto('P1', -91., -1., config, tmp_path)
    b, m = s2.compuesto_punto('P1', -91., -1., config, tmp_path)
    assert len(llamadas) == 1
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(n, m)
    s2.compuesto_punto('P1', -91., -1., {**config, 'cloud_max': 20}, tmp_path)
    assert len(llamadas) == 2


def test_csv_antiguo_y_visibilidad(tmp_path):
    ruta = tmp_path / 'puntos.csv'
    campos = ['point_id', 'lon', 'lat', 'clase_real', 'fuente_vhr', 'notas']
    with ruta.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos); w.writeheader()
        w.writerow(dict(point_id='P1', lon='-91', lat='-1'))
    salida = tmp_path / 'puntos_etiquetado.csv'
    with salida.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos); w.writeheader()
        w.writerow(dict(point_id='P1', lon='-91', lat='-1', clase_real='1'))
    sesion = SesionEtiquetado(ruta)
    assert sesion.filas[0]['s2_visible'] == 'false'
    sesion.guardar(2, s2_visible=True)
    assert SesionEtiquetado(ruta).filas[0]['s2_visible'] == 'true'


def test_fallo_s2_conserva_esri_y_registra_invisible(tmp_path, monkeypatch):
    import IPython.display
    from PIL import Image
    from galapagos_fewshot import validacion_etiquetar as e
    ruta = tmp_path / 'puntos_ciegos_isabela.csv'
    with ruta.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['point_id', 'lon', 'lat', 'clase_real', 'fuente_vhr', 'notas'])
        w.writeheader()
        w.writerow(dict(point_id='P1', lon='-91', lat='-1'))
    widgets, figuras = [], []
    monkeypatch.setattr(IPython.display, 'display', widgets.append)
    monkeypatch.setattr(IPython.display, 'clear_output', lambda **kw: None)
    monkeypatch.setattr(e, 'imagen_centrada', lambda *args: (Image.new('RGB', (10, 10)), 17))
    def fallo(*args):
        raise OSError('sin red')
    monkeypatch.setattr(e, 'compuesto_punto', fallo)
    monkeypatch.setattr(e.plt, 'show', lambda: figuras.append(e.plt.gcf()))
    e.lanzar_etiquetador(directorio=tmp_path, cache=tmp_path / 'cache')
    assert len(figuras[0].axes) == 5
    assert 'sin observación limpia 2024' in figuras[0].axes[1].texts[0].get_text()
    widgets[0].children[7].children[0].click()
    assert SesionEtiquetado(ruta).filas[0]['s2_visible'] == 'false'
    e.plt.close('all')


def test_limite_escenas_y_cache_cambia_con_limite(tmp_path, monkeypatch):
    import pystac_client
    items = [SimpleNamespace(id=str(i), properties={'eo:cloud_cover': i}) for i in (9, 2, 5)]
    monkeypatch.setattr(pystac_client.Client, 'open', lambda *a, **kw: SimpleNamespace(
        search=lambda **kw: SimpleNamespace(items=lambda: items)))
    leidas = []
    def leer(item, *args):
        leidas.append(int(item.id))
        return np.full((4, 4, 4), int(item.id)), np.full((4, 4), 4)
    monkeypatch.setattr(s2, '_leer_escena', leer)
    config = {'anio': 2024, 'lado_m': 40, 'cloud_max': 30, 'max_escenas': 2, 'hilos': 2}
    mediana, cuenta = s2.compuesto_punto('P', -91., -1., config, tmp_path)
    assert sorted(leidas) == [2, 5]
    assert np.all(mediana == 3.5) and np.all(cuenta == 2)
    s2.compuesto_punto('P', -91., -1., {**config, 'max_escenas': 1}, tmp_path)
    assert leidas.count(2) == 2 and 9 not in leidas


def test_precarga_reanuda_y_continua_tras_error(tmp_path, monkeypatch):
    ruta = tmp_path / 'ciego.csv'
    ruta.write_text('point_id,lon,lat\nP1,-91,-1\nP2,-91,-1\nP3,-91,-1\n')
    config = {'anio': 2024, 'lado_m': 40, 'cloud_max': 30, 'max_escenas': 2, 'hilos': 2}
    cache = tmp_path / 'cache'
    cache.mkdir()
    np.savez_compressed(cache / 'P1.npz', anio=2024, lado_m=40, cloud_max=30,
                        max_escenas=2, lon=-91., lat=-1., reflectancia=np.ones((4, 4, 4)), n_obs=np.ones((4, 4)))
    llamadas = []
    def compuesto(pid, *args):
        llamadas.append(pid)
        if pid == 'P2':
            raise OSError('sin red')
    monkeypatch.setattr(s2, 'compuesto_punto', compuesto)
    fallidos = s2.precargar_csv(ruta, config, cache, 2)
    assert sorted(llamadas) == ['P2', 'P3']
    assert fallidos == [('P2', 'sin red')]


def test_compuesto_temporal_guarda_ventana_y_fechas(tmp_path, monkeypatch):
    import pystac_client
    items = [SimpleNamespace(id='S2_A', properties={'datetime': '2024-03-01T00:00:00Z', 'eo:cloud_cover': 4})]
    llamadas = []
    monkeypatch.setattr(pystac_client.Client, 'open', lambda *a, **kw: SimpleNamespace(
        search=lambda **kw: SimpleNamespace(items=lambda: items)))
    monkeypatch.setattr(s2, '_leer_escena', lambda *a: (np.ones((4, 4, 4), dtype='float32'), np.full((4, 4), 4)))
    cfg = {'lado_m': 40, 'cloud_max': 30, 'max_escenas': 10}
    ventana = {'inicio': '01-01', 'fin': '05-31'}
    a = s2.compuesto_temporada('P1', -91., -1., 2024, 'calida', ventana, cfg, tmp_path)
    b = s2.compuesto_temporada('P1', -91., -1., 2024, 'calida', ventana, cfg, tmp_path)
    assert a['escenas'][0]['id'] == 'S2_A'
    assert a['escenas'][0]['datetime'] == '2024-03-01T00:00:00Z'
    np.testing.assert_array_equal(a['n_obs'], b['n_obs'])
    s2.compuesto_temporada('P1', -91., -1., 2024, 'garua', {'inicio': '06-01', 'fin': '12-31'}, cfg, tmp_path)
    assert len(list(tmp_path.glob('*.npz'))) == 2
