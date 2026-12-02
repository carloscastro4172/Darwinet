import numpy as np
import yaml
from pathlib import Path
from darwinet.referencias import mapear_clases, acuerdo_clases, mayoria_30m, calcular_metricas

CONFIG = yaml.safe_load(Path('configs/base.yaml').read_text())['referencias']


def test_mapeo_y_acuerdo():
    wc = mapear_clases(np.array([[10, 60, 80, 50, 95]]), CONFIG['worldcover']['mapeo'])
    esri = mapear_clases(np.array([[2, 8, 1, 5, 1]]), CONFIG['esri']['mapeo'])
    np.testing.assert_array_equal(wc, [[2, 1, 3, 0, 2]])
    np.testing.assert_array_equal(acuerdo_clases(wc, esri), [[2, 1, 3, 0, 0]])


def test_mayoria_exige_cinco_de_nueve_y_no_cuenta_nodata():
    valores = np.array([[1, 1, 1, 2, 2, 0], [1, 1, 2, 2, 3, 0], [3, 3, 0, 3, 3, 0]], dtype='uint8')
    np.testing.assert_array_equal(mayoria_30m(valores, 5), [[1, 0]])


def test_metricas_contabilizan_solo_area():
    wc = np.array([[1, 2, 0], [1, 3, 0], [0, 0, 0]], dtype='uint8')
    esri = np.array([[1, 2, 0], [2, 3, 0], [0, 0, 0]], dtype='uint8')
    a = acuerdo_clases(wc, esri)
    m = calcular_metricas(wc, esri, a, np.array([[1]], dtype='uint8'), np.ones_like(wc, dtype=bool), np.ones((1, 1), dtype=bool), np.zeros_like(wc, dtype=bool), esri)
    assert m['antes_10m']['suelo_roca'] == 1
    assert m['despues_30m']['suelo_roca'] == 1
    assert m['porcentaje_acuerdo'] == 75
    assert m['porcentaje_sin_dato_10m'] == 100 * 6 / 9


def test_metricas_sin_dato_tierra_excluyen_oceano():
    acuerdo = np.array([[0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 0]], dtype='uint8')
    oceano = np.zeros_like(acuerdo, dtype=bool)
    oceano[:, :3] = True
    metricas = calcular_metricas(acuerdo, acuerdo, acuerdo, np.array([[0, 1]], dtype='uint8'),
                                np.ones_like(oceano), np.ones((1, 2), dtype=bool), oceano, acuerdo)
    assert metricas['porcentaje_sin_dato_tierra_10m'] == 100 * 4 / 9
    assert metricas['porcentaje_sin_dato_tierra_30m'] == 0
    assert metricas['porcentaje_sin_dato_tierra_10m'] < metricas['porcentaje_sin_dato_10m']
    assert metricas['porcentaje_sin_dato_tierra_30m'] < metricas['porcentaje_sin_dato_30m']


def test_leer_capa_conserva_cero_y_nan_fuera_de_cobertura(tmp_path):
    import rasterio
    from rasterio.transform import from_origin
    from darwinet.referencias import _leer_capa

    ruta = tmp_path / 'dem.tif'
    transform = from_origin(0, 30, 30, 30)
    with rasterio.open(ruta, 'w', driver='GTiff', height=1, width=2, count=1,
                       dtype='float32', crs='EPSG:32715', transform=transform) as raster:
        raster.write(np.array([[0, 5]], dtype='float32'), 1)
    resultado = _leer_capa([ruta], 'EPSG:32715', from_origin(0, 30, 10, 10), (3, 9))
    np.testing.assert_array_equal(resultado[:, :6], np.tile([0, 0, 0, 5, 5, 5], (3, 1)))
    assert np.isnan(resultado[:, 6:]).all()


def test_flujo_genera_raster_metrica_y_figura(tmp_path, monkeypatch):
    import json
    import rasterio
    from shapely.geometry import Polygon, mapping
    from darwinet.aoi import guardar_aoi
    from darwinet import referencias

    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/base.yaml').write_text(Path('configs/base.yaml').read_text())
    guardar_aoi(mapping(Polygon([(-91.5, -0.5), (-91.4997, -0.5), (-91.4997, -0.4997), (-91.5, -0.4997), (-91.5, -0.5)])), tmp_path / 'data/reference/aoi_isabela.geojson')
    monkeypatch.setattr(referencias, '_teselas', lambda config, bbox: (['wc'], ['esri'], ['dem']))
    monkeypatch.setattr(referencias, '_leer_capa', lambda urls, crs, transform, dimensiones: np.full(dimensiones, {'wc': 10, 'esri': 2, 'dem': 0}[urls[0]], dtype='float32'))
    metricas = referencias.generar_referencias(raiz=tmp_path)
    with rasterio.open(tmp_path / 'data/reference/referencias_isabela_30m.tif') as raster:
        assert raster.res == (30, 30)
        assert set(np.unique(raster.read(1))) <= {0, 2}
        assert np.any(raster.read(1) == 2)
        assert raster.nodata == 0
    assert metricas['porcentaje_acuerdo'] == 100
    assert json.loads((tmp_path / 'results/metrics/referencias_isabela.json').read_text()) == metricas
    assert (tmp_path / 'results/figures/referencias_isabela.png').stat().st_size > 0


def test_mascara_oceano_antes_de_mayoria_y_conteo(tmp_path, monkeypatch):
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    from shapely.geometry import box, mapping
    from darwinet.aoi import guardar_aoi
    from darwinet import referencias

    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/base.yaml').write_text(Path('configs/base.yaml').read_text())
    poligono = mapping(box(-91.5, -0.5003, -91.4997, -0.5))
    guardar_aoi(poligono, tmp_path / 'data/reference/aoi_isabela.geojson')
    monkeypatch.setattr(referencias, '_teselas', lambda config, bbox: (['wc'], ['esri'], ['dem']))

    captura = {}

    def leer(urls, crs, transform, dimensiones):
        if crs is not None:
            captura['mascara'] = geometry_mask([transform_geom('EPSG:4326', crs, poligono)], out_shape=dimensiones, transform=transform, invert=True)
        patrones = {'wc': [80, 80, 60, 80], 'esri': [1, 1, 8, 1], 'dem': [0, 5, 0, np.nan]}
        return np.resize(np.array(patrones[urls[0]], dtype='float32'), dimensiones)

    monkeypatch.setattr(referencias, '_leer_capa', leer)
    mayoria = referencias.mayoria_30m

    def comprobar(acuerdo, umbral):
        captura['acuerdo'] = acuerdo.copy()
        return mayoria(acuerdo, umbral)

    monkeypatch.setattr(referencias, 'mayoria_30m', comprobar)
    metricas = referencias.generar_referencias(raiz=tmp_path)
    acuerdo = captura['acuerdo']
    dem = leer(['dem'], None, None, acuerdo.shape)
    wc = leer(['wc'], None, None, acuerdo.shape)
    dentro = captura['mascara']
    assert np.all(acuerdo[(wc == 80) & (dem == 0)] == 0)
    assert np.any(acuerdo[(wc == 80) & (dem == 5)] == 3)
    assert np.any(acuerdo[(wc == 60) & (dem == 0)] == 1)
    assert np.any(acuerdo[(wc == 80) & np.isnan(dem)] == 3)
    assert metricas['excluidos_oceano_10m'] == int(((wc == 80) & (dem == 0) & dentro).sum())


def test_desglose_sin_dato_y_total():
    wc = np.array([[0, 0, 1], [1, 2, 3], [1, 2, 3]], dtype='uint8')
    esri_crudo = np.array([[10, 4, 8], [2, 2, 1], [8, 2, 1]], dtype='uint8')
    esri = mapear_clases(esri_crudo, CONFIG['esri']['mapeo'])
    acuerdo = acuerdo_clases(wc, esri)
    oceano = np.zeros_like(wc, dtype=bool)
    oceano[1, 2] = True
    acuerdo[oceano] = 0
    mascara = np.ones_like(oceano)
    m = calcular_metricas(wc, esri, acuerdo, np.array([[0]]), mascara, np.ones((1, 1), dtype=bool), oceano, esri_crudo)
    assert [m[f'sin_dato_{causa}_10m'] for causa in ('nube_esri', 'origen', 'desacuerdo')] == [1, 1, 1]
    assert sum(m[f'sin_dato_{causa}_10m'] for causa in ('nube_esri', 'origen', 'desacuerdo')) + m['excluidos_oceano_10m'] == int((acuerdo == 0).sum())
    assert sum(m['antes_10m'].values()) + int((acuerdo == 0).sum()) == mascara.sum()
    assert m['porcentaje_sin_dato_nube_10m'] == 100 / 8


def test_cache_invalida_por_aoi_config_y_regeneracion(tmp_path, monkeypatch):
    from shapely.geometry import box, mapping
    from darwinet.aoi import guardar_aoi
    from darwinet import referencias

    (tmp_path / 'configs').mkdir()
    config_path = tmp_path / 'configs/base.yaml'
    config_path.write_text(Path('configs/base.yaml').read_text())
    aoi = tmp_path / 'data/reference/aoi_prueba.geojson'
    guardar_aoi(mapping(box(-91.5, -0.5003, -91.4997, -0.5)), aoi)
    llamadas = []
    def teselas(config, bbox):
        llamadas.append(1)
        return ['wc'], ['esri'], ['dem']
    monkeypatch.setattr(referencias, '_teselas', teselas)
    monkeypatch.setattr(referencias, '_leer_capa', lambda urls, crs, transform, dimensiones: np.full(dimensiones, {'wc': 10, 'esri': 2, 'dem': 1}[urls[0]]))
    primero = referencias.generar_referencias('prueba', tmp_path)
    assert referencias.generar_referencias('prueba', tmp_path) == primero
    assert len(llamadas) == 1
    config = yaml.safe_load(config_path.read_text())
    config['referencias']['umbral_mayoria'] = 6
    config_path.write_text(yaml.safe_dump(config))
    referencias.generar_referencias('prueba', tmp_path)
    guardar_aoi(mapping(box(-91.5, -0.5004, -91.4997, -0.5)), aoi, sobrescribir=True)
    referencias.generar_referencias('prueba', tmp_path)
    referencias.generar_referencias('prueba', tmp_path, regenerar=True)
    assert len(llamadas) == 4
    (tmp_path / 'results/figures/referencias_prueba.png').unlink()
    referencias.generar_referencias('prueba', tmp_path)
    assert len(llamadas) == 5
