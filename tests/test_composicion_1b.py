import sys
from pathlib import Path

import pytest
from shapely.geometry import box

from galapagos_fewshot.stage1b_config import cargar
from darwinet import composicion_1b as modulo

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg():
    return cargar(ROOT / 'configs/stage1b.yaml')


def test_ventanas(cfg):
    assert modulo.ventana(2025, 'calida', cfg) == ('2025-02-01', '2025-06-01')
    assert modulo.ventana(2025, 'garua', cfg) == ('2025-06-01', '2026-01-01')


def test_temporada_desconocida(cfg):
    with pytest.raises(ValueError, match='temporada'):
        modulo.ventana(2025, 'otra', cfg)


def test_bandas():
    assert modulo.BANDAS == ('blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'n_obs', 'land')


def test_rejilla():
    transformacion, ancho, alto = modulo.rejilla(box(500003, 9999001, 500071, 9999072).bounds, 30)
    assert transformacion.c % 30 == transformacion.f % 30 == 0
    assert transformacion.c <= 500003 and transformacion.f >= 9999072
    assert transformacion.c + ancho * 30 >= 500071
    assert transformacion.f - alto * 30 <= 9999001


def test_plan(cfg):
    entradas = modulo.plan(cfg)
    anios = cfg['composicion']['anios_exportados']
    assert len(entradas) == len(set(entradas)) == len(anios) * len(cfg['islas']['crs']) * len(cfg['composicion']['temporadas'])
    assert {entrada[1] for entrada in entradas} == set(anios)


def test_sin_ejecutar_no_inicializa(cfg, monkeypatch, capsys):
    def prohibido(*args, **kwargs):
        pytest.fail('No se debe inicializar Earth Engine')
    monkeypatch.setattr(modulo.ee, 'Initialize', prohibido)
    monkeypatch.setattr(sys, 'argv', ['composicion_1b'])
    modulo.main()
    assert len(capsys.readouterr().out.strip().splitlines()) == len(cfg['composicion']['anios_exportados']) * len(cfg['islas']['crs']) * len(cfg['composicion']['temporadas'])


def test_exportacion_sintetica(tmp_path, cfg, monkeypatch):
    import numpy as np
    import rasterio

    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/base.yaml').write_text('referencias: {resolucion_m: 10, factor_remuestreo: 3}')
    monkeypatch.setattr(modulo, 'leer_aoi', lambda ruta: box(-89.5, -0.9, -89.499, -0.899))
    monkeypatch.setattr(modulo.ee, 'Initialize', lambda **kwargs: None)
    monkeypatch.setattr(modulo.ee, 'Geometry', lambda geom: geom)
    monkeypatch.setenv('EE_PROJECT', 'test')

    class Coleccion:
        def size(self):
            return self

        def getInfo(self):
            return 7

    monkeypatch.setattr(modulo, 'construir_imagen', lambda *args: (object(), Coleccion()))
    monkeypatch.setattr(modulo, '_descargar', lambda img, crs, tr, win:
                        np.ones((8, int(win.height), int(win.width)), dtype='int16'))
    rutas, conteos = modulo.exportar_todo(cfg, ['san_cristobal'], [2025], ['calida'], tmp_path)
    assert conteos[('san_cristobal', 2025, 'calida')] == 7
    with rasterio.open(rutas[0]) as src:
        datos = src.read()
        assert src.descriptions == modulo.BANDAS
        assert (datos[0] == modulo.NODATA).any()
        assert (datos[6, datos[0] == modulo.NODATA] == 0).all()
    rutas2, conteos2 = modulo.exportar_todo(cfg, ['san_cristobal'], [2025], ['calida'], tmp_path)
    assert rutas2 == rutas and conteos2 == conteos
    assert (tmp_path / 'results/stage1b_exportacion/exportacion.csv').exists()
