from datetime import date

import numpy as np
import pytest

from galapagos_fewshot.olmoearth_piloto import (
    componentes_principales, compuesto_mensual, mascara_qa_numpy,
    resolucion_efectiva, secuencia_causal, verificar_sin_futuro,
)

TEMPORADAS = {'calida': {'inicio': '02-01', 'fin': '05-31'},
              'garua': {'inicio': '06-01', 'fin': '12-31'}}


def test_secuencias_contenidas_en_temporada():
    calida = secuencia_causal(2019, TEMPORADAS['calida'])
    garua = secuencia_causal(2019, TEMPORADAS['garua'])
    assert [fecha.month for fecha in calida] == [2, 3, 4, 5]
    assert [fecha.month for fecha in garua] == [6, 7, 8, 9, 10, 11, 12]
    verificar_sin_futuro(calida, TEMPORADAS['calida'])
    verificar_sin_futuro(garua, TEMPORADAS['garua'])
    with pytest.raises(ValueError):
        verificar_sin_futuro(calida + [date(2019, 6, 1)], TEMPORADAS['calida'])
    with pytest.raises(ValueError):
        verificar_sin_futuro([date(2019, 5, 1)] + garua, TEMPORADAS['garua'])
    with pytest.raises(ValueError):
        verificar_sin_futuro(calida + [date(2020, 2, 1)], TEMPORADAS['calida'])


def test_mascara_qa_rechaza_cada_bit_y_saturacion():
    qa = np.array([0, 1, 2, 4, 8, 16, 32, 0])
    assert mascara_qa_numpy(qa, np.array([0, 0, 0, 0, 0, 0, 0, 1])).tolist() == [True, False, False, False, False, False, True, False]


def test_compuesto_ignora_nubes_y_conserva_nan_sin_observaciones():
    valores = np.array([[[[1., 2.], [7., 8.]]], [[[3., 4.], [9., 10.]]]])
    qa = np.array([[[0, 8]], [[8, 8]]])
    resultado = compuesto_mensual(valores, qa, np.zeros_like(qa))
    np.testing.assert_array_equal(resultado[0, 0], [1., 2.])
    assert np.isnan(resultado[0, 1]).all()


def test_pca_determinista_y_ordenada():
    datos = np.random.default_rng(0).normal(size=(20, 5))
    primero = componentes_principales(datos)
    np.testing.assert_allclose(primero, componentes_principales(datos))
    assert primero.shape == (20, 3)
    np.testing.assert_allclose(primero.mean(axis=0), 0, atol=1e-12)
    assert np.all(np.diff(primero.var(axis=0)) <= 0)


def test_resolucion_efectiva():
    assert resolucion_efectiva(4) == (120, 4)
    with pytest.raises(ValueError):
        resolucion_efectiva(0)


@pytest.mark.parametrize('etapa', ['apertura', 'lectura'])
@pytest.mark.parametrize('persistente', [False, True])
def test_lectura_banda_reintenta_errores_rasterio(monkeypatch, etapa, persistente):
    import time
    from types import SimpleNamespace
    import rasterio
    from rasterio.errors import RasterioIOError
    from rasterio import vrt
    from galapagos_fewshot.olmoearth_piloto import _leer_mes

    nombres = ('blue', 'green', 'red', 'nir08', 'swir16', 'swir22', 'qa_pixel', 'qa_radsat')
    item = SimpleNamespace(assets={nombre: SimpleNamespace(href=nombre) for nombre in nombres})
    intentos = []
    esperas = []

    class Fuente:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Ventana(Fuente):
        def __init__(self, origen, **kwargs):
            pass

        def read(self, *args, **kwargs):
            if etapa == 'lectura' and (persistente or len(intentos) == 1):
                raise RasterioIOError('tile truncado')
            return np.ma.array([[0]])

    def abrir(href):
        intentos.append(href)
        if etapa == 'apertura' and (persistente or len(intentos) == 1):
            raise RasterioIOError('tile truncado')
        return Fuente()

    monkeypatch.setattr(rasterio, 'open', abrir)
    monkeypatch.setattr(vrt, 'WarpedVRT', Ventana)
    monkeypatch.setattr(time, 'sleep', esperas.append)
    argumentos = ([item], None, 'EPSG:4326', 1, {'multiplicador': 1, 'desplazamiento': 0})
    if persistente:
        with pytest.raises(RasterioIOError, match='tile truncado'):
            _leer_mes(*argumentos)
        assert 3 <= len(intentos) <= 5
        assert len(esperas) == len(intentos) - 1
        assert all(a < b for a, b in zip(esperas, esperas[1:]))
    else:
        np.testing.assert_array_equal(_leer_mes(*argumentos), np.zeros((1, 1, 6)))
        assert intentos == ['blue', 'blue', *nombres[1:]]
        assert len(esperas) == 1
