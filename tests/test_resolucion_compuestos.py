import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from rasterio.windows import Window
from rasterio.windows import transform as transformar_ventana

from galapagos_fewshot import NODATA
from galapagos_fewshot import dw_descarga_local as dw
from galapagos_fewshot import resolucion_compuestos as rc


def trozo_sintetico(tesela, trozo, sin_dato=((0, 0),)):
    datos = np.full((7, int(trozo.height), int(trozo.width)), 500, dtype=np.int16)
    datos[6] = 2
    for fila, columna in sin_dato:
        datos[:6, fila, columna] = NODATA
        datos[6, fila, columna] = 0
    with MemoryFile() as memoria:
        with memoria.open(driver='GTiff', width=trozo.width, height=trozo.height, count=7, dtype='int16',
                          crs=tesela.crs, transform=transformar_ventana(trozo, tesela.transformada)) as raster:
            raster.write(datos)
        return memoria.read()


@pytest.fixture
def tesela_pequena(monkeypatch):
    tesela = dw.Tesela('', Window(0, 0, 5, 4), from_origin(0, 4, 1, 1), 'EPSG:32715')
    monkeypatch.setattr(rc, 'rejilla_30m', lambda isla: tesela)
    return tesela


def test_cada_ventana_tiene_su_archivo(tesela_pequena):
    nombres = [t.tesela.nombre for t in rc.plan_teselas('san_cristobal', 2024)]
    assert len(nombres) == len(set(nombres)) == 29
    assert 'landsat_mes03_san_cristobal_2024.tif' in nombres


@pytest.mark.parametrize('anio,esperadas', [(2018, 18), (2022, 18), (2023, 29)])
def test_movil_que_cruza_anios_fuera_del_piloto_no_se_planea(tesela_pequena, anio, esperadas):
    assert len(rc.plan_teselas('san_cristobal', anio)) == esperadas


def test_descripciones_de_bandas(tesela_pequena):
    ventana = next(t.ventana for t in rc.plan_teselas('san_cristobal', 2024) if t.ventana.tipo == 'trimestre')
    assert rc.descripciones(ventana)[0] == 'trimestre01_blue' and rc.descripciones(ventana)[6] == 'trimestre01_n_obs'


def test_contrato_nodata():
    bueno = np.full((7, 2, 2), 500, dtype=np.int16)
    bueno[6] = 1
    bueno[:6, 0, 0], bueno[6, 0, 0] = NODATA, 0
    assert rc.contrato_cumplido(bueno)
    reflectancia_cero = bueno.copy()
    reflectancia_cero[:6, 0, 0] = 0
    assert not rc.contrato_cumplido(reflectancia_cero)
    nodata_con_obs = bueno.copy()
    nodata_con_obs[6, 0, 0] = 1
    assert not rc.contrato_cumplido(nodata_con_obs)
    parcial = bueno.copy()
    parcial[0, 1, 1] = NODATA
    assert not rc.contrato_cumplido(parcial)


def test_descarga_reanuda_y_no_repite(tesela_pequena, tmp_path, monkeypatch):
    llamadas = []
    monkeypatch.setattr(dw, '_descargar_trozo', lambda imagen, tesela, trozo: llamadas.append(trozo) or trozo_sintetico(tesela, trozo))
    pendientes = rc.faltantes(tmp_path, 'isabela', [2024])
    assert len(pendientes) == 29
    assert rc.descargar_tesela(None, pendientes[0], tmp_path, workers=1) is True
    assert len(rc.faltantes(tmp_path, 'isabela', [2024])) == 28
    antes = len(llamadas)
    assert rc.descargar_tesela(None, pendientes[0], tmp_path, workers=1) is False
    assert len(llamadas) == antes


def test_tesela_corrupta_se_respalda_y_se_rehace(tesela_pequena, tmp_path, monkeypatch):
    monkeypatch.setattr(dw, '_descargar_trozo', lambda imagen, tesela, trozo: trozo_sintetico(tesela, trozo))
    tarea = rc.faltantes(tmp_path, 'isabela', [2024])[0]
    destino = tmp_path / tarea.tesela.nombre
    destino.write_bytes(b'no es un tiff')
    assert rc.descargar_tesela(None, tarea, tmp_path, workers=1) is True
    assert (tmp_path / (destino.name + '.corrupto')).read_bytes() == b'no es un tiff'
    assert rc.tesela_valida(tmp_path, tarea)


def test_trozo_que_incumple_el_contrato_se_rechaza(tesela_pequena, tmp_path, monkeypatch):
    def con_reflectancia_cero(imagen, tesela, trozo):
        datos = np.zeros((7, int(trozo.height), int(trozo.width)), dtype=np.int16)
        with MemoryFile() as memoria:
            with memoria.open(driver='GTiff', width=trozo.width, height=trozo.height, count=7, dtype='int16',
                              crs=tesela.crs, transform=transformar_ventana(trozo, tesela.transformada)) as raster:
                raster.write(datos)
            return memoria.read()
    monkeypatch.setattr(dw, '_descargar_trozo', con_reflectancia_cero)
    tarea = rc.faltantes(tmp_path, 'isabela', [2024])[0]
    with pytest.raises(ValueError, match='contrato'):
        rc.descargar_tesela(None, tarea, tmp_path, workers=1)
    assert not list(tmp_path.glob('*.tif'))


def test_trozos_cubren_la_tesela_sin_solaparse(tesela_pequena, monkeypatch):
    monkeypatch.setattr(rc, 'LADO_TROZO', 2)
    area = sum(int(t.width) * int(t.height) for t in rc.trozos(tesela_pequena))
    assert area == 5 * 4 and len(rc.trozos(tesela_pequena)) == 6


def test_trozo_bajo_el_limite_de_48_mb():
    assert rc.LADO_TROZO ** 2 * 7 * np.dtype('int16').itemsize < rc.LIMITE_BYTES


def test_trozos_sin_tierra_no_se_descargan_y_quedan_sin_dato(tesela_pequena, tmp_path, monkeypatch):
    monkeypatch.setattr(rc, 'LADO_TROZO', 2)
    pedidos = []
    monkeypatch.setattr(dw, '_descargar_trozo', lambda imagen, tesela, trozo: pedidos.append(trozo) or trozo_sintetico(tesela, trozo, sin_dato=()))
    tierra = np.zeros((4, 5), dtype=bool)
    tierra[0, 0] = True
    tarea = rc.faltantes(tmp_path, 'isabela', [2024])[0]
    assert rc.descargar_tesela(None, tarea, tmp_path, workers=1, tierra=tierra) is True
    assert len(pedidos) == 1 and (pedidos[0].col_off, pedidos[0].row_off) == (0, 0)
    with rasterio.open(tmp_path / tarea.tesela.nombre) as raster:
        datos = raster.read()
    assert (datos[:6, :, 2:] == NODATA).all() and (datos[6, :, 2:] == 0).all()
    assert (datos[6, :2, :2] == 2).all()


def test_error_de_tasa_se_reintenta_con_espera_creciente(tesela_pequena, monkeypatch):
    esperas, intentos = [], []
    def inestable(imagen, tesela, trozo):
        intentos.append(1)
        if len(intentos) < 3:
            raise rc.requests.HTTPError('429 Too Many Requests')
        return b'ok'
    monkeypatch.setattr(dw, '_descargar_trozo', inestable)
    assert rc.descargar_trozo_con_espera(None, tesela_pequena, Window(0, 0, 1, 1), dormir=esperas.append) == b'ok'
    assert esperas == [rc.ESPERA_BASE_S, rc.ESPERA_BASE_S * 2]


def test_error_persistente_se_propaga(tesela_pequena, monkeypatch):
    def siempre_falla(imagen, tesela, trozo):
        raise rc.requests.HTTPError('429')
    monkeypatch.setattr(dw, '_descargar_trozo', siempre_falla)
    with pytest.raises(rc.requests.HTTPError):
        rc.descargar_trozo_con_espera(None, tesela_pequena, Window(0, 0, 1, 1), dormir=lambda s: None)
