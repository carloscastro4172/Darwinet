import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

from galapagos_fewshot import NODATA
from galapagos_fewshot import dw_descarga_local as dw
from galapagos_fewshot import resolucion_compuestos as rc
from galapagos_fewshot import resolucion_piloto as rp
from galapagos_fewshot.resolucion_disponibilidad import ventanas_del_anio
from galapagos_fewshot.split import block_indices


def ventana(anio, tipo, indice):
    return next(v for v in ventanas_del_anio(anio) if v.tipo == tipo and v.indice == indice)


@pytest.fixture
def isla_sintetica(tmp_path, monkeypatch):
    """Rejilla de 30 m de 4×6 y votos de 10 m de 10×16, con el desfase de una columna y una fila de Fernandina."""
    forma, t30 = (4, 6), from_origin(0, 4 * 30, 30, 30)
    t10 = from_origin(10, 4 * 30 - 10, 10, 10)
    tierra = np.ones(forma, dtype=bool)
    tierra[0, 0] = False
    bx, by = block_indices(forma, t30, 1920)
    claves = np.unique(bx * 1000003 + by)
    perfil30 = dict(driver='GTiff', height=4, width=6, crs='EPSG:32715', transform=t30)
    marzo = ventana(2024, 'mes', 3)
    compuesto = np.full((7, 4, 6), 1000, dtype=np.int16)
    compuesto[6] = 2
    compuesto[:6, 1, 1], compuesto[6, 1, 1] = NODATA, 0  # sin observación
    with rasterio.open(tmp_path / 'compuesto.tif', 'w', count=7, dtype='int16', nodata=NODATA, **perfil30) as r:
        r.write(compuesto)
    votos = np.zeros((108, 10, 16), dtype=np.uint8)
    votos[2 * 9 + 1] = 1  # marzo, clase 1 (vegetación) en todos los píxeles de 10 m
    votos[4 * 9 + 0] = 9  # mayo, agua: no debe contar para marzo
    votos[2 * 9 + 1, 5:8, 5:8] = 0  # la celda de 30 m (2, 2) no recibe votos en marzo
    votos[4 * 9 + 0, 5:8, 5:8] = 0
    with rasterio.open(tmp_path / 'votos.tif', 'w', driver='GTiff', height=10, width=16, count=108, dtype='uint8',
                       crs='EPSG:32715', transform=t10) as r:
        r.write(votos)
    (tmp_path / 'data/interim/dem30').mkdir(parents=True, exist_ok=True)
    for nombre, valor in (('elevacion', 100.0), ('pendiente', 5.0)):
        with rasterio.open(tmp_path / f'data/interim/dem30/isabela_{nombre}.tif', 'w', count=1, dtype='float32', **perfil30) as r:
            r.write(np.full((1, 4, 6), valor, dtype=np.float32))
    monkeypatch.setattr(rp, 'RAIZ', tmp_path)
    monkeypatch.setattr(rp, 'CARPETA_VENTANAS', tmp_path)
    monkeypatch.setattr(rp, 'CARPETA_VOTOS', tmp_path)
    monkeypatch.setattr(rp, 'contexto_isla', lambda isla: {'forma': forma, 'transformada': t30, 'tierra': tierra, 'bloque_m': 1920})
    monkeypatch.setattr(rp, 'claves_de_bloques', lambda isla, grupo: claves)
    monkeypatch.setitem(dw.REJILLAS, 'isabela', (16, 10, 10, 4 * 30 - 10))
    monkeypatch.setattr(dw, 'plan_teselas', lambda isla, anio: [dw.Tesela('votos.tif', Window(0, 0, 16, 10), t10, 'EPSG:32715')])
    monkeypatch.setattr(rc, 'plan_teselas', lambda isla, anio: [rc.Tarea(anio, marzo, dw.Tesela('compuesto.tif', Window(0, 0, 6, 4), t30, 'EPSG:32715'))])
    return marzo
