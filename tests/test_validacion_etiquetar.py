import csv
import io
import math

import numpy as np
from PIL import Image
import pytest

from galapagos_fewshot import validacion_etiquetar as e


def jpeg(imagen):
    f = io.BytesIO()
    imagen.save(f, format='PNG')
    return f.getvalue()


class Respuesta:
    def __init__(self, contenido):
        self.content = contenido

    def raise_for_status(self):
        pass


def test_coordenadas_y_centro(tmp_path):
    # z=2: fórmula Mercator aplicada a (-90, 0) y (-90, -1).
    assert e.coordenadas_tesela(-90, 0, 2) == pytest.approx((1, 2))
    x, y = e.coordenadas_tesela(-90, -1, 2)
    assert (x, y) == pytest.approx((1, 2.011111675), abs=1e-8)
    assert e.lonlat_tesela(x, y, 2) == pytest.approx((-90, -1))
    lon, lat, z = -91.25, -0.75, 10
    x, y = e.coordenadas_tesela(lon, lat, z)
    def descarga(url, timeout):
        partes = url.split('/')
        ty, tx = int(partes[-2]), int(partes[-1])
        a = np.zeros((256, 256, 3), dtype=np.uint8)
        a[:, :, 0] = np.arange(256, dtype=np.uint8)
        if tx == math.floor(x) and ty == math.floor(y):
            px, py = int((x % 1) * 256), int((y % 1) * 256)
            a[max(0, py-3):py+4, max(0, px-3):px+4] = (255, 255, 0)
        return Respuesta(jpeg(Image.fromarray(a)))
    imagen, usado = e.imagen_centrada(lon, lat, z, tmp_path, descarga)
    assert usado == z
    assert np.asarray(imagen)[256, 256, 1] > 200


def test_placeholder_baja_zoom(tmp_path):
    imagen = Image.fromarray(np.tile(np.arange(256, dtype=np.uint8), (256, 1)).astype('uint8')).convert('RGB')
    datos = jpeg(imagen)
    def descarga(url, timeout):
        if '/18/' in url:
            # Imagen válida con exactamente 2521 bytes.
            return Respuesta(datos[:2521] if len(datos) >= 2521 else datos + b'\0' * (2521 - len(datos)))
        return Respuesta(datos)
    _, zoom = e.imagen_centrada(-91, -1, 18, tmp_path, descarga)
    assert zoom == 17


def test_cache(tmp_path):
    a = np.zeros((256, 256, 3), dtype=np.uint8)
    a[:, :, 0] = np.arange(256, dtype=np.uint8)
    llamadas = []
    def descarga(url, timeout):
        llamadas.append(url)
        return Respuesta(jpeg(Image.fromarray(a)))
    e.tesela(17, 10, 20, tmp_path, descarga)
    e.tesela(17, 10, 20, tmp_path, descarga)
    assert len(llamadas) == 1


def archivo(tmp_path, extra=None):
    ruta = tmp_path / 'puntos_ciegos_isabela.csv'
    columnas = ['point_id', 'lon', 'lat', 'clase_real', 'fuente_vhr', 'notas'] + ([extra] if extra else [])
    with ruta.open('w', newline='') as f:
        escritor = csv.DictWriter(f, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerow(dict(point_id='P1', lon='-91', lat='-1'))
        escritor.writerow(dict(point_id='P2', lon='-91.1', lat='-1.1'))
    return ruta


def test_guardar_reanudar_corregir_borrar(tmp_path, monkeypatch):
    ruta = archivo(tmp_path)
    s = e.SesionEtiquetado(ruta)
    reemplazos = []
    reemplazar = e.os.replace
    def observar(origen, destino):
        assert e.Path(origen).parent == e.Path(destino).parent
        reemplazos.append((origen, destino))
        reemplazar(origen, destino)
    monkeypatch.setattr(e.os, 'replace', observar)
    s.guardar(1, 'Esri World Imagery', 'nota')
    assert len(reemplazos) == 1
    s = e.SesionEtiquetado(ruta)
    assert s.indice == 1 and s.filas[0]['notas'] == 'nota'
    with pytest.raises(ValueError):
        s.guardar(5)
    s.indice = 0
    s.guardar(3, 'Google Earth', 'corregida')
    assert e.SesionEtiquetado(ruta).filas[0]['clase_real'] == '3'
    s.guardar(None)
    assert e.SesionEtiquetado(ruta).filas[0]['clase_real'] == ''
    with s.salida.open() as f:
        assert set(csv.DictReader(f).fieldnames) == e.COLUMNAS | {'s2_visible'}


@pytest.mark.parametrize('extra', ['estrato', 'clase_dw', 'clase_modelo', 'prediccion'])
def test_rechaza_columnas_no_ciegas(tmp_path, extra):
    with pytest.raises(ValueError, match='ciego'):
        e.SesionEtiquetado(archivo(tmp_path, extra))


def test_avance_automatico_y_navegacion(tmp_path, monkeypatch):
    import IPython.display

    archivo(tmp_path)
    vistas = []
    monkeypatch.setattr(IPython.display, 'display', vistas.append)
    monkeypatch.setattr(IPython.display, 'clear_output', lambda **kwargs: None)
    monkeypatch.setattr(e, 'compuesto_punto', lambda *args: (np.full((4, 4, 4), 0.2), np.ones((4, 4), dtype=int)))
    monkeypatch.setattr(e, 'imagen_centrada', lambda *args: (Image.new('RGB', (10, 10)), 17))
    monkeypatch.setattr(e.plt, 'show', lambda: e.plt.close('all'))
    e.lanzar_etiquetador(directorio=tmp_path, cache=tmp_path / 'cache')
    _, estado, _, _, _, aviso, _, clases, _, _, botones = vistas[0].children

    clases.children[0].click()
    assert 'P2' in estado.value
    botones.children[0].click()
    assert 'P1' in estado.value
    botones.children[3].click()
    assert 'P1' in estado.value
    clases.children[1].click()
    assert 'P2' in estado.value
    clases.children[2].click()
    assert 'P2' in estado.value
    assert 'Etiquetado completo' in aviso.value

    botones.children[0].click()
    botones.children[3].click()
    botones.children[1].click()
    clases.children[2].click()
    assert 'P1' in estado.value


def test_s2_en_curso_no_bloquea_esri_ni_etiquetado(tmp_path, monkeypatch):
    import threading
    import IPython.display

    ruta = archivo(tmp_path)
    liberado = threading.Event()
    vistas, figuras = [], []
    monkeypatch.setattr(IPython.display, 'display', vistas.append)
    monkeypatch.setattr(IPython.display, 'clear_output', lambda **kw: None)
    monkeypatch.setattr(e, 'leer_cache', lambda *args: None)
    def lento(*args):
        liberado.wait(5)
        return np.full((4, 4, 4), .2), np.ones((4, 4))
    monkeypatch.setattr(e, 'compuesto_punto', lento)
    monkeypatch.setattr(e, 'imagen_centrada', lambda *args: (Image.new('RGB', (10, 10)), 17))
    monkeypatch.setattr(e.plt, 'show', lambda: figuras.append(e.plt.gcf()))
    try:
        e.lanzar_etiquetador(directorio=tmp_path, cache=tmp_path / 'cache')
        assert figuras[0].axes[1].texts[0].get_text() == 'cargando…'
        vistas[0].children[7].children[0].click()
        assert e.SesionEtiquetado(ruta).filas[0]['s2_visible'] == 'false'
    finally:
        liberado.set()
        e.plt.close('all')
