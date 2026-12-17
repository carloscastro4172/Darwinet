import csv

import numpy as np
import pytest

from galapagos_fewshot.validacion_19d import (
    CIEGO_COLUMNAS,
    CLASES_DW,
    Sesion19D,
    catalogo_wayback,
    inventario_clases,
    intervalo_wilson,
    muestrear_piloto,
    metadatos_wayback,
    preparar_piloto,
    resumir_respuestas,
)


def test_inventario_separa_conteos_crudos_limpios_y_retenidos():
    crudas = np.array([[0, 1, 1, 8, 8, 255]])
    limpias = np.array([[0, 1, 7, 7, 7, 255]])
    validas = np.array([[1, 1, 1, 1, 1, 0]], dtype=bool)
    retenidas = np.array([[1, 1, 0, 1, 0, 0]], dtype=bool)

    filas = inventario_clases(crudas, limpias, validas, retenidas, CLASES_DW)

    por_clase = {fila['clase']: fila for fila in filas}
    assert por_clase['water']['crudo'] == 1
    assert por_clase['trees']['crudo'] == 2
    assert por_clase['bare']['limpio'] == 3
    assert por_clase['bare']['retenido'] == 1
    assert por_clase['snow_and_ice']['presente_para_muestreo'] is False


def test_muestreo_es_estratificado_balanceado_por_bloque_y_no_fuga_particion():
    etiquetas = np.tile(np.array([[0, 1, 2, 0]], dtype=np.uint8), (12, 1))
    confianza = np.linspace(0.1, 0.99, etiquetas.size).reshape(etiquetas.shape)
    retenido = np.ones(etiquetas.shape, dtype=bool)
    grupos = np.repeat(np.array(['entrenamiento', 'validacion', 'prueba']), 16).reshape(12, 4)
    bloques = np.repeat(np.arange(4), 12).reshape(12, 4)

    filas = muestrear_piloto(etiquetas, confianza, retenido, grupos, bloques,
                             ('water', 'trees', 'grass'), n_por_clase=4,
                             controles_por_clase=1, semilla=19)

    primarias = [f for f in filas if f['tipo_caso'] == 'primario']
    controles = [f for f in filas if f['tipo_caso'] == 'control_negativo']
    assert {c: sum(f['clase_dw'] == c for f in primarias) for c in range(3)} == {0: 4, 1: 4, 2: 4}
    assert len(controles) == 3
    assert all(f['clase_candidata'] != CLASES_DW[f['clase_dw']] for f in controles)
    assert all(f['grupo'] == grupos[f['fila'], f['columna']] for f in filas)
    assert all(f['n_h'] <= f['N_h'] and 0 < f['N_h'] for f in filas)


def test_sesion_persiste_y_recupera_respuesta_sin_reetiquetar_no(tmp_path):
    ciego = tmp_path / 'lectura_A_ciega.csv'
    ciego.write_text(
        'point_id,isla,anio,lon,lat,clase_candidata\n'
        'id-1,san_cristobal,2024,-89.5,-0.9,trees\n',
        encoding='utf-8',
    )
    sesion = Sesion19D(ciego, lector_id='A')

    sesion.guardar('no', clase_corregida='water', evidencia='VHR 2024',
                   fuente='Wayback', fecha_adquisicion='2024-07-01')
    recuperada = Sesion19D(ciego, lector_id='A')

    assert recuperada.filas[0]['respuesta'] == 'no'
    assert recuperada.filas[0]['clase_confirmada'] == ''
    assert recuperada.filas[0]['clase_corregida'] == 'water'


def test_respuesta_no_exige_seleccion_dw_explicita_y_excluye_hielo(tmp_path):
    ciego = tmp_path / 'lectura_A_ciega.csv'
    ciego.write_text('point_id,isla,anio,lon,lat,clase_candidata\n'
                     'id-1,san_cristobal,2024,-89.5,-0.9,trees\n', encoding='utf-8')
    sesion = Sesion19D(ciego, lector_id='A')

    with pytest.raises(ValueError, match='seleccione una clase DW'):
        sesion.guardar('no')
    with pytest.raises(ValueError, match='snow_and_ice'):
        sesion.guardar('no', clase_corregida='snow_and_ice')


def test_sesion_elimina_respuesta_actual_y_persiste(tmp_path):
    ciego = tmp_path / 'lectura_A_ciega.csv'
    ciego.write_text('point_id,isla,anio,lon,lat,clase_candidata\n'
                     'id-1,san_cristobal,2024,-89.5,-0.9,trees\n', encoding='utf-8')
    sesion = Sesion19D(ciego, lector_id='A')
    sesion.guardar('si', evidencia='Wayback', anotador='lector')

    sesion.eliminar_respuesta()
    recuperada = Sesion19D(ciego, lector_id='A')

    assert recuperada.filas[0]['respuesta'] == ''
    assert recuperada.filas[0]['clase_confirmada'] == ''
    assert recuperada.filas[0]['fuentes_evidencia'] == ''


def test_crs_sentinel2_se_lee_de_la_rejilla_landsat_original(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import Affine
    import galapagos_fewshot.validacion_19d_interfaz as interfaz

    rejilla = tmp_path / 'landsat.tif'
    with rasterio.open(rejilla, 'w', driver='GTiff', width=1, height=1, count=1,
                       dtype='uint8', crs='EPSG:32716',
                       transform=Affine(30, 0, 200000, 0, -30, 9900000)):
        pass
    monkeypatch.setattr(interfaz, 'RAIZ', tmp_path)

    assert interfaz._crs_landsat({'rejilla': {'raster_landsat': 'landsat.tif'}}) == 'EPSG:32716'


def test_wayback_se_compone_en_una_imagen_estatica_png(tmp_path):
    import io
    from PIL import Image
    from galapagos_fewshot.validacion_19d_interfaz import _imagen_wayback

    buffer = io.BytesIO()
    Image.new('RGB', (256, 256), (30, 90, 140)).save(buffer, format='PNG')

    class Respuesta:
        content = buffer.getvalue()

        @staticmethod
        def raise_for_status():
            pass

    imagen, extent, zoom = _imagen_wayback(
        -89.5, -0.9,
        {'releaseNum': 16453,
         'itemURL': 'https://example.invalid/tile/16453/{level}/{row}/{col}'},
        3, tmp_path, get=lambda *args, **kwargs: Respuesta())

    assert imagen.size == (512, 512)
    assert zoom == 3
    assert extent[0] < 0 < extent[1] and extent[2] < 0 < extent[3]


def test_intervalo_wilson_devuelve_limites_y_no_finge_soporte():
    assert intervalo_wilson(0, 0) == (None, None)
    bajo, alto = intervalo_wilson(5, 10)
    assert bajo == pytest.approx(0.2366, abs=0.001)
    assert alto == pytest.approx(0.7634, abs=0.001)


def test_resumen_excluye_controles_y_no_llama_exactitud_a_la_confirmacion():
    maestro = [
        {'point_id': 'p1', 'tipo_caso': 'primario', 'clase_candidata': 'trees'},
        {'point_id': 'p2', 'tipo_caso': 'primario', 'clase_candidata': 'trees'},
        {'point_id': 'p3', 'tipo_caso': 'primario', 'clase_candidata': 'trees'},
        {'point_id': 'c1', 'tipo_caso': 'control_negativo', 'clase_candidata': 'trees'},
    ]
    respuestas = [
        {'point_id': 'p1', 'clase_candidata': 'trees', 'respuesta': 'si', 'segundos': '10'},
        {'point_id': 'p2', 'clase_candidata': 'trees', 'respuesta': 'indeterminado', 'segundos': '20'},
        {'point_id': 'c1', 'clase_candidata': 'trees', 'respuesta': 'si', 'segundos': '8'},
    ]

    resumen = resumir_respuestas(maestro, respuestas)

    assert resumen['clases']['trees']['n_total'] == 2
    assert resumen['clases']['trees']['tasa_confirmacion'] == 0.5
    assert resumen['clases']['trees']['tasas']['abstencion']['proporcion'] == 0.5
    assert resumen['clases']['trees']['tasas']['rechazo']['proporcion'] == 0
    assert resumen['clases']['trees']['tasas']['rechazo']['ic95_wilson'][0] == 0
    assert resumen['clases']['trees']['tasas']['rechazo']['ic95_wilson'][1] > 0
    assert resumen['controles_negativos']['si'] == 1
    assert 'no es recall ni exactitud global' in resumen['interpretacion']
    assert resumen['estado'] == 'parcial'


def test_metadatos_wayback_usa_fecha_de_adquisicion_y_no_release():
    class Respuesta:
        def raise_for_status(self):
            pass

        def json(self):
            return {'features': [{'attributes': {'SRC_DATE': 20230127, 'SRC_RES': 0.5,
                                                  'SRC_DESC': 'WV02', 'NICE_DESC': 'Maxar'}}]}

    item = {'metadataLayerUrl': 'https://example.invalid/metadata',
            'itemTitle': 'Wayback 2024-12-12'}
    meta = metadatos_wayback(-89.5, -0.9, item, get=lambda *a, **k: Respuesta())

    assert meta['fecha_adquisicion'] == '2023-01-27'
    assert meta['release'] == 'Wayback 2024-12-12'
    assert meta['proveedor'] == 'Maxar'


def test_catalogo_wayback_normaliza_clave_release_y_fecha_del_titulo(tmp_path):
    cache = tmp_path / 'wayback.json'
    cache.write_text('[{"itemTitle":"World Imagery (Wayback 2024-12-12)",'
                     '"itemURL":"https://example.invalid/tile/16453/{level}/{row}/{col}",'
                     '"metadataLayerUrl":"https://example.invalid/metadata"}]', encoding='utf-8')

    items = catalogo_wayback(cache=cache)

    assert items[0]['releaseNum'] == 16453
    assert items[0]['releaseDateLabel'] == '2024-12-12'


def test_paquete_preparado_no_filtra_metadatos_al_csv_ciego(tmp_path, monkeypatch):
    import csv
    import galapagos_fewshot.validacion_19d as etapa
    from rasterio.transform import from_origin

    shape = (12, 12)
    etiquetas = np.tile(np.array([[0, 1, 7] * 4], dtype=np.uint8), (12, 1))
    confianza = np.linspace(.1, .99, etiquetas.size).reshape(shape)
    data = {'filtradas': etiquetas, 'crudas': etiquetas.copy(), 'confianza': confianza,
            'retenidas': np.ones(shape, dtype=bool),
            'grupos': np.full(shape, 'entrenamiento'),
            'bloques': np.repeat(np.arange(3), 48).reshape(shape),
            'transform': from_origin(200000, 9900000, 30, 30), 'crs': 'EPSG:32716',
            'inventario': [], 'hashes': {'model': 'sha256'}}
    config = {'isla': 'san_cristobal', 'anio': 2024, 'semilla': 19,
              'muestras_por_clase': 20, 'controles_negativos_por_clase': 1,
              'submuestra_revision_independiente': .2, 'clases': list(CLASES_DW),
              'salidas': {'datos': 'data/piloto', 'metricas': 'results/piloto.json'}}
    monkeypatch.setattr(etapa, 'RAIZ', tmp_path)
    monkeypatch.setattr(etapa, 'cargar_configuracion', lambda *_: config)
    monkeypatch.setattr(etapa, '_validar_rejilla', lambda _: data)

    resultado = preparar_piloto()

    with (resultado['directorio'] / 'tabla_maestra.csv').open(encoding='utf-8', newline='') as archivo:
        maestro = list(csv.DictReader(archivo))
    with (resultado['directorio'] / 'lectura_A_ciega.csv').open(encoding='utf-8', newline='') as archivo:
        ciego = csv.DictReader(archivo)
        filas_ciegas = list(ciego)
        assert tuple(ciego.fieldnames) == CIEGO_COLUMNAS
    assert sum(f['tipo_caso'] == 'primario' for f in maestro) == 60
    assert sum(f['tipo_caso'] == 'control_negativo' for f in maestro) == 3
    assert len(filas_ciegas) == len(maestro)
    assert all('confianza' not in f and 'grupo' not in f for f in filas_ciegas)


def test_indices_espectrales_usan_la_misma_escala_en_ambos_sensores():
    from galapagos_fewshot.validacion_19d_interfaz import indices_espectrales

    bandas = {nombre: np.full((2, 2), valor) for nombre, valor in {
        'blue': .1, 'green': .2, 'red': .1, 'nir': .3, 'nir_index': .25,
        'swir1': .2, 'swir2': .15,
    }.items()}
    indices = indices_espectrales(bandas)

    assert indices['NDVI'][0, 0] == pytest.approx(.4285714)
    assert indices['NDWI'][0, 0] == pytest.approx(-.1111111)
    assert indices['MNDWI'][0, 0] == pytest.approx(0)
    assert indices['NDBI'][0, 0] == pytest.approx(-.1111111)
    assert indices['NDMI'][0, 0] == pytest.approx(.1111111)
