import csv

import numpy as np
import pytest

from galapagos_fewshot.validacion_19c_piloto import (
    CLASES_19C,
    estrato_piloto,
    resumen_lecturas,
    seleccionar_estratificado,
    resumen_diseno_piloto,
    validar_ciego,
    enlace_wayback,
)


def test_estrato_piloto_prioriza_clases_y_entropia():
    np.testing.assert_array_equal(
        estrato_piloto(np.array([6, 4, 1, 2, 5, 7]), np.full(6, 255), np.array([.1, .1, .1, .1, .1, .9]), .8)[0],
        ['built_directo', 'crops_directo', 'trees', 'grass', 'shrub_and_scrub', 'ambiguo'],
    )


def test_estratos_incluyen_candidatos_dw_de_omision():
    estratos, origen = estrato_piloto(np.array([7, 7, 1]), np.array([6, 4, 255]), np.array([.1, .1, .1]), .8)
    np.testing.assert_array_equal(estratos, ['built_omision_dw', 'crops_omision_dw', 'trees'])
    np.testing.assert_array_equal(origen, ['omision_dw', 'omision_dw', 'v3_directa'])


def test_precedencia_fija_entre_candidatos_directos_y_omisiones():
    estratos, origen = estrato_piloto(
        np.array([6, 4, 7, 7]), np.array([4, 6, 6, 4]), np.full(4, .1), .8)
    np.testing.assert_array_equal(estratos, ['built_directo', 'crops_directo', 'built_omision_dw', 'crops_omision_dw'])
    np.testing.assert_array_equal(origen, ['v3_directa', 'v3_directa', 'omision_dw', 'omision_dw'])


def test_muestra_simple_sin_reemplazo_y_probabilidades():
    estratos = np.array(['built'] * 8 + ['crops'] * 3 + ['grass'] * 2)
    seleccion, resumen = seleccionar_estratificado(estratos, {'built': 4, 'crops': 5, 'grass': 1}, 42)
    assert len(set(seleccion)) == 8
    assert resumen['built']['N_h'] == 8 and resumen['built']['n_h'] == 4
    assert resumen['built']['pi'] == .5
    assert resumen['crops']['n_h'] == 3 and resumen['crops']['pi'] == 1
    assert resumen['grass']['n_h'] == 1
    assert seleccionar_estratificado(estratos, {'built': 4, 'crops': 5, 'grass': 1}, 42)[0] == seleccion


def test_validar_ciego_no_acepta_auxiliares_ni_clases_invalidas(tmp_path):
    path = tmp_path / 'pilot.csv'
    path.write_text('point_id,isla,lon,lat,estrato\nA,fernandina,-91,-1,built\n')
    with pytest.raises(ValueError, match='ciego'):
        validar_ciego(path)
    path.write_text('point_id,isla,anio,lon,lat,enlace_wayback\nA,fernandina,2024,-91,-1,https://livingatlas.arcgis.com/wayback/\n')
    assert validar_ciego(path) == ['A']


def test_enlace_wayback_centrado_y_valida_coordenadas():
    assert enlace_wayback(-91.25, -1.5).endswith('#mapCenter=-91.250000,-1.500000,18')
    with pytest.raises(ValueError):
        enlace_wayback(0, 86)


def test_resumen_lecturas_no_inventa_si_falta_lector():
    assert resumen_lecturas([], [], CLASES_19C)['estado'] == 'pendiente_dos_lecturas'


def test_resumen_lecturas_kappa_y_abstencion():
    a = [dict(point_id=str(i), clase_real=clase, segundos='20') for i, clase in enumerate(['built', 'built', 'mixto', 'indeterminado'])]
    b = [dict(point_id=str(i), clase_real=clase, segundos='40') for i, clase in enumerate(['built', 'crops', 'mixto', 'indeterminado'])]
    result = resumen_lecturas(a, b, CLASES_19C)
    assert result['estado'] == 'analizado_descriptivo'
    assert result['cohen_kappa'] == pytest.approx(.6666666667)
    assert result['acuerdo_total'] == pytest.approx(.75)
    assert result['abstencion_porcentaje'] == pytest.approx(25)
    assert result['tiempo_mediano_segundos'] == 30
    assert result['matriz_desacuerdos']['built']['crops'] == 1


def test_resumen_lecturas_no_calcula_kappa_con_pares_incompletos():
    a = [dict(point_id='P1', clase_real='built', segundos='20'),
         dict(point_id='P2', clase_real='', segundos='15')]
    b = [dict(point_id='P1', clase_real='built', segundos='30'),
         dict(point_id='P2', clase_real='', segundos='10')]
    result = resumen_lecturas(a, b, CLASES_19C)
    assert result['n_pares_completos'] == 1
    assert result['porcentaje_pares_completos'] == 50
    assert result['acuerdo_total'] == 1
    assert result['tiempo_medio_segundos'] == 18.75
    assert not result['clases_identificables']


def test_exportacion_ciega_separa_predicciones(tmp_path):
    from galapagos_fewshot.validacion_19c_piloto import exportar_ciego

    rows = [dict(point_id='id1', isla='isabela', anio=2024, lon=-91, lat=-1,
                 enlace_wayback='https://livingatlas.arcgis.com/wayback/',
                 estrato='built', clase_modelo='built', pi=.2)]
    path = tmp_path / 'annotator_a.csv'
    exportar_ciego(rows, path, 'A')
    assert validar_ciego(path) == ['id1']
    with path.open(newline='') as f:
        row = next(csv.DictReader(f))
    assert not {'estrato', 'clase_modelo', 'pi'} & set(row)


def test_marco_acepta_solo_grupos_de_validacion_adaptacion():
    from galapagos_fewshot.validacion_19c_piloto import grupo_piloto

    assert grupo_piloto('san_cristobal') == 'validacion'
    assert grupo_piloto('isabela') == 'adaptacion'
    assert grupo_piloto('fernandina') == 'adaptacion'
    with pytest.raises(ValueError):
        grupo_piloto('san_cristobal', 'prueba')


def test_sesion_19c_guarda_taxonomia_y_metadatos_sin_tocar_csv_ciego(tmp_path):
    from galapagos_fewshot.validacion_etiquetar import SesionEtiquetado19C

    ruta = tmp_path / 'lecturas_ciegas_A.csv'
    ruta.write_text('point_id,isla,anio,lon,lat,enlace_wayback\nP1,isabela,2024,-91,-1,https://livingatlas.arcgis.com/wayback/\n')
    original = ruta.read_bytes()
    reloj = iter((0.0, 20.0, 20.0))
    sesion = SesionEtiquetado19C(ruta, monotonic=lambda: next(reloj))
    sesion.guardar('built', 'alta', '2024-06-01', fuente_vhr='Esri Wayback', proveedor_vhr='Maxar',
                   resolucion_vhr_m='0.3', vhr_release='2024-06', componentes='built=70, trees=10',
                   cobertura_dominante_pct='70', segunda_clase='trees', segunda_fraccion_pct='10',
                   estado_temporal='concordante', vhr_identificador='scene-42',
                   vhr_url_consultada='https://livingatlas.arcgis.com/wayback/?release=2024-06')
    salida = tmp_path / 'lecturas_ciegas_A_respuestas.csv'
    with salida.open(newline='') as archivo:
        fila = next(csv.DictReader(archivo))
    assert fila['clase_real'] == 'built' and fila['confianza'] == 'alta'
    assert fila['fecha_adquisicion_vhr'] == '2024-06-01' and fila['componentes'] == 'built=70, trees=10'
    assert fila['vhr_identificador'] == 'scene-42'
    assert fila['vhr_url_consultada'].endswith('release=2024-06')
    assert float(fila['segundos']) == 20
    assert ruta.read_bytes() == original


def test_sesion_19c_valida_clases_y_confianza(tmp_path):
    from galapagos_fewshot.validacion_etiquetar import SesionEtiquetado19C

    ruta = tmp_path / 'lecturas_ciegas_B.csv'
    ruta.write_text('point_id,isla,anio,lon,lat,enlace_wayback\nP1,fernandina,2024,-91,-1,https://livingatlas.arcgis.com/wayback/\n')
    sesion = SesionEtiquetado19C(ruta, monotonic=lambda: 1)
    with pytest.raises(ValueError, match='clase'):
        sesion.guardar('forest', 'alta')
    with pytest.raises(ValueError, match='confianza'):
        sesion.guardar('built', 'incierta')
    with pytest.raises(ValueError, match='60%'):
        sesion.guardar('built', 'alta', fuente_vhr='Sin evidencia VHR', cobertura_dominante_pct='59',
                       estado_temporal='concordante')
    with pytest.raises(ValueError, match='transición'):
        sesion.guardar('built', 'alta', fuente_vhr='Sin evidencia VHR', cobertura_dominante_pct='70',
                       estado_temporal='transicion')
    with pytest.raises(ValueError, match='indeterminado'):
        sesion.guardar('built', 'alta', fuente_vhr='Sin evidencia VHR', cobertura_dominante_pct='70',
                       estado_temporal='no_evaluable')
    with pytest.raises(ValueError, match='identificador y URL'):
        sesion.guardar('indeterminado', 'baja', '2024-06-01', fuente_vhr='Esri Wayback',
                       estado_temporal='no_evaluable')


def test_abstencion_permitida_sin_evidencia_vhr(tmp_path):
    from galapagos_fewshot.validacion_etiquetar import SesionEtiquetado19C

    ruta = tmp_path / 'lecturas_ciegas_A.csv'
    ruta.write_text('point_id,isla,anio,lon,lat,enlace_wayback\nP1,isabela,2024,-91,-1,https://livingatlas.arcgis.com/wayback/\n')
    sesion = SesionEtiquetado19C(ruta, monotonic=lambda: 1)
    sesion.guardar('indeterminado', 'baja', fuente_vhr='Sin evidencia VHR',
                   causa_abstencion='sin_evidencia', estado_temporal='no_evaluable')
    assert sesion.salida.exists()


def test_rubrica_19c_aplica_umbral_mixto_y_transicion():
    from galapagos_fewshot.validacion_etiquetar import validar_rubrica_19c

    assert validar_rubrica_19c('built', '70', 'trees', '19', 'concordante') == (70.0, 19.0)
    with pytest.raises(ValueError, match='mixto'):
        validar_rubrica_19c('built', '70', 'trees', '20', 'concordante')
    assert validar_rubrica_19c('mixto', '70', 'trees', '20', 'concordante') == (70.0, 20.0)
    assert validar_rubrica_19c('indeterminado', '', '', '', 'transicion') == (None, None)


def test_resumen_diseno_incluye_probabilidad_marginal_y_residual():
    conteos = {'built_directo': 10, 'crops_directo': 20, 'residual': 70}
    resultado = resumen_diseno_piloto(
        conteos, {'built_directo': 5, 'crops_directo': 5}, 100, 15)
    assert resultado['N_residual'] == 90 and resultado['n_residual'] == 5
    assert resultado['pi_residual'] == pytest.approx(5 / 90)
    assert resultado['pi_marginal']['built_directo'] == pytest.approx(.5 + .5 * 5 / 90)
    assert resultado['n_final'] == 15


def test_dw_ledger_hashes_only_read_permitted_window(tmp_path, monkeypatch):
    import rasterio
    from affine import Affine
    from rasterio.windows import Window
    from types import SimpleNamespace
    from galapagos_fewshot import dw_descarga_local
    from galapagos_fewshot.validacion_19c_piloto import _clase_dw_cruda_ventana

    carpeta = tmp_path / 'DARWINET_DATASET'
    carpeta.mkdir()
    ruta = carpeta / 'allowed.tif'
    datos = np.zeros((108, 3, 3), dtype='uint8')
    datos[6::9] = 8
    with rasterio.open(ruta, 'w', driver='GTiff', width=3, height=3, count=108,
                       dtype='uint8', crs='EPSG:32715',
                       transform=Affine(10, 0, 0, 0, -10, 90)) as dst:
        dst.write(datos)
    monkeypatch.setattr(dw_descarga_local, 'RAIZ', tmp_path)
    tile = SimpleNamespace(nombre='allowed.tif', ventana=Window(0, 0, 3, 3))
    clases, ledger = _clase_dw_cruda_ventana(
        'isabela', Window(0, 0, 1, 1), Affine(30, 0, 0, 0, -30, 90),
        rasterio.crs.CRS.from_epsg(32715), [tile])
    assert clases.shape == (1, 1) and clases[0, 0] == 6
    assert len(ledger) == 1 and ledger[0]['tesela'] == 'allowed.tif'
    assert ledger[0]['filas'] == 3 and ledger[0]['columnas'] == 3
    assert len(ledger[0]['sha256_bytes_ventana_permitida']) == 64


def test_sorteo_bloqueado_sin_desbloqueo_auditado(tmp_path, monkeypatch):
    from galapagos_fewshot import validacion_19c_piloto as piloto

    monkeypatch.setattr(piloto, 'RAIZ', tmp_path)
    base = tmp_path / 'results/metrics/validacion_19c_piloto'
    base.mkdir(parents=True)
    (base / 'preflight_v3.json').write_text('{}')
    (base / 'preflight_v3_pi.json').write_text('{}')
    config = tmp_path / 'config.yaml'
    config.write_text('{}')
    with pytest.raises(RuntimeError, match='desbloqueo'):
        piloto.seleccionar_piloto(config)
    assert not (tmp_path / 'data/reference/validacion_19c_piloto/lecturas_v3').exists()


def test_etiquetador_19c_guarda_lectura_humana_independiente(tmp_path, monkeypatch):
    import IPython.display
    from PIL import Image
    from galapagos_fewshot import validacion_etiquetar as etiquetar
    from galapagos_fewshot import validacion_sentinel2 as sentinel

    ciego = tmp_path / 'lecturas_ciegas_A.csv'
    with ciego.open('w', newline='') as archivo:
        writer = csv.writer(archivo)
        writer.writerow(('point_id', 'isla', 'anio', 'lon', 'lat', 'enlace_wayback'))
        writer.writerow(('P1', 'isabela', 2024, -91, -1,
                         'https://livingatlas.arcgis.com/wayback/#mapCenter=-91,-1,18'))
    widgets = []
    monkeypatch.setattr(IPython.display, 'display', widgets.append)
    monkeypatch.setattr(IPython.display, 'clear_output', lambda **kw: None)
    monkeypatch.setattr(etiquetar, 'imagen_centrada', lambda *args: (Image.new('RGB', (12, 12)), 18))
    monkeypatch.setattr(sentinel, 'compuesto_temporada', lambda *args: {
        'reflectancia': np.full((4, 64, 64), .2), 'n_obs': np.ones((64, 64), dtype='uint8'),
        'escenas': [{'id': 'S2_A', 'datetime': '2024-03-01T00:00:00Z'}]})
    sesion = etiquetar.lanzar_etiquetador_19c(ciego, cache=tmp_path / 'vhr', cache_s2=tmp_path / 's2')
    root = widgets[0]
    root.children[7].children[0].value = 'built'
    root.children[7].children[1].value = 'alta'
    root.children[7].children[4].value = '70'
    root.children[7].children[-1].value = 'concordante'
    root.children[8].children[0].value = 'Esri World Imagery Wayback'
    root.children[8].children[1].value = '2024-06-01'
    root.children[9].children[0].value = 'scene-42'
    root.children[9].children[1].value = 'https://livingatlas.arcgis.com/wayback/?release=2024-06'
    assert '≥60%' in root.children[3].value and '≥20%' in root.children[3].value
    assert 'solo contexto' in root.children[3].value
    root.children[13].children[-1].click()
    salida = tmp_path / 'lecturas_ciegas_A_respuestas.csv'
    with salida.open(newline='') as archivo:
        respuesta = next(csv.DictReader(archivo))
    assert respuesta['codigo_lector'] == 'A' and respuesta['clase_real'] == 'built'
    assert respuesta['fecha_adquisicion_vhr'] == '2024-06-01'
    assert respuesta['vhr_identificador'] == 'scene-42'
    assert respuesta['vhr_url_consultada'].endswith('release=2024-06')
    assert ciego.read_text().count('built') == 0
    assert sesion.salida == salida
