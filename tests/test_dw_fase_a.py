import numpy as np
import pytest

from galapagos_fewshot.dw_cubo import entropia_votos, f_valid, mascara_tau, moda_anual, a_tres_clases


def test_entropia_y_sin_datos():
    votos = np.zeros((9, 1, 3))
    votos[0, 0, 0] = 1
    votos[:, 0, 1] = 1
    h = entropia_votos(votos)
    assert h[0, 0] == 0
    assert h[0, 1] == pytest.approx(1)
    assert np.isnan(h[0, 2])


def test_calidad_y_mapeo():
    np.testing.assert_array_equal(mascara_tau(f_valid(np.array([5, 6, 12])), .5), [False, True, True])
    np.testing.assert_array_equal(a_tres_clases(np.arange(9)), [3, 2, 2, 2, 2, 2, 1, 1, 1])
    assert moda_anual(np.zeros((9, 1, 1)))[0, 0] == 255


def test_limpieza_reglas_y_entrenamiento():
    from galapagos_fewshot.dw_limpieza import limpiar
    votos = np.zeros((9, 3, 5), dtype=float)
    votos[1] = 2
    votos[4, 0, 0:2] = 5
    votos[0, 1, :] = 5
    votos[8, 2, 0] = 5
    votos[6, 2, 1] = 5
    pendiente = np.zeros((3, 5)); pendiente[0, :2] = [31, 29]
    elevacion = np.zeros((3, 5)); elevacion[1, :] = 150
    entrenar = np.ones((3, 5), dtype=bool); entrenar[2, :] = False
    cfg = dict(tau_principal=.5, cuantil=.25, pendiente_grados=30, elevacion_agua_m=100,
               voto_minimo_agua=.8, parche_minimo=4, umbrales_fijos={str(i): 1.0 for i in range(9)})
    cubo = dict(conteos=votos, meses_validos=np.full((3, 5), 12), entrenamiento=entrenar)
    limpio, _, _, _, afectados = limpiar(cubo, dict(pendiente=pendiente, elevacion=elevacion), 'fernandina', cfg)
    assert limpio[0, 0] == 1
    assert limpio[0, 1] == 1
    assert np.all(limpio[1] == 7)
    assert limpio[2, 0] == 7
    assert limpio[2, 1] == 1
    assert afectados['pendiente'] == 1
    assert afectados['fernandina'] == 2
    umbrales = afectados['umbrales']
    votos[:, 2, :] = 100
    assert limpiar(cubo, dict(pendiente=pendiente, elevacion=elevacion), 'fernandina', cfg)[4]['umbrales'] == umbrales


def test_agua_protegida_y_pendiente():
    from galapagos_fewshot.dw_limpieza import limpiar
    votos = np.zeros((9, 2, 4), dtype=float)
    votos[0, 0, :] = 9; votos[1, 0, :] = 1
    votos[4, 1, :2] = 5; votos[1, 1, :2] = 2
    votos[8, 1, 2] = 5; votos[1, 1, 3] = 1
    cfg = dict(tau_principal=.5, cuantil=1, pendiente_grados=30, elevacion_agua_m=100,
               voto_minimo_agua=.8, parche_minimo=4, umbrales_fijos={str(i): 1.0 for i in range(9)})
    cubo = dict(conteos=votos, meses_validos=np.full((2, 4), 12), entrenamiento=np.ones((2, 4), bool))
    dem = dict(pendiente=np.array([[0]*4, [31, 29, 0, 0]]), elevacion=np.full((2, 4), 150))
    limpio = limpiar(cubo, dem, 'san_cristobal', cfg)[0]
    np.testing.assert_array_equal(limpio[0], [0, 0, 0, 0])
    np.testing.assert_array_equal(limpio[1, :3], [1, 4, 7])


def test_anio_incompleto_error_claro(tmp_path, monkeypatch):
    from galapagos_fewshot.dw_cubo import cubo_anio
    from galapagos_fewshot import dw_descarga_local
    monkeypatch.setattr(dw_descarga_local, 'teselas_ok', lambda *args: False)
    with pytest.raises(FileNotFoundError, match='Año incompleto'):
        cubo_anio('isabela', 2023, tmp_path)


def test_estilo_ieee_mensaje_y_guardado(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from galapagos_fewshot import ieee_plots
    monkeypatch.setattr(ieee_plots, 'FIGURAS', tmp_path)
    fig, _ = plt.subplots()
    ieee_plots.guardar(fig, 'ejemplo')
    assert (tmp_path / 'ejemplo.pdf').is_file()
    assert (tmp_path / 'ejemplo.png').is_file()
    plt.close(fig)


def test_cubo_promedio_y_mosaico(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window
    from galapagos_fewshot import dw_cubo, dw_descarga_local
    from galapagos_fewshot.dw_descarga_local import Tesela
    carpeta = tmp_path / 'entrada'; carpeta.mkdir()
    compuestos = tmp_path / 'data/interim/1b'; compuestos.mkdir(parents=True)
    crs = 'EPSG:32716'
    transform = from_origin(0, 60, 10, 10)
    with rasterio.open(compuestos / 'san_cristobal_2018_calida.tif', 'w', driver='GTiff', width=2, height=2, count=1, dtype='uint8', crs=crs, transform=from_origin(10, 60, 30, 30)) as dst:
        dst.write(np.ones((1, 2, 2), dtype='uint8'))
    teselas = []
    for columna in (0, 3):
        nombre = f't{columna}.tif'
        ventana = Window(columna, 0, 3, 6)
        t = transform * rasterio.Affine.translation(columna, 0)
        teselas.append(Tesela(nombre, ventana, t, crs))
        with rasterio.open(carpeta / nombre, 'w', driver='GTiff', width=3, height=6, count=108, dtype='uint8', crs=crs, transform=t) as dst:
            datos = np.zeros((108, 6, 3), dtype='uint8'); datos[0] = columna + 1
            dst.write(datos)
    monkeypatch.setattr(dw_cubo, 'RAIZ', tmp_path)
    monkeypatch.setattr(dw_cubo, 'mascara_terrestre', lambda ruta, forma, transformada, crs: np.ones(forma, bool))
    monkeypatch.setattr(dw_descarga_local, 'plan_teselas', lambda *args: teselas)
    monkeypatch.setattr(dw_descarga_local, 'teselas_ok', lambda *args: True)
    monkeypatch.setitem(dw_descarga_local.REJILLAS, 'san_cristobal', (6, 6, 0, 60))
    with np.load(dw_cubo.cubo_anio('san_cristobal', 2018, carpeta)) as cubo:
        np.testing.assert_allclose(cubo['conteos'][0], [[2, 4], [2, 4]])
        np.testing.assert_allclose(cubo['meses_validos'], 1)
        np.testing.assert_allclose(cubo['concordancia'], 1)


def test_mascara_bloques_congelados(tmp_path):
    from affine import Affine
    from galapagos_fewshot.dw_limpieza import mascara_bloques
    ruta = tmp_path / 'particiones.csv'
    ruta.write_text('bloque_x,bloque_y,grupo\n0,0,entrenamiento\n1,0,prueba\n')
    mascara = mascara_bloques((1, 2), Affine(1920, 0, 0, 0, -1920, 1920), 1920, ruta, 'entrenamiento')
    np.testing.assert_array_equal(mascara, [[True, False]])


def test_procesar_solo_usa_dem_local(tmp_path, monkeypatch):
    from galapagos_fewshot import dw_limpieza
    monkeypatch.setattr(dw_limpieza, 'RAIZ', tmp_path)
    with pytest.raises(FileNotFoundError, match='DEM local'):
        dw_limpieza.cargar_dem('san_cristobal')


def test_procesar_guarda_metricas(tmp_path, monkeypatch):
    import json
    from affine import Affine
    from galapagos_fewshot import dw_limpieza
    monkeypatch.setattr(dw_limpieza, 'RAIZ', tmp_path)
    ruta = tmp_path / 'data/processed/dw_cubo'; ruta.mkdir(parents=True)
    votos = np.ones((9, 2, 2), dtype='float32')
    tr = Affine(30, 0, 0, 0, -30, 60)
    np.savez(ruta / 'san_cristobal_2018.npz', conteos=votos, meses_validos=np.array([[4, 12], [12, 12]]), transform=tr[:6], crs='EPSG:32716')
    partes = tmp_path / 'results/stage1b_registro'; partes.mkdir(parents=True)
    (partes / 'particiones_sc.csv').write_text('bloque_x,bloque_y,grupo\n0,0,entrenamiento\n')
    monkeypatch.setattr(dw_limpieza, 'cargar_dem', lambda isla: (dict(elevacion=np.zeros((2,2)), pendiente=np.zeros((2,2))), ((2,2), tr, 'EPSG:32716')))
    cfg = dict(tau_principal=.5, escalera_tau=[.3,.5,.9], cuantil=.25, pendiente_grados=30, elevacion_agua_m=100, voto_minimo_agua=.8, parche_minimo=4, umbrales_fijos={'0': 1.0})
    dw_limpieza.procesar('san_cristobal', 2018, cfg, bloque_m=1920)
    metricas = json.loads((tmp_path / 'results/metrics/dw_limpieza_san_cristobal_2018.json').read_text())
    assert metricas['retenidos'] == 3
    assert metricas['retenidos_por_tau']['0.3'] == 4
    assert (tmp_path / 'data/processed/dw_limpio/san_cristobal_2018.npz').exists()


def test_pendiente_plano_3x3():
    from galapagos_fewshot.dw_limpieza import pendiente_dem
    elevacion = np.tile(np.arange(5) * 30, (5, 1))
    pendiente = pendiente_dem(elevacion, 30)
    assert pendiente[2, 2] == pytest.approx(45)


def test_preparar_dem_reutiliza_fuente(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from galapagos_fewshot import dw_limpieza
    from darwinet import referencias
    monkeypatch.setattr(dw_limpieza, 'RAIZ', tmp_path)
    ruta = tmp_path / 'data/interim/1b'; ruta.mkdir(parents=True)
    with rasterio.open(ruta / 'isabela_2022_calida.tif', 'w', driver='GTiff', height=3, width=3, count=1, dtype='int16', crs='EPSG:32715', transform=from_origin(600000, 10000000, 30, 30)) as dst:
        dst.write(np.ones((1,3,3), dtype='int16'))
    cfgdir = tmp_path / 'configs'; cfgdir.mkdir()
    (cfgdir / 'base.yaml').write_text('referencias: {}\n')
    monkeypatch.setattr(referencias, '_teselas', lambda *a, **k: [['dem']])
    monkeypatch.setattr(referencias, '_leer_capa', lambda urls, crs, transform, dimensiones: np.ones(dimensiones, dtype='float32'))
    dw_limpieza.preparar_dem('isabela')
    datos, _ = dw_limpieza.cargar_dem('isabela')
    np.testing.assert_allclose(datos['pendiente'], 0)


@pytest.mark.parametrize('isla,anio', [('san_cristobal', 2021), ('san_cristobal', 2025), ('isabela', 2021)])
def test_limpieza_respeta_bloqueos(isla, anio):
    from galapagos_fewshot.dw_limpieza import procesar
    with pytest.raises(ValueError, match='restringido'):
        procesar(isla, anio, {}, 1920)


def test_mascara_terrestre_conserva_laguna(tmp_path):
    import json
    from rasterio.transform import from_origin
    from galapagos_fewshot.dw_cubo import mascara_terrestre
    ruta = tmp_path / 'aoi.geojson'
    ruta.write_text(json.dumps({'type': 'Feature', 'properties': {}, 'geometry': {'type': 'Polygon', 'coordinates': [[[0,0],[3,0],[3,3],[0,3],[0,0]], [[1,1],[2,1],[2,2],[1,2],[1,1]]]}}))
    mascara = mascara_terrestre(ruta, (4,4), from_origin(0,4,1,1), 'EPSG:4326')
    assert mascara[2,1]
    assert not mascara[0,0]


def test_mascara_fernandina_reproduce_bloques():
    from affine import Affine
    from galapagos_fewshot.dw_limpieza import mascara_adaptacion_fernandina
    from galapagos_fewshot.split import _block_uniform
    mascara = mascara_adaptacion_fernandina((1, 3), Affine(1920, 0, 0, 0, -1920, 1920), 1920, 0, .6)
    np.testing.assert_array_equal(mascara[0], [_block_uniform(x, 0, 0) < .6 for x in range(3)])


def test_graficas_calidad_sin_datos_no_inventa_resultados(tmp_path, monkeypatch):
    from galapagos_fewshot import dw_graficas
    monkeypatch.setattr(dw_graficas, 'RAIZ', tmp_path)
    cfg = tmp_path / 'configs'; cfg.mkdir()
    (cfg / 'dw_destilacion.yaml').write_text('escalera_tau: [0.3, 0.5, 0.9]\n')
    dw_graficas.calidad()
    assert not (tmp_path / 'results/metrics/dw_calidad.json').exists()


def test_graficas_calidad_con_cubo_sintetico(tmp_path, monkeypatch):
    from galapagos_fewshot import dw_graficas, ieee_plots
    import matplotlib.pyplot as plt
    monkeypatch.setattr(dw_graficas, 'RAIZ', tmp_path)
    monkeypatch.setattr(ieee_plots, 'FIGURAS', tmp_path / 'figuras')
    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    cfg = tmp_path / 'configs'; cfg.mkdir()
    (cfg / 'dw_destilacion.yaml').write_text('escalera_tau: [0.3, 0.5, 0.9]\n')
    carpeta = tmp_path / 'data/processed/dw_cubo'; carpeta.mkdir(parents=True)
    np.savez(carpeta / 'san_cristobal_2022.npz', conteos=np.ones((9, 3, 3)),
             meses_validos=np.full((3, 3), 12), cobertura_mensual=np.ones((12, 3, 3)), tierra=np.ones((3, 3), bool))
    dw_graficas.calidad()
    assert len(list((tmp_path / 'figuras').glob('*.pdf'))) == 4
    assert len(list((tmp_path / 'figuras').glob('*.png'))) == 4
    assert (tmp_path / 'results/metrics/dw_calidad.json').exists()


def test_descarga_dem_reintenta_429(monkeypatch):
    from galapagos_fewshot import dem_ee
    import requests
    intentos = []
    class Respuesta:
        content = b'dem'
        def raise_for_status(self):
            if len(intentos) == 1:
                error = requests.HTTPError('429')
                error.response = type('Respuesta429', (), {'status_code': 429})()
                raise error
    monkeypatch.setattr(dem_ee.requests, 'get', lambda *a, **k: intentos.append(1) or Respuesta())
    monkeypatch.setattr(dem_ee.time, 'sleep', lambda _: None)
    class Imagen:
        def getDownloadURL(self, parametros): return 'https://example.invalid'
    assert dem_ee.descargar_trozo(Imagen(), {}) == b'dem'
    assert len(intentos) == 2


def test_graficas_limpieza_sintetica(tmp_path, monkeypatch):
    import json
    import matplotlib.pyplot as plt
    from galapagos_fewshot import dw_graficas, ieee_plots
    monkeypatch.setattr(dw_graficas, 'RAIZ', tmp_path)
    monkeypatch.setattr(ieee_plots, 'FIGURAS', tmp_path / 'figuras')
    monkeypatch.setattr(plt, 'show', lambda: plt.close('all'))
    cubo = tmp_path / 'data/processed/dw_cubo'; cubo.mkdir(parents=True)
    limpio = tmp_path / 'data/processed/dw_limpio'; limpio.mkdir(parents=True)
    metricas = tmp_path / 'results/metrics'; metricas.mkdir(parents=True)
    np.savez(cubo / 'isabela_2022.npz', conteos=np.ones((9, 3, 3)))
    np.savez(limpio / 'isabela_2022.npz', etiquetas3=np.ones((3, 3)), confianza=np.full((3, 3), .8))
    (metricas / 'dw_limpieza_isabela_2022.json').write_text(json.dumps(dict(pendiente=1, fernandina=0, agua_elevada=1, nieve=0, umbrales={'1': .4})))
    dw_graficas.limpieza()
    assert len(list((tmp_path / 'figuras').glob('*.pdf'))) == 4
    assert len(list((tmp_path / 'figuras').glob('*.png'))) == 4


def test_rechaza_tesela_con_georreferencia_incorrecta(tmp_path, monkeypatch):
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window
    from galapagos_fewshot import dw_cubo, dw_descarga_local
    t = dw_descarga_local.Tesela('error.tif', Window(0, 0, 3, 3), from_origin(0, 30, 10, 10), 'EPSG:32716')
    monkeypatch.setattr(dw_cubo, 'RAIZ', tmp_path)
    monkeypatch.setattr(dw_descarga_local, 'plan_teselas', lambda *args: [t])
    monkeypatch.setattr(dw_descarga_local, 'teselas_ok', lambda *args: True)
    monkeypatch.setitem(dw_descarga_local.REJILLAS, 'san_cristobal', (3, 3, 0, 30))
    carpeta = tmp_path / 'data/interim/1b'; carpeta.mkdir(parents=True)
    with rasterio.open(carpeta / 'san_cristobal_2022_calida.tif', 'w', driver='GTiff', width=1, height=1, count=1, dtype='uint8', crs=t.crs, transform=from_origin(0,30,30,30)) as dst:
        dst.write(np.ones((1,1,1), dtype='uint8'))
    with rasterio.open(tmp_path / t.nombre, 'w', driver='GTiff', width=3, height=3, count=108, dtype='uint8', crs=t.crs, transform=from_origin(10,30,10,10)) as dst:
        dst.write(np.ones((108,3,3), dtype='uint8'))
    with pytest.raises(ValueError, match='georreferencia'):
        dw_cubo.cubo_anio('san_cristobal', 2022, tmp_path)


def test_ajustar_umbrales_solo_entrenamiento_multianio(tmp_path, monkeypatch):
    from affine import Affine
    from galapagos_fewshot import dw_limpieza
    monkeypatch.setattr(dw_limpieza, 'RAIZ', tmp_path)
    carpeta = tmp_path / 'data/processed/dw_cubo'; carpeta.mkdir(parents=True)
    partes = tmp_path / 'results/stage1b_registro'; partes.mkdir(parents=True)
    (partes / 'particiones_sc.csv').write_text('bloque_x,bloque_y,grupo\n0,0,entrenamiento\n1,0,prueba\n')
    transform = Affine(1920,0,0,0,-1920,1920)
    votos = np.zeros((9,1,2)); votos[1] = 10; votos[2,0,0] = 2
    for anio in (2018, 2022, 2023):
        np.savez(carpeta / f'san_cristobal_{anio}.npz', conteos=votos, meses_validos=np.full((1,2),12), transform=transform[:6])
    cfg = dict(tau_principal=.5, cuantil=.25, anios_entrenamiento=[2016,2017,2018,2019,2020,2022])
    umbrales = dw_limpieza.ajustar_umbrales([2018, 2022], cfg, 1920)
    votos[:,0,1] = 100
    np.savez(carpeta / 'san_cristobal_2022.npz', conteos=votos, meses_validos=np.full((1,2),12), transform=transform[:6])
    assert dw_limpieza.ajustar_umbrales([2018, 2022], cfg, 1920) == umbrales
    assert umbrales['anios'] == [2018, 2022]
    with pytest.raises(ValueError, match='entrenamiento'):
        dw_limpieza.ajustar_umbrales([2021], cfg, 1920)


def test_limpieza_usa_umbrales_externos():
    from galapagos_fewshot.dw_limpieza import limpiar
    votos = np.ones((9, 1, 2)); votos[0, 0, 0] = 100
    cfg = dict(tau_principal=.5, cuantil=.25, pendiente_grados=30, elevacion_agua_m=100,
               voto_minimo_agua=.8, parche_minimo=4, umbrales_fijos={'0': .2})
    cubo = dict(conteos=votos, meses_validos=np.full((1,2), 12), entrenamiento=np.ones((1,2), bool))
    salida = limpiar(cubo, dict(pendiente=np.zeros((1,2)), elevacion=np.zeros((1,2))), 'fernandina', cfg)
    assert salida[4]['umbrales'] == {'0': .2}
    assert salida[3][0, 0] and not salida[3][0, 1]


def test_limpieza_prohibe_ajuste_local():
    from galapagos_fewshot.dw_limpieza import limpiar
    cubo = dict(conteos=np.ones((9,1,1)), meses_validos=np.full((1,1),12), entrenamiento=np.ones((1,1),bool))
    dem = dict(pendiente=np.zeros((1,1)), elevacion=np.zeros((1,1)))
    cfg = dict(tau_principal=.5, cuantil=.25, pendiente_grados=30, elevacion_agua_m=100, voto_minimo_agua=.8, parche_minimo=4)
    with pytest.raises(ValueError, match='umbrales'):
        limpiar(cubo, dem, 'isabela', cfg)


def test_procesar_rechaza_anio_fuera_del_protocolo():
    from galapagos_fewshot.dw_limpieza import procesar
    cfg = {'anios_protocolo': {'san_cristobal': [2018, 2022]}}
    with pytest.raises(ValueError, match='protocolo'):
        procesar('san_cristobal', 2026, cfg, 1920)
