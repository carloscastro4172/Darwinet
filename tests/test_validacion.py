import numpy as np
import pandas as pd
import pytest
from affine import Affine
from scipy.spatial.distance import pdist

from galapagos_fewshot.validacion_muestreo import estratificar, muestrear
from galapagos_fewshot.validacion_exportar import exportar


def test_estratos_completos_y_muestreo_reproducible():
    dw = np.tile(np.array([[3, 1, 2, 3, 2, 0]], dtype=np.uint8), (12, 4))
    modelo = np.tile(np.array([[1, 1, 2, 3, 1, 1]], dtype=np.uint8), (12, 4))
    mapa = estratificar(dw, modelo)
    assert np.array_equal(mapa[0, :6], [1, 2, 3, 4, 5, 0])
    cuotas = dict(E1=8, E2=8, E3=8, E4a=8, E4b=100)
    transformada = Affine(30, 0, 500000, 0, -30, 1000000)
    puntos, resumen = muestrear(mapa, transformada, cuotas, 100, 42)
    assert (puntos, resumen) == muestrear(mapa, transformada, cuotas, 100, 42)
    assert sum(v['area_m2'] for v in resumen.values()) == np.count_nonzero(mapa) * 900
    assert pdist(np.array([p[3:] for p in puntos])).min() >= 100
    assert resumen['E4b']['deficit'] > 0


def test_exportacion_ciega_y_proteccion(tmp_path):
    puntos = [(0, i, 'E1' if i < 5 else 'E2', 500000 + 30*i, 9900000) for i in range(10)]
    resumen = {s: {'N_h': 5, 'area_m2': 4500} for s in ('E1', 'E2')}
    a = np.ones((1, 10))
    maestra = exportar('isla', puntos, resumen, a, a, a, a, {}, 'EPSG:32715', tmp_path, 42)
    ciega = pd.read_csv(tmp_path / 'puntos_ciegos_isla.csv')
    assert list(ciega.columns) == ['point_id', 'lon', 'lat', 'enlace_vhr', 'clase_real', 'fuente_vhr', 'notas']
    assert ciega.point_id.tolist() == maestra.point_id.tolist()
    assert all('zoom=19&basemap=satellite' in enlace for enlace in ciega.enlace_vhr)
    assert all(f'center={lat},{lon}' in enlace for lon, lat, enlace in zip(ciega.lon, ciega.lat, ciega.enlace_vhr))
    assert maestra.estrato.tolist() != sorted(maestra.estrato.tolist())
    for ext in ('gpkg', 'geojson', 'kml'):
        assert (tmp_path / f'puntos_ciegos_isla.{ext}').exists()
    (tmp_path / 'puntos_ciegos_isla_etiquetado.csv').write_text('existente')
    with pytest.raises(FileExistsError, match='etiquetado'):
        exportar('isla', puntos, resumen, a, a, a, a, {}, 'EPSG:32715', tmp_path, 42)


def test_estimacion_y_validacion_de_etiquetas():
    from galapagos_fewshot.validacion_evaluar import estimar_srs, validar_etiquetas
    maestra = pd.DataFrame({'point_id': ['a', 'b', 'c', 'd', 'e'],
                            'estrato': ['E1'] * 5, 'N_h': [10] * 5, 'W_h': [9000] * 5,
                            'clase_dw': [1, 2, 3, 1, 2], 'clase_modelo': [1, 2, 3, 1, 2]})
    etiquetas = pd.DataFrame({'point_id': ['a', 'b', 'c', 'd', 'e'],
                              'clase_real': [1, 2, 3, 1, 4], 'fuente_vhr': ['Bing'] * 5})
    datos = validar_etiquetas(maestra, etiquetas)
    resultado = estimar_srs(datos, 'clase_dw')
    assert resultado['OA']['estimacion'] == 1
    assert resultado['indeterminados']['E1'] == 1
    assert sum(map(sum, resultado['matriz_area'])) == pytest.approx(1)
    etiquetas.loc[0, 'fuente_vhr'] = ''
    with pytest.raises(ValueError, match='fuente_vhr'):
        validar_etiquetas(maestra, etiquetas)


def test_cobertura_monte_carlo_con_distancia(capsys):
    """200 muestras, semilla fija; cobertura aceptable 85–100 % por métrica."""
    from galapagos_fewshot.validacion_evaluar import estimar_srs
    rng = np.random.default_rng(2026)
    alto, ancho = 50, 100
    estratos = np.tile(np.repeat(np.arange(1, 6), ancho // 5), (alto, 1)).astype('uint8')
    pred = np.choose(estratos - 1, [1, 1, 2, 3, 2])
    ref = pred.copy()
    errores = rng.random((alto, ancho)) < .28
    cambios = rng.integers(1, 3, size=(alto, ancho))
    ref[errores] = (pred[errores] - 1 + cambios[errores]) % 3 + 1
    verdad = {'OA': np.mean(pred == ref)}
    for clase in range(1, 4):
        verdad[f'UA_{clase}'] = np.mean(ref[pred == clase] == clase)
        verdad[f'PA_{clase}'] = np.mean(pred[ref == clase] == clase)
    cuotas = {'E1': 30, 'E2': 30, 'E3': 30, 'E4a': 30, 'E4b': 30}
    transformada = Affine(30, 0, 0, 0, -30, 0)
    aciertos = {k: 0 for k in verdad}
    for semilla in range(200):
        puntos, resumen = muestrear(estratos, transformada, cuotas, 100, semilla)
        filas = [dict(estrato=e, N_h=resumen[e]['N_h'], W_h=resumen[e]['area_m2'],
                      clase_dw=pred[f,c], clase_real=ref[f,c]) for f,c,e,_,_ in puntos]
        resultado = estimar_srs(pd.DataFrame(filas), 'clase_dw')
        for clave, exacta in verdad.items():
            inferior, superior = resultado[clave]['ic95']
            aciertos[clave] += inferior <= exacta <= superior
    cobertura = {k: v / 200 for k, v in aciertos.items()}
    print('Cobertura empírica IC 95 %:', cobertura)
    assert all(.85 <= valor <= 1 for valor in cobertura.values()), cobertura


def test_evaluacion_completa_con_datos_temporales(tmp_path, monkeypatch):
    import json
    import galapagos_fewshot.dw_cubo as cubo
    import galapagos_fewshot.validacion_graficas as graficas
    from galapagos_fewshot.validacion_evaluar import evaluar_isla
    base = tmp_path / 'data/reference/validacion'
    base.mkdir(parents=True)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/validacion_puntos.yaml').write_text('bootstrap_replicas: 100\nsemilla: 42\n')
    filas, etiquetas, estratos = [], [], {}
    for i, nombre in enumerate(('E1', 'E2', 'E3', 'E4a', 'E4b')):
        estratos[nombre] = {'N_h': 100, 'area_m2': 90000}
        for j in range(6):
            identificador = f'{i}-{j}'
            clase = (i + j) % 3 + 1
            filas.append(dict(point_id=identificador, estrato=nombre, N_h=100, W_h=90000,
                              clase_dw=clase, clase_modelo=clase, pendiente=j + i, elevacion=10,
                              calida_blue=.1 * clase))
            etiquetas.append(dict(point_id=identificador, clase_real=4 if j == 0 else clase, fuente_vhr='Bing'))
    pd.DataFrame(filas).to_csv(base / 'tabla_maestra_isabela.csv', index=False)
    ruta = tmp_path / 'etiquetas.csv'
    pd.DataFrame(etiquetas).to_csv(ruta, index=False)
    (base / 'muestreo_isabela.json').write_text(json.dumps({'estratos': estratos, 'area_mapeada_pixeles': {'dw': [150, 200, 150], 'modelo': [150, 200, 150]}}))
    monkeypatch.setattr(cubo, 'RAIZ', tmp_path)
    monkeypatch.setattr(graficas, 'guardar', lambda fig, nombre: fig.savefig(tmp_path / f'{nombre}.png'))
    resultado = evaluar_isla('isabela', ruta)
    assert resultado['ic_aproximado_por_distancia_minima'] is True
    assert resultado['mapas']['dw']['OA']['estimacion'] == pytest.approx(1)
    assert resultado['mapas']['dw']['OA_sensibilidad_indeterminados'] == pytest.approx([5/6, 1])
    assert resultado['mapas']['dw']['area_mapeada_proporcion'] == pytest.approx([.3, .4, .3])
    assert sum(resultado['mapas']['dw']['indeterminados'].values()) == 5
    assert (tmp_path / 'results/metrics/validacion_fisica_isabela.csv').exists()
    parciales = pd.read_csv(ruta)
    parciales.loc[parciales.index % 6 == 1, ['clase_real', 'fuente_vhr']] = np.nan
    parciales.to_csv(ruta, index=False)
    parcial = evaluar_isla('isabela', ruta)
    assert parcial['etiquetado_parcial'] is True
    assert parcial['avance']['E1'] == {'labeled': 5, 'unlabeled': 1, 'indeterminate': 1}
    assert parcial['mapas']['dw']['OA_sensibilidad_indeterminados'] == pytest.approx([.8, 1])
    for nombre in ('matrices', 'precision', 'area', 'pendiente', 'reflectancia'):
        assert (tmp_path / f'validacion_isabela_{nombre}.png').is_file()


def test_etiquetado_parcial_y_progreso():
    from galapagos_fewshot.validacion_evaluar import validar_etiquetas, estimar_srs, avance_etiquetado
    rng = np.random.default_rng(23)
    n = 1000
    ref = rng.integers(1, 4, n)
    mapa = ref.copy()
    mapa[rng.random(n) < .25] = 1
    maestra = pd.DataFrame(dict(point_id=np.arange(n), estrato=np.where(np.arange(n) < 500, 'E1', 'E2'), N_h=500, W_h=500, clase_dw=mapa))
    etiquetas = pd.DataFrame(dict(point_id=np.arange(n), clase_real=ref, fuente_vhr='Bing'))
    completo = estimar_srs(validar_etiquetas(maestra, etiquetas), 'clase_dw')
    seleccion = rng.random(n) < .4
    etiquetas.loc[~seleccion, 'clase_real'] = np.nan
    etiquetas.loc[~seleccion, 'fuente_vhr'] = ''
    datos = validar_etiquetas(maestra, etiquetas)
    parcial = estimar_srs(datos, 'clase_dw')
    assert parcial['OA']['estimacion'] == pytest.approx(completo['OA']['estimacion'], abs=.05)
    assert avance_etiquetado(datos).unlabeled.sum() == (~seleccion).sum()
    etiquetas.loc[maestra.estrato == 'E1', 'clase_real'] = np.nan
    etiquetas.loc[0, 'clase_real'] = 1
    etiquetas.loc[0, 'fuente_vhr'] = 'Bing'
    with pytest.raises(ValueError, match='E1.*1 puntos válidos; faltan 1'):
        estimar_srs(validar_etiquetas(maestra, etiquetas), 'clase_dw')
    etiquetas['clase_real'] = etiquetas.clase_real.astype(object)
    etiquetas.loc[0, 'clase_real'] = 'incorrecto'
    with pytest.raises(ValueError, match='clase_real'):
        validar_etiquetas(maestra, etiquetas)


def test_validacion_modelo_nueve_clases_a_macro():
    from galapagos_fewshot.validacion_evaluar import agregar_clases_modelo
    from galapagos_fewshot.dw_cubo import a_tres_clases
    import pandas as pd
    import numpy as np
    datos = pd.DataFrame({'clase_modelo': np.arange(9)})
    agregado = agregar_clases_modelo(datos)
    np.testing.assert_array_equal(agregado['clase_modelo'], a_tres_clases(np.arange(9)))
    np.testing.assert_array_equal(datos['clase_modelo'], np.arange(9))


def test_evaluacion_nueve_clases_archivos_y_conteos(tmp_path, monkeypatch):
    import json
    import galapagos_fewshot.dw_cubo as cubo
    from galapagos_fewshot.validacion_evaluar import evaluar_isla
    base = tmp_path / 'data/reference/validacion'
    base.mkdir(parents=True)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/validacion_puntos.yaml').write_text('bootstrap_replicas: 10\nsemilla: 42\n')
    maestra = pd.DataFrame({'point_id': list('abcdef'), 'estrato': ['E1'] * 6, 'N_h': [20] * 6,
                            'W_h': [20] * 6, 'clase_dw': [1] * 6, 'clase_modelo': [1] * 6,
                            'pendiente': [1] * 6, 'elevacion': [1] * 6})
    maestra.to_csv(base / 'tabla_maestra_isabela.csv', index=False)
    meta = {'estratos': {'E1': {'N_h': 20, 'area_m2': 20}}, 'area_mapeada_pixeles': {'modelo': [20, 0, 0], 'dw': [20, 0, 0]}}
    (base / 'muestreo_isabela.json').write_text(json.dumps(meta))
    etiquetas = tmp_path / 'etiquetas.csv'
    pd.DataFrame({'point_id': list('abcdef'), 'clase_real': [3, 2, 2, 1, 1, 4], 'fuente_vhr': ['Bing'] * 6}).to_csv(etiquetas, index=False)
    monkeypatch.setattr(cubo, 'RAIZ', tmp_path)
    with pytest.raises(FileNotFoundError, match='tabla_modelo9'):
        evaluar_isla('isabela', etiquetas, modelo_nueve_clases=True)
    pd.DataFrame({'point_id': list('abcdef'), 'clase_modelo9': [0, 1, 2, 6, 7, 8], 'clase_dw9': [0, 1, 2, 6, 7, 8]}).to_csv(base / 'tabla_modelo9_isabela.csv', index=False)
    (base / 'muestreo_isabela_9c.json').write_text(json.dumps({'area_mapeada_pixeles': {'modelo': [2, 2, 2, 0, 0, 0, 2, 2, 0], 'dw': [2, 2, 2, 0, 0, 0, 2, 2, 0]}}))
    originales = {p: p.read_bytes() for p in [base / 'muestreo_isabela.json', base / 'tabla_maestra_isabela.csv']}
    res = evaluar_isla('isabela', etiquetas, modelo_nueve_clases=True)
    assert res['mapas']['modelo']['OA']['estimacion'] == pytest.approx(1)
    assert res['mapas']['dw']['area_mapeada_proporcion'] == pytest.approx([.4, .4, .2])
    tabla = pd.read_csv(tmp_path / 'results/metrics/validacion_modelo9_vs_ref_isabela.csv')
    assert len(tabla) == 36
    assert tabla.query("mapa == 'modelo' and estrato == 'todos'").clase9.tolist() == list(range(9))
    assert tabla.query("mapa == 'dw' and estrato == 'todos'").referencia_4.sum() == 1
    assert all(p.read_bytes() == contenido for p, contenido in originales.items())
    assert not (tmp_path / 'results/metrics/validacion_isabela.json').exists()
