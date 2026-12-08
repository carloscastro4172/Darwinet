import numpy as np
import pytest

from galapagos_fewshot.dynamic_world_piloto import (
    mapear_clases, mayoria_temporada, reducir_30m,
)


def test_mapeo_excluye_clases_ajenas_al_estudio():
    assert mapear_clases(np.arange(9)).tolist() == [3, 2, 2, 2, 2, 2, 0, 1, 0]


def test_mapeo_cuatro_clases_y_sin_dato():
    from galapagos_fewshot.dynamic_world_piloto import mapear_leyenda_cuatro
    assert mapear_leyenda_cuatro(np.arange(-1, 9)).tolist() == [-1, 4, 2, 3, 3, 3, 3, 1, 1, 0]


@pytest.mark.parametrize('clase', [-2, 9])
def test_mapeo_cuatro_rechaza_clases_fuera_de_rango(clase):
    from galapagos_fewshot.dynamic_world_piloto import mapear_leyenda_cuatro
    with pytest.raises(ValueError):
        mapear_leyenda_cuatro(np.array([clase]))


def test_temporada_exige_tres_observaciones_y_umbral_estricto():
    etiquetas = np.array([[[1, 1, 1]], [[1, 1, 1]], [[1, 1, 1]]])
    probabilidades = np.array([[[0.9, 0.9, 0.7]], [[0.9, 0.9, 0.7]], [[0.9, 0.7, 0.7]]])
    clases, conteos = mayoria_temporada(etiquetas, probabilidades, 0.8)
    assert conteos.tolist() == [[3, 2, 0]]
    assert clases.tolist() == [[1, -1, -1]]


def test_30m_requiere_cinco_subpixeles_validos_y_usa_moda():
    datos = np.array([[1, 1, -1, 2, 2, 2], [1, 2, -1, 1, 1, -1], [-1, -1, -1, -1, -1, -1]])
    assert reducir_30m(datos).tolist() == [[-1, 2]]


def test_umbral_incluye_probabilidad_igual():
    etiquetas = np.ones((3, 1), dtype=int)
    clases, conteos = mayoria_temporada(etiquetas, np.full((3, 1), 0.8), 0.8)
    assert clases.tolist() == [1]
    assert conteos.tolist() == [3]


def test_ventana_excluye_imagenes_fuera_de_temporada():
    from galapagos_fewshot.dynamic_world_piloto import mascara_ventana
    fechas = ['2017-01-31', '2017-02-01', '2017-05-31', '2017-06-01', '2018-03-01']
    assert mascara_ventana(fechas, 2017, '02-01', '05-31').tolist() == [False, True, True, False, False]


def test_mndwi_es_referencia_independiente_de_water():
    from galapagos_fewshot.dynamic_world_piloto import mndwi_agua
    clases = mapear_clases(np.array([0, 1]))
    agua_mndwi = mndwi_agua(np.array([0.1, 0.3]), np.array([0.2, 0.1]))
    assert clases.tolist() == [3, 2]
    assert agua_mndwi.tolist() == [False, True]


def test_filtro_coleccion_usa_fin_exclusivo_de_la_misma_temporada():
    from galapagos_fewshot.dynamic_world_piloto import filtrar_temporada

    class Coleccion:
        def filterDate(self, inicio, fin):
            return inicio, fin

    assert filtrar_temporada(Coleccion(), 2017, '02-01', '05-31') == ('2017-02-01', '2017-06-01')
    assert filtrar_temporada(Coleccion(), 2019, '06-01', '12-31') == ('2019-06-01', '2020-01-01')


def test_seleccion_bloques_es_reproducible_y_solo_entrenamiento():
    import pandas as pd
    from galapagos_fewshot.dynamic_world_piloto import seleccionar_bloques
    filas = pd.DataFrame({'bloque_x': range(12), 'bloque_y': range(12),
                          'grupo': ['entrenamiento'] * 8 + ['validacion', 'prueba'] * 2})
    seleccion = seleccionar_bloques(filas)
    assert len(seleccion) == 5
    assert (seleccion.grupo == 'entrenamiento').all()
    assert seleccion.equals(seleccionar_bloques(filas))


def test_resumen_conserva_sin_datos_y_compara_referencias_independientes():
    from galapagos_fewshot.dynamic_world_piloto import resumir_bloque
    dw = np.array([[0, 1], [6, -1]])
    esri = np.array([[3, 2], [1, 0]])
    agua = np.array([[1, 0], [0, -1]])
    resultado = resumir_bloque(dw, esri, agua, np.ones((2, 2), dtype=bool))
    assert resultado['agua'] == 1
    assert resultado['vegetacion'] == 1
    assert resultado['excluido_built'] == 1
    assert resultado['sin_dato'] == 1
    assert resultado['comparables_esri'] == 2
    assert resultado['acuerdos_esri'] == 2
    assert resultado['comparables_mndwi'] == 2
    assert resultado['acuerdos_mndwi'] == 2


def test_resumen_sin_escenas_conserva_ceros():
    from galapagos_fewshot.dynamic_world_piloto import resumir_bloque
    vacio = np.full((2, 2), -1)
    resultado = resumir_bloque(vacio, np.zeros((2, 2)), vacio, np.ones((2, 2), dtype=bool))
    assert resultado['sin_dato'] == 4
    assert resultado['agua'] == resultado['comparables_esri'] == 0


def test_procesar_escenas_conserva_filas_y_umbral_por_temporada():
    from galapagos_fewshot.dynamic_world_piloto import procesar_escenas
    etiquetas = np.ones((3, 3, 3), dtype=int)
    prob = np.full((3, 3, 3), 0.7)
    esri = np.array([[2]])
    agua = np.array([[0]])
    interior = np.array([[True]])
    filas = procesar_escenas(etiquetas, prob, esri, agua, interior)
    assert [fila['vegetacion'] for fila in filas] == [1, 1, 0]
    assert [fila['sin_dato'] for fila in filas] == [0, 0, 1]
    vacias = procesar_escenas(etiquetas[:0], prob[:0], esri, agua, interior)
    assert len(vacias) == 3 and all(fila['sin_dato'] == 1 for fila in vacias)


def test_guardar_resultados_crea_csv_json_resumen_y_figuras(tmp_path):
    from galapagos_fewshot.dynamic_world_piloto import guardar_resultados
    fila = {'bloque_x': 1, 'bloque_y': 2, 'anio': 2017, 'temporada': 'calida',
            'umbral': 0.5, 'escenas_dw': 0, 'escenas_landsat': 0,
            **__import__('galapagos_fewshot.dynamic_world_piloto', fromlist=['resumir_bloque']).resumir_bloque(
                np.full((1, 1), -1), np.zeros((1, 1)), np.full((1, 1), -1), np.ones((1, 1), bool))}
    guardar_resultados([fila], tmp_path)
    for ruta in ('results/dw_piloto/resultados.csv', 'results/dw_piloto/resultados.json',
                 'results/dw_piloto/resumen.md', 'results/figures/dw_piloto_cobertura.png',
                 'results/figures/dw_piloto_clases.png', 'results/figures/dw_piloto_mndwi.png'):
        assert (tmp_path / ruta).is_file()


def test_procesar_modos_usa_rejilla_10m_y_mantiene_tres_umbrales():
    from galapagos_fewshot.dynamic_world_piloto import procesar_modos
    modos = np.array([np.full((3, 3), 7), np.full((3, 3), 0), np.full((3, 3), -1)])
    filas = procesar_modos(modos, np.array([[1]]), np.array([[0]]), np.array([[True]]))
    assert [(f['suelo_roca'], f['agua'], f['sin_dato']) for f in filas] == [(1, 0, 0), (0, 1, 0), (0, 0, 1)]


def test_resumen_incluye_fracciones_y_concordancias():
    from galapagos_fewshot.dynamic_world_piloto import resumir_bloque
    resultado = resumir_bloque(np.array([[0, 6], [1, -1]]), np.array([[3, 0], [1, 0]]),
                               np.array([[1, -1], [0, -1]]), np.ones((2, 2), bool))
    assert resultado['fraccion_excluida'] == 0.25
    assert resultado['cobertura_agua'] == 0.25
    assert resultado['concordancia_esri'] == 0.5
    assert resultado['concordancia_mndwi'] == 1.0


def test_seleccion_completa_conserva_todos_los_bloques_de_entrenamiento():
    from pathlib import Path
    import pandas as pd
    from galapagos_fewshot.dynamic_world_piloto import seleccionar_bloques

    ruta = Path(__file__).resolve().parents[1] / 'results/stage1b_registro/particiones_sc.csv'
    bloques = pd.read_csv(ruta)
    entrenamiento = bloques.loc[bloques.grupo == 'entrenamiento']
    assert len(entrenamiento) == 113
    assert seleccionar_bloques(bloques, n=None).equals(entrenamiento)
    indices = np.random.default_rng(0).choice(len(entrenamiento), 5, replace=False)
    assert seleccionar_bloques(bloques).equals(entrenamiento.iloc[indices])


def test_guardar_resultados_completo_no_sobrescribe_piloto(tmp_path):
    from galapagos_fewshot.dynamic_world_piloto import guardar_resultados, resumir_bloque

    fila = {'bloque_x': 1, 'bloque_y': 2, 'anio': 2017, 'temporada': 'calida',
            'umbral': 0.5, 'escenas_dw': 0, 'escenas_landsat': 0,
            **resumir_bloque(np.full((1, 1), -1), np.zeros((1, 1)),
                             np.full((1, 1), -1), np.ones((1, 1), bool))}
    guardar_resultados([fila], tmp_path)
    originales = {ruta: ruta.read_bytes() for ruta in (tmp_path / 'results').rglob('*') if ruta.is_file()}
    guardar_resultados([fila], tmp_path, carpeta='results/dw_piloto_completo', prefijo='dw_piloto_completo')
    assert all(ruta.read_bytes() == contenido for ruta, contenido in originales.items())
    for nombre in ('resultados.csv', 'resultados.json', 'resumen.md'):
        assert (tmp_path / 'results/dw_piloto_completo' / nombre).is_file()
    for nombre in ('cobertura', 'mndwi', 'clases'):
        assert (tmp_path / f'results/figures/dw_piloto_completo_{nombre}.png').is_file()


def test_main_selecciona_opciones_sin_ejecutar_earth_engine(monkeypatch):
    from galapagos_fewshot import dynamic_world_piloto as piloto

    llamadas = []
    monkeypatch.setattr(piloto, 'ejecutar', lambda *args, **kwargs: llamadas.append((args, kwargs)) or [])
    piloto.main([])
    piloto.main(['--completo'])
    assert llamadas[0][1] == {}
    assert llamadas[1][1] == {'n_bloques': None, 'carpeta': 'results/dw_piloto_completo',
                              'prefijo': 'dw_piloto_completo'}
