import csv
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/informe/generar_tablas.py'


def cargar():
    spec = importlib.util.spec_from_file_location('generar_tablas', SCRIPT)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def escribir_csv(ruta, filas):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open('w', newline='', encoding='utf-8') as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=filas[0])
        escritor.writeheader()
        escritor.writerows(filas)


@pytest.fixture
def resultados(tmp_path):
    metricas = tmp_path / 'results/metrics'
    metricas.mkdir(parents=True)
    seleccion = {'parametros': {'k': 7, 'pesos': 'distance'}, 'f1_macro': 0.87654,
                 'kappa': 0.76543, 'log_loss': 0.12345}
    entrenamiento = {'modelos': {n: {'seleccion': seleccion} for n in ('mlp', 'knn', 'xgboost')}}
    metrica = {'f1_macro': 0.87654, 'kappa': 0.76543, 'recall_por_clase': [0.45678, 0.8, 0.9],
               'intervalos_95': {'f1_macro': [0.7, 0.9], 'kappa': [0.6, 0.8],
                                 'recall_por_clase': [[0, 0.7, 0.8], [1, 0.9, 1]]}}
    escenario = {'fraccion_retenida': 0.23456, 'n_bloques': 12, 'n_pixeles': 1234,
                 'modelos': {n: metrica for n in ('mlp', 'knn', 'xgboost')}, 'linea_base': metrica}
    evaluacion = {'clases': [1, 2, 3], 'escenarios': {'san_cristobal_prueba_2024': escenario,
                                                      'isabela_evaluacion_2024': escenario}}
    for nombre, datos in [('entrenamiento', entrenamiento), ('evaluacion', evaluacion)]:
        (metricas / f'{nombre}_landsat_dw.json').write_text(json.dumps(datos), encoding='utf-8')
    escribir_csv(tmp_path / 'results/dw_piloto_completo/resultados.csv', [
        {'umbral': 0.5, 'suelo_roca': 1, 'vegetacion': 2, 'agua': 1, 'sin_dato': 6, 'pixeles_aoi': 10},
        {'umbral': 0.5, 'suelo_roca': 9, 'vegetacion': 18, 'agua': 9, 'sin_dato': 54, 'pixeles_aoi': 90},
        {'umbral': 0.8, 'suelo_roca': 0, 'vegetacion': 2, 'agua': 0, 'sin_dato': 8, 'pixeles_aoi': 10}])
    escribir_csv(tmp_path / 'results/olmoearth_piloto/resultados.csv', [
        {'bloque_x': 1, 'bloque_y': 2, 'temporada': 'calida', 'mes': '2019-01', 'cobertura': 0.5,
         'resolucion_m': 240, 'salida_alto': 8, 'salida_ancho': 8, 'tiempo_bloque_s': 10, 'memoria_gpu_pico_bytes': 1048576},
        {'bloque_x': 1, 'bloque_y': 2, 'temporada': 'calida', 'mes': '2019-02', 'cobertura': 1,
         'resolucion_m': 240, 'salida_alto': 8, 'salida_ancho': 8, 'tiempo_bloque_s': 10, 'memoria_gpu_pico_bytes': 1048576}])
    return tmp_path


def test_formato_y_recall_no_estimable():
    modulo = cargar()
    assert modulo.formato_numero(0.12356) == '0.124'
    assert modulo.formato_recall(0.5, [0, 1]) == 'no estimable'
    assert modulo.formato_recall(0.5, [0.1, 0.9]) == '0.500 [0.100, 0.900]'


def test_falta_entrada_con_error_claro(tmp_path):
    with pytest.raises(FileNotFoundError, match='entrenamiento_landsat_dw.json'):
        cargar().main(tmp_path)


def test_genera_tablas_y_cifras_desde_datos_sinteticos(resultados):
    cargar().main(resultados)
    salida = resultados / 'paper/generated'
    nombres = {'tabla_validacion.tex', 'tabla_evaluacion.tex', 'tabla_recall.tex',
               'tabla_cobertura_dw.tex', 'tabla_olmoearth.tex', 'cifras.tex'}
    assert {p.name for p in salida.iterdir()} == nombres
    cifras = (salida / 'cifras.tex').read_text()
    assert r'\newcommand{\MLPfUnoSC}{0.877}' in cifras
    assert r'\newcommand{\MLPfUnoIsabela}{0.877}' in cifras
    assert r'\newcommand{\FraccionRetenidaSC}{23.5\%}' in cifras
    assert r'\newcommand{\NumBloquesPrueba}{12}' in cifras
    assert 'no estimable' in (salida / 'tabla_recall.tex').read_text()
    assert '0.877 [0.700, 0.900]' in (salida / 'tabla_evaluacion.tex').read_text()
    assert '10.0\\%' in (salida / 'tabla_cobertura_dw.tex').read_text()
    assert '75.0\\%' in (salida / 'tabla_olmoearth.tex').read_text()
    assert all('\\toprule' in (salida / n).read_text() for n in nombres - {'cifras.tex'})
