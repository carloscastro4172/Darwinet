import numpy as np
import pytest

from galapagos_fewshot.extraer_entrenamiento import (
    etiquetas_temporada, etiquetas_modo, mezclar_bandas, guardar_bloque,
)


def test_etiquetas_exigen_tres_observaciones_y_cinco_subpixeles():
    etiquetas = np.ones((3, 3, 6), dtype=int)
    probabilidades = np.full(etiquetas.shape, 0.5)
    probabilidades[2, :, :3] = 0.49
    probabilidades[2, 1:, 3:] = 0.49
    assert etiquetas_temporada(etiquetas, probabilidades).tolist() == [[-1, -1]]
    probabilidades[2, 1, 3:5] = 0.5
    assert etiquetas_temporada(etiquetas, probabilidades).tolist() == [[-1, 2]]


def test_modo_excluye_clases_ajenas():
    assert etiquetas_modo(np.full((3, 3), 6)).tolist() == [[-1]]
    assert etiquetas_modo(np.full((3, 3), 7)).tolist() == [[1]]


def test_modo_selecciona_leyenda_y_conserva_exclusion():
    modo = np.repeat(np.repeat(np.arange(-1, 9)[None, :], 3, axis=0), 3, axis=1)
    assert etiquetas_modo(modo, leyenda=4).tolist() == [[-1, 4, 2, 3, 3, 3, 3, 1, 1, 0]]
    esperado = [[-1, 3, 2, 2, 2, 2, 2, -1, 1, -1]]
    assert etiquetas_modo(modo, leyenda=3).tolist() == esperado
    assert etiquetas_modo(modo).tolist() == esperado


def test_modo_rechaza_leyenda_desconocida():
    with pytest.raises(ValueError):
        etiquetas_modo(np.zeros((3, 3), dtype=int), leyenda=5)


def test_mezcla_bandas_con_nan():
    escenas = np.array([[[[1, np.nan]], [[3, 5]]], [[[3, np.nan]], [[np.nan, 7]]]])
    resultado = mezclar_bandas(escenas)
    np.testing.assert_allclose(resultado, [[[2, np.nan]], [[3, 6]]], equal_nan=True)
    assert resultado.dtype == np.float32


def test_guardar_npz_con_formas_y_metadatos(tmp_path):
    etiquetas = np.full((2, 64, 64), -1, dtype=np.int8)
    entradas = np.full((2, 6, 64, 64), np.nan, dtype=np.float32)
    ruta = guardar_bloque(tmp_path, 4, 5, 2017, ['calida', 'garua'], [3, 4], [5, 6], etiquetas, entradas)
    with np.load(ruta, allow_pickle=False) as datos:
        assert set(datos.files) == {'etiquetas', 'entradas', 'bloque_x', 'bloque_y', 'anio', 'temporadas', 'escenas_dw', 'escenas_landsat'}
        assert datos['etiquetas'].shape == (2, 64, 64)
        assert datos['etiquetas'].dtype == np.int8
        assert datos['entradas'].shape == (2, 6, 64, 64)
        assert datos['entradas'].dtype == np.float32
        assert datos['temporadas'].tolist() == ['calida', 'garua']
        assert datos['escenas_dw'].tolist() == [3, 4]
        assert datos['escenas_landsat'].tolist() == [5, 6]
        assert [datos['bloque_x'].item(), datos['bloque_y'].item(), datos['anio'].item()] == [4, 5, 2017]


def test_main_evaluacion_selecciona_particion_y_destino(monkeypatch, tmp_path):
    import pandas as pd
    import pytest
    import yaml
    import galapagos_fewshot.extraer_entrenamiento as modulo

    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/stage1b.yaml').write_text(yaml.safe_dump({
        'particiones': {'archivos_congelados': {'sc': 'sc.csv', 'isabela': 'isabela.csv'}}
    }))
    pd.DataFrame({'bloque_x': [1, 2], 'bloque_y': [1, 2],
                  'grupo': ['prueba', 'validacion']}).to_csv(tmp_path / 'sc.csv', index=False)
    pd.DataFrame({'bloque_x': [3, 4], 'bloque_y': [3, 4],
                  'grupo': ['evaluacion', 'adaptacion']}).to_csv(tmp_path / 'isabela.csv', index=False)
    monkeypatch.setattr(modulo, '__file__', str(tmp_path / 'src/galapagos_fewshot/modulo.py'))
    llamadas = []
    monkeypatch.setattr(modulo, 'extraer', lambda *args, **kwargs: llamadas.append((args, kwargs)) or [])
    for grupo, isla, x in [('prueba', 'san_cristobal', 1), ('evaluacion', 'isabela', 3)]:
        modulo.main(['--evaluacion', '--grupo', grupo, '--anios', '2024'])
        args, kwargs = llamadas[-1]
        assert args[1]['bloque_x'].tolist() == [x]
        assert args[2] == [2024]
        assert args[3] == tmp_path / 'data/interim/evaluacion' / isla / grupo
        assert kwargs == {'evaluacion': True, 'isla': isla, 'grupo': grupo}
    for grupo in ['entrenamiento', 'validacion']:
        with pytest.raises((ValueError, SystemExit)):
            modulo.main(['--evaluacion', '--grupo', grupo, '--anios', '2024'])
    with pytest.raises(SystemExit):
        modulo.main(['--grupo', 'evaluacion', '--anios', '2024'])
    modulo.main(['--grupo', 'validacion', '--anios', '2023'])
    args, kwargs = llamadas[-1]
    assert args[1]['bloque_x'].tolist() == [2]
    assert args[3] == tmp_path / 'data/interim/entrenamiento/validacion'
    assert kwargs == {}


def test_extraer_restringe_evaluacion_sin_ejecutar_earth_engine(monkeypatch, tmp_path):
    import sys
    import types
    import pandas as pd
    import pytest
    import yaml
    from galapagos_fewshot.extraer_entrenamiento import extraer
    import galapagos_fewshot.stage1b_registro as registro

    (tmp_path / 'configs').mkdir()
    cfg = {
        'particiones': {'archivos_congelados': {'sc': 'sc.csv', 'isabela': 'isabela.csv'}, 'bloque_m': 1920},
        'islas': {'crs': {'san_cristobal': 'EPSG:32716', 'isabela': 'EPSG:32715'},
                  'aoi': {'san_cristobal': 'sc.geojson', 'isabela': 'isabela.geojson'}},
        'composicion': {'temporadas': {}},
        'evaluacion': {'sc_prueba': {'anios': [2024]}, 'isabela_evaluacion': {'anios': [2024]}},
    }
    (tmp_path / 'configs/stage1b.yaml').write_text(yaml.safe_dump(cfg))
    pd.DataFrame({'bloque_x': [1, 2], 'bloque_y': [1, 2],
                  'grupo': ['prueba', 'validacion']}).to_csv(tmp_path / 'sc.csv', index=False)
    pd.DataFrame({'bloque_x': [3, 4], 'bloque_y': [3, 4],
                  'grupo': ['evaluacion', 'adaptacion']}).to_csv(tmp_path / 'isabela.csv', index=False)
    class DetenerAntesDeEE(Exception):
        pass
    def aoi(ruta, crs):
        raise DetenerAntesDeEE((ruta.name, crs))
    monkeypatch.setattr(registro, '_aoi_proyectada', aoi)
    monkeypatch.setitem(sys.modules, 'ee', types.ModuleType('ee'))
    for isla, grupo, bloque, nombre, crs in [
        ('san_cristobal', 'prueba', (1, 1), 'sc.geojson', 'EPSG:32716'),
        ('isabela', 'evaluacion', (3, 3), 'isabela.geojson', 'EPSG:32715'),
    ]:
        with pytest.raises(DetenerAntesDeEE) as exc:
            extraer(tmp_path, [bloque], [2024], tmp_path, evaluacion=True, isla=isla, grupo=grupo)
        assert exc.value.args[0] == (nombre, crs)
        for anio in [2021, 2023, 2025]:
            with pytest.raises(ValueError):
                extraer(tmp_path, [bloque], [anio], tmp_path, evaluacion=True, isla=isla, grupo=grupo)
        with pytest.raises(ValueError):
            extraer(tmp_path, [bloque], [2024], tmp_path)
        with pytest.raises(ValueError):
            extraer(tmp_path, [bloque], [2024], tmp_path, isla=isla, grupo=grupo)
    for isla, grupo, bloque in [('san_cristobal', 'validacion', (2, 2)),
                                ('isabela', 'adaptacion', (4, 4)),
                                ('isabela', 'prueba', (3, 3)),
                                ('san_cristobal', 'prueba', (2, 2))]:
        with pytest.raises(ValueError):
            extraer(tmp_path, [bloque], [2024], tmp_path, evaluacion=True, isla=isla, grupo=grupo)


def test_guardar_conteos_a_diez_metros(tmp_path):
    conteos = np.zeros((2, 9, 192, 192), dtype=np.uint8)
    conteos[0, 2] = 3
    conteos[1, 7] = 5
    entradas = np.zeros((2, 6, 64, 64), dtype=np.float32)
    ruta = guardar_bloque(tmp_path, 4, 5, 2017, ['calida', 'garua'], [3, 5], [5, 6],
                          None, entradas, conteos=conteos, mar=np.zeros((64, 64), dtype=bool))
    with np.load(ruta) as datos:
        assert 'etiquetas' not in datos.files
        assert datos['conteos'].shape == (2, 9, 192, 192)
        assert datos['conteos'].dtype == np.uint8
        np.testing.assert_array_equal(datos['conteos'].sum(axis=1)[:, 0, 0], [3, 5])
        np.testing.assert_array_equal(datos['entradas'], entradas)


def test_main_conteos_usa_destino_nuevo_y_admite_salida(monkeypatch, tmp_path):
    import pandas as pd
    import yaml
    import galapagos_fewshot.extraer_entrenamiento as modulo

    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/stage1b.yaml').write_text(yaml.safe_dump({
        'particiones': {'archivos_congelados': {'sc': 'sc.csv'}}
    }))
    pd.DataFrame({'bloque_x': [1], 'bloque_y': [2], 'grupo': ['entrenamiento']}).to_csv(
        tmp_path / 'sc.csv', index=False)
    monkeypatch.setattr(modulo, '__file__', str(tmp_path / 'src/galapagos_fewshot/modulo.py'))
    llamadas = []
    monkeypatch.setattr(modulo, 'extraer', lambda *args, **kwargs: llamadas.append((args, kwargs)) or [])
    argumentos = ['--grupo', 'entrenamiento', '--anios', '2017', '--conteos']
    modulo.main(argumentos)
    assert llamadas[-1][0][3] == tmp_path / 'data/interim/entrenamiento_conteos'
    assert llamadas[-1][1] == {'conteos': True}
    modulo.main(argumentos + ['--salida', str(tmp_path / 'otra')])
    assert llamadas[-1][0][3] == tmp_path / 'otra'


def test_conteos_no_admite_destino_de_entrenamiento(tmp_path):
    from galapagos_fewshot.extraer_entrenamiento import extraer

    with pytest.raises(ValueError, match='sobrescribir'):
        extraer(tmp_path, [], [], tmp_path / 'data/interim/entrenamiento/validacion', conteos=True)


def test_guardar_conteos_incluye_mar(tmp_path):
    mar = np.zeros((64, 64), dtype=bool)
    mar[:, :3] = True
    ruta = guardar_bloque(tmp_path, 1, 2, 2017, ['calida', 'garua'], [1, 1], [1, 1],
                          None, np.zeros((2, 6, 64, 64)),
                          conteos=np.zeros((2, 9, 192, 192)), mar=mar)
    with np.load(ruta) as datos:
        assert set(datos.files) == {'conteos', 'mar', 'entradas', 'bloque_x', 'bloque_y', 'anio',
                                    'temporadas', 'escenas_dw', 'escenas_landsat'}
        assert datos['mar'].shape == (64, 64)
        assert datos['mar'].dtype == np.bool_
        np.testing.assert_array_equal(datos['mar'], mar)


def test_main_mascara_actual_y_confianza(monkeypatch, tmp_path):
    import pandas as pd
    import yaml
    import galapagos_fewshot.extraer_entrenamiento as modulo
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/stage1b.yaml').write_text(yaml.safe_dump({
        'particiones': {'archivos_congelados': {'sc': 'sc.csv'}}}))
    pd.DataFrame({'bloque_x': [1], 'bloque_y': [2], 'grupo': ['validacion']}).to_csv(tmp_path / 'sc.csv', index=False)
    monkeypatch.setattr(modulo, '__file__', str(tmp_path / 'src/galapagos_fewshot/modulo.py'))
    llamadas = []
    monkeypatch.setattr(modulo, 'extraer', lambda *args, **kwargs: llamadas.append((args, kwargs)) or [])
    args = ['--grupo', 'validacion', '--anios', '2017']
    modulo.main(args)
    predeterminado = llamadas[-1]
    modulo.main(args + ['--mascara', 'actual'])
    assert llamadas[-1][1] == predeterminado[1]
    modulo.main(args + ['--mascara', 'confianza'])
    assert llamadas[-1][1]['mascara'] == 'confianza'
    modulo.main(args + ['--mascara', 'confianza_b2'])
    assert llamadas[-1][1]['mascara'] == 'confianza_b2'


def test_extraer_aplica_mascara_por_escena(monkeypatch, tmp_path):
    import sys
    import types
    import pandas as pd
    import yaml
    from shapely.geometry import box
    import galapagos_fewshot.extraer_entrenamiento as modulo
    import galapagos_fewshot.stage1b_registro as registro

    class Imagen:
        def __init__(self, valores, qa=None):
            self.valores = np.asarray(valores)
            self.qa = qa
        def select(self, banda):
            if banda == 'QA_PIXEL':
                return Imagen(self.qa)
            if banda == 'QA_RADSAT':
                return Imagen(np.zeros_like(self.qa))
            return Imagen(self.valores)
        def bitwiseAnd(self, valor):
            return Imagen(self.valores.astype(int) & valor)
        def eq(self, valor):
            return Imagen(self.valores == valor)
        def lt(self, valor):
            return Imagen(self.valores < valor)
        def lte(self, valor):
            return Imagen(self.valores <= valor)
        def And(self, otra):
            return Imagen(self.valores & otra.valores)
        def multiply(self, valor):
            return Imagen(self.valores * valor)
        def add(self, valor):
            return Imagen(self.valores + valor)
        def updateMask(self, mascara):
            return Imagen(np.where(mascara.valores, self.valores, np.nan))
        def unmask(self, valor):
            return Imagen(np.where(np.isnan(self.valores), valor, self.valores))
        def toFloat(self):
            return self

    class Coleccion:
        def __init__(self, escenas):
            self.escenas = escenas
        def filterBounds(self, region):
            return self
        def size(self):
            return types.SimpleNamespace(getInfo=lambda: len(self.escenas))
        def map(self, funcion):
            return Coleccion([funcion(imagen) for imagen in self.escenas])
        def median(self):
            return Imagen(modulo.mezclar_bandas([imagen.valores for imagen in self.escenas]))

    qa = np.zeros((1, 3, 3), dtype=int)
    qa[:, :, 2] = 2 << 8
    escenas = [Imagen(np.full((1, 3, 3), (valor + 0.2) / 0.0000275), qa)
               for valor in (0.25, 0.15)]
    ee = types.ModuleType('ee')
    ee.Initialize = lambda **kwargs: None
    ee.Geometry = lambda geom: geom
    ee.ImageCollection = lambda nombre: Coleccion([] if nombre == 'dw' else escenas)
    monkeypatch.setitem(sys.modules, 'ee', ee)
    monkeypatch.setenv('EE_PROJECT', 'simulado')
    monkeypatch.setattr(registro, '_aoi_proyectada', lambda ruta, crs: box(0, 0, 90, 90))
    monkeypatch.setattr(modulo, 'filtrar_temporada', lambda coleccion, *args, **kwargs: coleccion)
    monkeypatch.setattr(modulo, '_descargar', lambda imagen, *args: imagen.valores)
    (tmp_path / 'configs').mkdir()
    cfg = {'particiones': {'archivos_congelados': {'sc': 'sc.csv'}, 'bloque_m': 90},
           'islas': {'crs': {'san_cristobal': 'EPSG:32716'}, 'aoi': {'san_cristobal': 'sc.geojson'}},
           'referencia_dynamic_world': {'coleccion': 'dw'},
           'composicion': {'temporadas': {'calida': {}}, 'sensores': ['landsat'],
                           'bandas': ['SR_B2'], 'escala': {'multiplicador': 0.0000275, 'desplazamiento': -0.2}}}
    (tmp_path / 'configs/stage1b.yaml').write_text(yaml.safe_dump(cfg))
    pd.DataFrame({'bloque_x': [0], 'bloque_y': [0], 'grupo': ['validacion']}).to_csv(tmp_path / 'sc.csv', index=False)
    for modo, esperado in [('actual', [0.2, 0.2, 0.2]),
                           ('confianza', [0.2, 0.2, np.nan]),
                           ('confianza_b2', [0.15, 0.15, np.nan])]:
        ruta = modulo.extraer(tmp_path, [(0, 0)], [2017], tmp_path / modo, mascara=modo)[0]
        with np.load(ruta) as datos:
            np.testing.assert_allclose(datos['entradas'][0, 0, 0], esperado, atol=1e-6, equal_nan=True)
