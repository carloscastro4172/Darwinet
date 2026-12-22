import json

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use('Agg')

from galapagos_fewshot import resolucion_informe as ri  # noqa: E402


def escribir(carpeta, modelo, configuracion, semilla, f1, oa, cobertura=0.7):
    def capa1(delta):
        return {'pooled': {'f1_macro': f1 + delta, 'kappa': 0.5, 'intervalos_95': {'f1_macro': [f1 - 0.01, f1 + 0.01]}},
                'cobertura_media_por_ventana': cobertura, 'ventanas_validas_medias_por_pixel': cobertura * 4, 'salidas_por_anio': 4}
    islas = ('san_cristobal', 'isabela')
    r = {'modelo': modelo, 'configuracion': configuracion, 'semilla': semilla,
         'capa1': {i: {'propios': capa1(0.0), 'comunes': capa1(0.02)} for i in islas},
         'capa2': {i: {'promedio': {'propios': {'f1_macro': f1 + 0.1, 'cobertura': 0.9}, 'comunes': {'f1_macro': f1 + 0.1, 'cobertura': 1.0}}} for i in islas},
         'capa3': {'isabela': {'promedio': {'propios': {'puntos_sin_prediccion': 2, 'metricas': {'OA': {'estimacion': oa, 'bootstrap_95': [oa - 0.05, oa + 0.05]}}},
                                            'comunes': {'puntos_sin_prediccion': 3, 'omitido': 'puntos insuficientes por estrato'}}}},
         'agregador_principal': {i: 'promedio' for i in islas}}
    (carpeta / f'{modelo}_{configuracion}_s{semilla}.json').write_text(json.dumps(r))


@pytest.fixture
def resultados(tmp_path):
    for configuracion, base in (('trimestral8', 0.6), ('mensual8', 0.5)):
        for modelo, ajuste in (('rf', 0.0), ('prithvi', -0.1)):
            for semilla, ruido in ((0, -0.01), (1, 0.01)):
                escribir(tmp_path, modelo, configuracion, semilla, base + ajuste + ruido, 0.6 + ajuste + ruido)
    return tmp_path


def test_cargar_lee_las_tres_capas_por_semilla_isla_y_conjunto(resultados):
    df = ri.cargar(resultados)
    assert len(df) == 2 * 2 * 2 * 2 * 2  # configuraciones × modelos × semillas × islas × conjuntos
    fila = df[(df.modelo == 'rf') & (df.configuracion == 'trimestral8') & (df.semilla == 0) & (df.isla == 'isabela') & (df.conjunto == 'propios')].iloc[0]
    assert fila.f1_capa1 == pytest.approx(0.59) and fila.f1_capa2 == pytest.approx(0.69) and fila.oa_capa3 == pytest.approx(0.59)
    assert (fila.oa_capa3_bajo, fila.oa_capa3_alto) == pytest.approx((0.54, 0.64)) and fila.puntos_sin_prediccion == 2
    assert df[df.isla == 'san_cristobal'].oa_capa3.isna().all()  # la capa 3 solo existe en las islas nuevas
    assert df[(df.isla == 'isabela') & (df.conjunto == 'comunes')].oa_capa3.isna().all()  # capa 3 omitida por estratos insuficientes


def test_resumen_da_media_y_desviacion_muestral_entre_semillas(resultados):
    r = ri.resumen(ri.cargar(resultados), 'f1_capa1')
    fila = r[(r.modelo == 'rf') & (r.configuracion == 'trimestral8') & (r.isla == 'isabela')].iloc[0]
    assert fila.media == pytest.approx(0.6) and fila.desviacion == pytest.approx(np.std([0.59, 0.61], ddof=1)) and fila.semillas == 2


def test_propios_frente_a_comunes_y_cobertura(resultados):
    df = ri.cargar(resultados)
    t = ri.tabla_propios_comunes(df)
    assert t.diferencia.round(6).eq(0.02).all()
    c = ri.tabla_cobertura(df)
    assert set(c.columns) >= {'salidas_por_anio', 'ventanas_validas', 'cobertura'} and np.allclose(c.cobertura, 0.7)


def test_tabla_anual_lee_la_exactitud_con_su_intervalo(tmp_path):
    for isla in ('isabela', 'fernandina'):
        pd.DataFrame({'isla': isla, 'modelo': ['A', 'A'], 'metric': ['OA', 'UA_1'], 'estimate': [0.8, 0.7], 'srs_95': ['[0.7, 0.9]'] * 2,
                      'bootstrap_95': ['[0.75, 0.85]', '[0.6, 0.8]'], 'puntos_sin_prediccion': 0}).to_csv(tmp_path / f'validacion_puntos_{isla}.csv', index=False)
    t = ri.tabla_anual(tmp_path)
    assert len(t) == 2 and t.oa.tolist() == [0.8, 0.8] and (t.bajo.iloc[0], t.alto.iloc[0]) == (0.75, 0.85)


def test_la_figura_tiene_un_panel_por_isla_y_una_curva_por_modelo(resultados):
    fig = ri.figura_metrica(ri.cargar(resultados), 'f1_capa1', 'F1', ['san_cristobal', 'isabela'])
    assert len(fig.axes) == 2 and all(len(eje.lines) >= 2 for eje in fig.axes)
    assert len(fig.legends[0].get_texts()) == 2  # solo los modelos con resultados


def test_generar_escribe_tablas_y_figuras(resultados, tmp_path, monkeypatch):
    guardadas = []
    monkeypatch.setattr(ri, 'guardar', lambda fig, nombre: guardadas.append(nombre))
    monkeypatch.setattr(ri, 'tabla_anual', lambda: pd.DataFrame({'isla': [], 'modelo': [], 'oa': [], 'bajo': [], 'alto': []}))
    df, salidas, figuras = ri.generar(resultados, tmp_path / 'tablas')
    assert {p.name for p in (tmp_path / 'tablas').glob('informe_*.csv')} == {f'informe_{n}.csv' for n in salidas}
    assert sorted(guardadas) == sorted(figuras) and len(figuras) == 4


def test_formato_ordena_modelos_y_configuraciones_y_marca_una_sola_semilla(resultados):
    df = ri.cargar(resultados)
    escribir(resultados, 'xgboost', 'trimestral8', 0, 0.5, 0.5)  # una sola semilla
    tabla = ri.formato(ri.resumen(ri.cargar(resultados), 'f1_capa1'), islas=('isabela',))
    assert list(tabla.index) == ['Random forest', 'XGBoost', 'Prithvi-EO-2.0-300M-TL (frozen)']
    assert list(tabla.columns.get_level_values(0).unique()) == ['Quarterly', 'Monthly']
    assert tabla.loc['XGBoost', ('Quarterly', 'Isabela')].endswith('(1 seed)') and '±' in tabla.loc['Random forest', ('Quarterly', 'Isabela')]
    assert len(df) > 0


def test_tablas_latex_y_macros(resultados):
    df = ri.cargar(resultados)
    tabla = ri.tabla_capas_latex(ri.resumen(df, 'f1_capa1'), ['san_cristobal', 'isabela'])
    assert tabla.count(r'\textbf') == 4 and r'\multicolumn{2}{c}{Isabela}' in tabla and r'\begin{tabular}{lcccc}' in tabla
    assert tabla.index('Random forest') < tabla.index(r'\midrule', tabla.index('Random forest')) < tabla.index('Prithvi')  # familias separadas por \midrule
    cobertura = ri.tabla_cobertura_latex(df)
    assert 'FernandinaSan' not in cobertura and 'Quarterly & 4' in cobertura
    anual = pd.DataFrame({'isla': ['isabela', 'fernandina'], 'modelo': ['MLP-CE'] * 2, 'oa': [0.6, 0.5], 'bajo': [0.5, 0.4], 'alto': [0.7, 0.6]})
    assert '0.600 [0.500, 0.700]' in ri.tabla_anual_latex(anual)
    cifras = ri.cifras_latex(df, anual, {('san_cristobal', 'entrenamiento'): 113, ('isabela', 'evaluacion'): 497})
    nombres = [linea.split('{')[1].rstrip('}').lstrip('\\') for linea in cifras.splitlines()]
    assert all(n.isalpha() for n in nombres) and len(nombres) == len(set(nombres))  # macros solo con letras y sin repetidos
    assert r'\newcommand{\BloquesSCTrain}{113}' in cifras and r'\newcommand{\OAMLPIsa}{0.600}' in cifras and r'\newcommand{\SemillasPixel}{2}' in cifras
    with pytest.raises(ValueError):
        ri.macro('Con1Digito', 1)
