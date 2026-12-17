import numpy as np
import pytest
from sklearn.metrics import precision_recall_fscore_support

from galapagos_fewshot import dw_auditoria as auditoria


def test_metricas_por_clase_contra_sklearn():
    matriz = np.eye(9, dtype=int) * 4
    matriz[0, 1] = 2
    matriz[1, 0] = 1
    y = np.repeat(np.arange(9), matriz.sum(axis=1))
    pred = np.concatenate([np.repeat(np.arange(9), fila) for fila in matriz])
    esperado = precision_recall_fscore_support(y, pred, labels=range(9))
    tabla = auditoria.metricas_por_clase(matriz)
    for nombre, valores in zip(('precision', 'recall', 'f1'), esperado):
        np.testing.assert_allclose(tabla.loc[:8, nombre].astype(float), valores)
    assert tabla.loc[0, 'iou'] == pytest.approx(4 / 7)


def test_clase_sin_soporte_da_nan_no_cero():
    matriz = np.eye(9, dtype=int)
    matriz[8] = 0
    tabla = auditoria.metricas_por_clase(matriz)
    assert tabla.loc[8, 'soporte_cero']
    assert tabla.loc[8, ['precision', 'recall', 'f1', 'iou']].isna().all()
    assert tabla.iloc[-1]['n_clases_promediadas'] == 8


def test_tamano_muestra_valores_conocidos():
    assert [auditoria.tamano_muestra(d) for d in (.10, .07, .05)] == [97, 196, 385]


def test_verificar_insumos_falla_si_falta_un_anio(tmp_path, monkeypatch):
    monkeypatch.setattr(auditoria, 'RAIZ', tmp_path)
    monkeypatch.setattr(auditoria, '_protocolo', lambda: {'isla': [2022]})
    with pytest.raises(FileNotFoundError):
        auditoria.verificar_insumos()


def test_empate_asigna_indice_menor(tmp_path, monkeypatch):
    carpeta = tmp_path / 'data/processed/dw_cubo'
    carpeta.mkdir(parents=True)
    votos = np.zeros((9, 1, 1))
    votos[6, 0, 0] = votos[7, 0, 0] = 2
    np.savez(carpeta / 'isla_2022.npz', conteos=votos, tierra=np.ones((1, 1), dtype=bool))
    monkeypatch.setattr(auditoria, 'RAIZ', tmp_path)
    resultado = auditoria.diagnostico_resolucion('isla', 2022, 6)
    assert resultado['modal_30m'] == 1
    assert resultado['modal_y_empate'] == 1
    assert resultado['segunda_clase_mas_votada'] == 7


def test_transicion_filas_suman_n_por_clase(tmp_path, monkeypatch):
    base = tmp_path / 'data/processed'
    for carpeta in ('dw_cubo', 'dw_limpio'):
        (base / carpeta).mkdir(parents=True)
    votos = np.zeros((9, 1, 3))
    votos[0, 0, 0] = votos[1, 0, 1] = votos[1, 0, 2] = 1
    np.savez(base / 'dw_cubo/isla_2022.npz', conteos=votos, tierra=np.ones((1, 3), dtype=bool))
    np.savez(base / 'dw_limpio/isla_2022.npz', etiquetas9=np.array([[1, 1, 0]]))
    monkeypatch.setattr(auditoria, 'RAIZ', tmp_path)
    matriz = auditoria.transicion_crudo_limpio('isla', 2022)
    assert matriz.sum(axis=1).tolist() == [1, 2, 0, 0, 0, 0, 0, 0, 0]


def test_embudo_monotono_y_umbral_cero(tmp_path, monkeypatch):
    import json
    import yaml
    from galapagos_fewshot import dw_datos, dw_limpieza
    base = tmp_path / 'data/processed'
    for carpeta in ('dw_cubo', 'dw_limpio'):
        (base / carpeta).mkdir(parents=True)
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'configs/dw_destilacion.yaml').write_text(yaml.safe_dump({'tau_principal': .5}))
    (tmp_path / 'configs/stage1b.yaml').write_text(yaml.safe_dump({'particiones': {'bloque_m': 1920}}))
    votos = np.zeros((9, 1, 2), dtype='float32')
    votos[6, 0] = [1, 1]
    votos[7, 0, 1] = .1
    np.savez(base / 'dw_cubo/isabela_2022.npz', conteos=votos, tierra=np.ones((1, 2), bool),
             meses_validos=np.array([[12, 12]]), transform=np.array([30, 0, 0, 0, -30, 0]))
    np.savez(base / 'dw_limpio/isabela_2022.npz', etiquetas9=np.array([[6, 6]]))
    monkeypatch.setattr(auditoria, 'RAIZ', tmp_path)
    monkeypatch.setattr(auditoria, '_protocolo', lambda: {'isabela': [2022]})
    monkeypatch.setattr(dw_limpieza, 'mascara_bloques', lambda *args: np.ones((1, 2), bool))
    monkeypatch.setattr(dw_datos, 'cargar_isla', lambda *args: {'fila': np.array([0, 0]), 'columna': np.array([0, 1])})
    resultado = auditoria.embudo_clase('isabela', 2022, 6, umbrales={'6': 0})
    valores = [etapa['n'] for etapa in resultado['grupos']['adaptacion']]
    assert valores == [2, 2, 2, 1, 1, 1]


def test_wilson_contra_valor_conocido():
    np.testing.assert_allclose(auditoria.wilson(50, 100), [.404, .596], atol=.001)


def test_inventario_marca_built_sin_referencia_independiente():
    tabla = auditoria.inventario_independiente()
    assert not tabla[tabla.clase.isin(['built', 'crops'])].puede_evaluar.any()


@pytest.mark.parametrize('nombre', ['embudo', 'distribucion', 'transicion', 'metricas', 'entropia', 'mapas', 'evidencia', 'validacion', 'muestreo'])
def test_figuras_con_datos_sinteticos(tmp_path, monkeypatch, nombre):
    import pandas as pd
    from galapagos_fewshot import dw_auditoria_figuras as fig
    monkeypatch.setattr(fig, 'METRICAS', tmp_path / 'metrics')
    monkeypatch.setattr(fig, 'FIGURAS', tmp_path / 'figures')
    monkeypatch.setattr(fig, 'RAIZ', tmp_path)
    monkeypatch.setattr(fig, '_anios_entrenamiento', lambda: [2024])
    fig.METRICAS.mkdir()
    clases, islas = fig._clases(), fig.ISLAS
    def guardar(nombre_archivo, filas):
        pd.DataFrame(filas).to_csv(fig.METRICAS / nombre_archivo, index=False)
    if nombre == 'embudo':
        filas = [dict(isla=i, anio=2024, clase=c, grupo=('entrenamiento' if i=='san_cristobal' else 'adaptacion'), etapa=e, n=10, exploratorio=False)
                 for i in islas for c in ('built','water','crops','bare') for e in ('moda_30m','tau','entropia')]
        guardar('auditoria_9c_embudo.csv', filas)
        fig.figura_embudo(); fig.figura_embudo(('water','crops','bare'))
    elif nombre == 'distribucion':
        guardar('auditoria_9c_distribucion.csv', [dict(isla=i,anio=2024,clase=c,fuente=f,n=2) for i in islas for c in clases for f in ('raw','clean','retained clean')])
        fig.figura_distribucion()
    elif nombre == 'transicion':
        for i in islas:
            guardar(f'auditoria_9c_transicion_{i}.csv', [dict(crudo=c,limpio=d,fraccion_fila=float(c==d)) for c in clases for d in clases])
        fig.figura_transicion()
    elif nombre == 'metricas':
        for i in islas:
            for comp in ('limpio_vs_crudo','estudiante_vs_limpio','estudiante_vs_crudo'):
                guardar(f'auditoria_9c_metricas_{i}_{comp}.csv', [dict(clase=c,semilla=0,soporte_ref=1,precision=.5,recall=.5,f1=.5,iou=.5) for c in range(9)])
        fig.figura_metricas()
    elif nombre == 'entropia':
        guardar('auditoria_9c_entropia.csv', [dict(clase=c,anio=2024,entropia=q,cuantil=q) for c in clases for q in (0.,1.)])
        fig.figura_entropia()
    elif nombre == 'mapas':
        monkeypatch.setattr(auditoria, 'componentes_asentamientos', lambda isla: (np.ones((2,2),int), [1], np.array([0,4]), np.ones((2,2),bool), 30))
        for carpeta in ('dw_cubo','dw_limpio'):
            (tmp_path / 'data/processed' / carpeta).mkdir(parents=True)
        for i in islas:
            votos=np.zeros((9,2,2)); votos[6]=1
            np.savez(tmp_path / f'data/processed/dw_cubo/{i}_2024.npz', conteos=votos,tierra=np.ones((2,2),bool),transform=[30,0,0,0,-30,0])
            np.savez(tmp_path / f'data/processed/dw_limpio/{i}_2024.npz', etiquetas9=np.full((2,2),6),retenido=np.ones((2,2),bool))
        fig.figura_mapas()
    elif nombre == 'evidencia':
        guardar('auditoria_9c_inventario_independiente.csv',[dict(isla=i,clase=c,fuente='manual',puede_evaluar=True,n_puntos_o_pixeles=10) for i in islas for c in clases])
        fig.figura_evidencia()
    elif nombre == 'validacion':
        for i in ('isabela','fernandina'):
            guardar(f'auditoria_9c_validacion_3c_{i}.csv',[dict(mapa=m,clase=c,recall_muestral=.5,recall_wilson_inferior=.4,recall_wilson_superior=.6) for m in ('raw','clean','student') for c in (1,2,3)])
        fig.figura_validacion()
    else:
        guardar('auditoria_9c_diseno_muestreo.csv',[dict(semiancho=d,n_requerido=n) for d,n in ((.1,97),(.07,196),(.05,385))])
        fig.figura_muestreo()
    assert list(fig.FIGURAS.glob('*.png'))
    assert list(fig.FIGURAS.glob('*.pdf'))


def test_control_fernandina_cero_tras_regla_b():
    for anio in auditoria._protocolo()['fernandina']:
        with np.load(auditoria.RAIZ / f'data/processed/dw_limpio/fernandina_{anio}.npz') as limpio:
            assert not np.isin(limpio['etiquetas9'], [4, 6]).any()


def test_marco_no_incluye_puntos_manuales_existentes(tmp_path, monkeypatch):
    import json
    import pandas as pd
    base = tmp_path / 'data/processed'
    for sub in ('dw_cubo','dw_limpio'):
        (base / sub).mkdir(parents=True)
    (tmp_path / 'data/reference/validacion').mkdir(parents=True)
    (tmp_path / 'results/metrics').mkdir(parents=True)
    votos = np.zeros((9, 9, 9), dtype='float32'); votos[0] = 1
    np.savez(base / 'dw_cubo/isabela_2024.npz', conteos=votos, tierra=np.ones((9,9),bool), transform=[30,0,0,0,-30,0])
    np.savez(base / 'dw_limpio/isabela_2024.npz', retenido=np.ones((9,9),bool))
    (tmp_path / 'results/metrics/dw_umbrales_entrenamiento.json').write_text(json.dumps({'umbrales': {str(c): 0 for c in range(9)}}))
    pd.DataFrame({'fila':[4], 'columna':[4]}).to_csv(tmp_path / 'data/reference/validacion/tabla_maestra_isabela.csv',index=False)
    monkeypatch.setattr(auditoria, 'RAIZ', tmp_path)
    monkeypatch.setattr(auditoria, '_protocolo', lambda: {'isabela': [2024]})
    monkeypatch.setattr(auditoria, 'componentes_asentamientos', lambda isla: (np.zeros((9,9),int), [], np.array([81]), np.ones((9,9),bool), 30))
    tabla = auditoria.marco_de_muestreo('isabela')
    n = tabla[(tabla.clase=='water') & (tabla.lado=='inside')].n_disponible.sum()
    yy, xx = np.indices((9,9))
    assert n == int((30*np.hypot(yy-4,xx-4) >= 100).sum())


def test_embudo_reproduce_soporte_del_estudiante():
    import json
    datos = auditoria._muestra_estudiante()
    conteos = np.bincount(datos['y9'][datos['retenido']], minlength=9)
    esperado = json.loads((auditoria.RAIZ / 'results/metrics/dw_student_limpio_sce_0_9c.json').read_text())['conteos_clase']
    np.testing.assert_array_equal(conteos, esperado)
    assert conteos[6] == 192


def test_razon_area_10m_30m(tmp_path, monkeypatch):
    carpeta = tmp_path / 'data/processed/dw_cubo'; carpeta.mkdir(parents=True)
    votos = np.zeros((9,1,1)); votos[6,0,0] = 1
    np.savez(carpeta / 'isla_2022.npz', conteos=votos, tierra=np.ones((1,1),bool))
    monkeypatch.setattr(auditoria, 'RAIZ', tmp_path)
    monkeypatch.setattr(auditoria, 'votos_modales_10m', lambda isla, anio: np.array([0,0,0,0,0,0,9,0,0]))
    r = auditoria.diagnostico_resolucion('isla', 2022, 6)
    assert r['razon_conteo_px'] == 9
    assert r['razon_area_10m_30m'] == 1


def test_control_fernandina_denominadores_comunes():
    import pandas as pd
    tabla = pd.read_csv(auditoria.RAIZ / 'results/metrics/auditoria_9c_control_fernandina.csv')
    assert (tabla.groupby(['anio','bloque','clase']).n_pixeles_base.nunique() == 1).all()


def test_estratos_proximidad_suman_total(monkeypatch, tmp_path):
    import json
    import pandas as pd
    base = tmp_path / 'data/processed'
    for carpeta in ('dw_cubo', 'dw_limpio'):
        (base / carpeta).mkdir(parents=True)
    (tmp_path / 'results/metrics').mkdir(parents=True)
    votos = np.zeros((9,9,9), dtype='float32'); votos[6] = 1
    np.savez(base / 'dw_cubo/isla_2024.npz', conteos=votos, tierra=np.ones((9,9),bool), transform=[30,0,0,0,-30,0])
    np.savez(base / 'dw_limpio/isla_2024.npz', retenido=np.ones((9,9),bool))
    (tmp_path / 'results/metrics/dw_umbrales_entrenamiento.json').write_text(json.dumps({'umbrales': {str(c): 0 for c in range(9)}}))
    componentes = np.zeros((9,9),int); componentes[4,4] = 1
    monkeypatch.setattr(auditoria, 'RAIZ', tmp_path)
    monkeypatch.setattr(auditoria, '_protocolo', lambda: {'isla':[2024]})
    monkeypatch.setattr(auditoria, 'componentes_asentamientos', lambda isla: (componentes,[1],np.array([80,1]),np.ones((9,9),bool),30))
    tabla = auditoria.marco_de_muestreo('isla')
    built = tabla[(tabla.clase=='built') & (tabla.lado=='inside')]
    assert set(built.proximidad_asentamiento) == {'within component', 'within 500 m', 'farther than 500 m'}
    assert built.n_disponible.sum() == 81
