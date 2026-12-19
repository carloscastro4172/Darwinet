from galapagos_fewshot.resolucion_disponibilidad import Ventana, ventanas_del_anio


def test_veintinueve_ventanas_por_anio():
    ventanas = ventanas_del_anio(2024)
    assert len(ventanas) == 29
    assert sum(v.tipo == 'mes' for v in ventanas) == 12
    assert sum(v.tipo == 'trimestre' for v in ventanas) == 4
    assert sum(v.tipo == 'anio' for v in ventanas) == 1
    assert sum(v.tipo == 'movil12' for v in ventanas) == 12


def test_movil12_marzo_2022_cruza_2021():
    v = next(v for v in ventanas_del_anio(2022) if v.tipo == 'movil12' and v.indice == 3)
    assert (v.inicio, v.fin, v.anios_tocados) == ((2021, 4), (2022, 3), (2021, 2022))


def test_movil12_diciembre_es_el_anio():
    v = next(v for v in ventanas_del_anio(2023) if v.tipo == 'movil12' and v.indice == 12)
    assert (v.inicio, v.fin, v.anios_tocados) == ((2023, 1), (2023, 12), (2023,))


def test_trimestre_dos():
    v = next(v for v in ventanas_del_anio(2024) if v.tipo == 'trimestre' and v.indice == 2)
    assert v.inicio == (2024, 4) and v.fin == (2024, 6)


import json

from galapagos_fewshot.resolucion_disponibilidad import consultar_con_reintentos

def test_reintenta_y_registra_error():
    cfg = {'reintentos': 2, 'espera_s': 0}
    r = consultar_con_reintentos(lambda *a: (_ for _ in ()).throw(RuntimeError('cuota')), None, None, cfg, dormir=lambda _: None)
    assert r['error'] == 'cuota' and r['intentos'] == 2 and r['frac_ge1'] is None

def test_reintento_exitoso():
    llamadas = [0]
    def q(*a):
        llamadas[0] += 1
        if llamadas[0] < 3: raise RuntimeError('temporal')
        return {'escenas': 1, 'frac_ge1': .7, 'frac_ge3': .2, 'obs_media': 2.}
    assert consultar_con_reintentos(q, None, None, {'reintentos': 3, 'espera_s': 0}, dormir=lambda _: None)['intentos'] == 3

def test_sin_escenas_es_cobertura_cero():
    r = consultar_con_reintentos(lambda *a: {'escenas': 0, 'frac_ge1': 0., 'frac_ge3': 0., 'obs_media': 0.}, None, None, {})
    assert r['frac_ge1'] == 0. and r['error'] is None

from galapagos_fewshot.resolucion_disponibilidad import diagnosticar_isla, veredicto_g1

def test_reanudacion_y_anios_tocados(tmp_path):
    cfg={'salida':str(tmp_path),'anios':{'isabela':[2022]},'hilos':2,'reintentos':1,'espera_s':0}
    path=tmp_path/'disponibilidad_isabela.json'
    path.write_text(json.dumps({'isabela':{'2022':{'mes':{'1':{'error':None,'frac_ge1':.2}},'movil12':{'3':{'error':'cuota'}}}}}))
    calls=[]
    def q(aoi,v,*args): calls.append(v); return {'escenas':1,'frac_ge1':.5,'frac_ge3':.2,'obs_media':1.}
    result=diagnosticar_isla('isabela',q,cfg=cfg,construir_aoi=lambda isla: None)
    assert not any(v.tipo=='mes' and v.indice==1 for v in calls)
    assert result['isabela']['2022']['movil12']['3']['error'] is None
    assert result['isabela']['2022']['movil12']['3']['anios_tocados']==[2021,2022]

def test_veredicto_g1_sin_dato_umbral_y_conteos():
    cfg={'g1':{'fraccion_minima':.5,'meses_minimos_entrenamiento':4,'trimestres_minimos_entrenamiento':2,'meses_minimos_islas_2024':6},'anios_piloto':{'entrenamiento':[2018]}}
    months={str(i):{'error':None,'frac_ge1':.6 if i<=4 else .1} for i in range(1,13)}
    months['1']={'error':'cuota','frac_ge1':None}
    rows=veredicto_g1({'san_cristobal':{'2018':{'mes':months,'trimestre':{}}}},cfg)
    assert rows[0]['ventanas_sin_dato']==1
    assert rows[0]['ventanas_que_cumplen']==3 and not rows[0]['cumple']
    assert any(r['configuracion']=='trimestral' for r in rows)

def test_umbral_exactamente_mitad_cumple():
    cfg={'g1':{'fraccion_minima':.5,'meses_minimos_entrenamiento':4,'trimestres_minimos_entrenamiento':2,'meses_minimos_islas_2024':6},'anios_piloto':{'entrenamiento':[2018]}}
    data={'san_cristobal':{'2018':{'mes':{str(i):{'error':None,'frac_ge1':.5 if i<=4 else 0} for i in range(1,13)}}}}
    assert veredicto_g1(data,cfg)[0]['cumple']

def test_veredicto_isla_destino_2024():
    cfg={'g1':{'fraccion_minima':.5,'meses_minimos_entrenamiento':4,'trimestres_minimos_entrenamiento':2,'meses_minimos_islas_2024':6},'anios_piloto':{'entrenamiento':[]}}
    data={'isabela':{'2024':{'mes':{str(i):{'error':None,'frac_ge1':.5 if i<=6 else .1} for i in range(1,13)}}}}
    assert veredicto_g1(data,cfg)[0]['cumple']

def test_figuras_humo():
    from matplotlib.figure import Figure
    from galapagos_fewshot.resolucion_figuras import figura_cobertura_mensual, figura_meses_por_umbral, figura_trimestral_y_movil
    rec={'error':None,'frac_ge1':.7,'frac_ge3':.4,'escenas':2,'obs_media':2.,'anios_tocados':[2024]}
    data={'isabela':{'2024':{'mes':{str(i):rec for i in range(1,13)},'trimestre':{str(i):rec for i in range(1,5)},'movil12':{str(i):rec for i in range(1,13)}}}}
    for fn in (figura_cobertura_mensual, figura_meses_por_umbral, figura_trimestral_y_movil):
        fig=fn(data)
        assert isinstance(fig, Figure) and fig.axes

def test_construye_aoi_si_no_se_inyecta(tmp_path):
    cfg={'salida':str(tmp_path),'anios':{'isabela':[2024]},'hilos':1,'reintentos':1}
    seen=[]
    def build(isla): seen.append(('build',isla)); return 'geom'
    def query(aoi,*args): seen.append(('query',aoi)); return {'escenas':0,'frac_ge1':0.,'frac_ge3':0.,'obs_media':0.}
    diagnosticar_isla('isabela',query,aoi=None,cfg=cfg,construir_aoi=build)
    assert seen[0]==('build','isabela') and ('query','geom') in seen

def test_cargar_resultados_y_veredicto_multi_isla(tmp_path, monkeypatch):
    import csv
    from galapagos_fewshot.resolucion_disponibilidad import main
    cfg={'salida':str(tmp_path),'anios':{'isabela':[],'fernandina':[]},'g1':{'fraccion_minima':.5,'meses_minimos_entrenamiento':4,'trimestres_minimos_entrenamiento':2,'meses_minimos_islas_2024':6},'anios_piloto':{'entrenamiento':[]}}
    for isla in ('isabela','fernandina'):
        data={isla:{'2024':{'mes':{str(i):{'error':None,'frac_ge1':.5} for i in range(1,13)}}}}
        (tmp_path/f'disponibilidad_{isla}.json').write_text(json.dumps(data))
    monkeypatch.setattr('galapagos_fewshot.resolucion_disponibilidad.cargar_config',lambda:cfg)
    monkeypatch.setattr('sys.argv',['prog','--veredicto'])
    main()
    with (tmp_path/'veredicto_g1.csv').open() as f: rows=list(csv.DictReader(f))
    assert {r['isla'] for r in rows}=={'isabela','fernandina'}

def test_guarda_progreso_antes_de_interrupcion(tmp_path):
    cfg={'salida':str(tmp_path),'anios':{'isabela':[2024]},'hilos':1,'reintentos':1}
    count=[0]
    def query(*args):
        count[0]+=1
        if count[0]==30: raise KeyboardInterrupt()
        return {'escenas':1,'frac_ge1':.5,'frac_ge3':.2,'obs_media':1.}
    try: diagnosticar_isla('isabela',query,cfg=cfg,construir_aoi=lambda isla: None)
    except KeyboardInterrupt: pass
    data=json.loads((tmp_path/'disponibilidad_isabela.json').read_text())
    assert sum(len(regs) for ts in data['isabela'].values() for regs in ts.values())>=25

def test_cargar_config_no_depende_del_cwd(tmp_path,monkeypatch):
    from galapagos_fewshot.resolucion_disponibilidad import cargar_config
    monkeypatch.chdir(tmp_path)
    assert cargar_config()['escala_m']==120

def test_trimestre_x_usa_cuarto_de_anio():
    from galapagos_fewshot.resolucion_figuras import figura_trimestral_y_movil
    rec={'frac_ge1':.5}
    fig=figura_trimestral_y_movil({'isabela':{'2024':{'trimestre':{'4':rec}}}})
    assert fig.axes[0].lines[0].get_xdata()[0]==2024.75
