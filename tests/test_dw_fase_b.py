import pytest
import numpy as np
import torch
from shapely.geometry import box

from galapagos_fewshot.dw_estudiante import sce, ce_ponderada
from galapagos_fewshot.dw_transferencia import tta, seleccionar_few_shot, particion_fernandina
from galapagos_fewshot.mlp import CompactMLP


def test_sce_finita_y_pesos():
    logits = torch.tensor([[1000., -1000., -1000.], [-1000., 1000., -1000.]])
    y = torch.tensor([0, 0])
    assert torch.isfinite(sce(logits, y, .1, 1., torch.ones(2)))
    assert sce(logits, y, .1, 1., torch.tensor([1., .01])) < sce(logits, y, .1, 1., torch.ones(2))
    assert torch.isfinite(ce_ponderada(logits, y, torch.ones(2)))


def test_tent_solo_layernorm():
    torch.manual_seed(0)
    modelo = CompactMLP(in_dim=14, dropout=0)
    antes = {k: v.clone() for k, v in modelo.state_dict().items()}
    adaptado = tta(modelo, np.random.default_rng(0).normal(size=(32, 14)).astype('float32'), lr=.01, epocas=1, lote=16)
    despues = adaptado.state_dict()
    assert any(not torch.equal(antes[k], despues[k]) for k in antes if k.startswith('norm.'))
    assert all(torch.equal(antes[k], despues[k]) for k in antes if not k.startswith('norm.'))


def test_muestreo_sin_fuga():
    etiquetas = np.array([1, 1, 2, 2, 3, 3, 0])
    adaptacion = np.array([1, 0, 1, 0, 1, 0, 1], dtype=bool)
    indices, cantidades = seleccionar_few_shot(etiquetas, adaptacion, 10, 0)
    assert set(indices) == {0, 2, 4}
    assert cantidades == {1: 1, 2: 1, 3: 1}
    assert len(seleccionar_few_shot(etiquetas, adaptacion, 0, 0)[0]) == 0


def test_particion_determinista():
    a = particion_fernandina(box(0, 0, 7680, 7680), 1920, 0, [0.6, 0.4], ['adaptacion', 'evaluacion'], .5)
    assert a == particion_fernandina(box(0, 0, 7680, 7680), 1920, 0, [0.6, 0.4], ['adaptacion', 'evaluacion'], .5)
    assert len({(r['bloque_x'], r['bloque_y']) for r in a}) == len(a)
    assert {r['grupo'] for r in a} == {'adaptacion', 'evaluacion'}


def test_few_shot_cero_preserva_predicciones():
    from galapagos_fewshot.dw_transferencia import few_shot
    modelo = CompactMLP(in_dim=14, dropout=0).eval()
    x = np.random.default_rng(4).normal(size=(5, 14)).astype('float32')
    adaptado, _ = few_shot(modelo, x, np.ones(5), np.ones(5, dtype=bool), 0, 0, .001, 2, 4)
    with torch.no_grad():
        assert torch.equal(modelo(torch.from_numpy(x)), adaptado(torch.from_numpy(x)))


def test_normalizador_no_se_reajusta_al_transferir(tmp_path):
    from galapagos_fewshot.dw_datos import ajustar_normalizador
    from galapagos_fewshot.mlp import Standardizer
    origen = np.vstack([np.zeros(14), np.full(14, 2.)]).astype('float32')
    ruta = tmp_path / 'normalizador.json'
    ajustar_normalizador({'x': origen}, ruta)
    escala = Standardizer.from_json(ruta)
    destino = np.full((3, 12), 5., dtype='float32')
    assert np.allclose(escala(destino), 4.)
    assert np.allclose(escala.mean, 1.)


def test_bootstrap_matrices_equivale_a_funcion_existente():
    from galapagos_fewshot.dw_evaluacion import metricas_bloques
    from galapagos_fewshot.evaluar_dw import bootstrap_por_bloques
    y = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3])
    pred = np.array([1, 2, 1, 1, 3, 3, 2, 2, 3])
    bloques = np.repeat([0, 1, 2], 3)
    actual = metricas_bloques(y, pred, bloques, 500, 0)['intervalos_95']
    esperado = bootstrap_por_bloques([(y[bloques == i], pred[bloques == i]) for i in range(3)], 500, 0)
    assert np.allclose(actual['f1_macro'], esperado['f1_macro'])
    assert np.allclose(actual['kappa'], esperado['kappa'])
    assert np.allclose(np.array(actual['recall_por_clase']).T, esperado['recall_por_clase'])


def test_falta_anio_protocolo_falla_con_mensaje(tmp_path, monkeypatch):
    import pytest
    from galapagos_fewshot import dw_datos
    configs = tmp_path / 'configs'
    configs.mkdir()
    (configs / 'stage1b.yaml').write_text('{}')
    (configs / 'dw_destilacion.yaml').write_text('anios_protocolo:\n  san_cristobal: [2016, 2017]\n')
    monkeypatch.setattr(dw_datos, 'RAIZ', tmp_path)
    with pytest.raises(FileNotFoundError, match='Falta año del protocolo san_cristobal 2016'):
        dw_datos.cargar_isla('san_cristobal', [2017], 'entrenamiento')


def test_reanudacion_exige_hash_y_modelos(tmp_path):
    import json
    from galapagos_fewshot.dw_estudiante import resultados_completos
    for variante in ('crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost'):
        nombre = f'dw_student_{variante}_0'
        (tmp_path / f'{nombre}.json').write_text(json.dumps({'hash': 'abc'}))
        (tmp_path / f'{nombre}.pkl').touch()
    assert resultados_completos(tmp_path, tmp_path, [0], 'abc')
    assert not resultados_completos(tmp_path, tmp_path, [0], 'distinta')
    (tmp_path / 'dw_student_xgboost_0.pkl').unlink()
    assert not resultados_completos(tmp_path, tmp_path, [0], 'abc')


def test_recalibracion_usa_las_14_entradas_y_solo_adaptacion():
    from galapagos_fewshot.dw_transferencia import recalibrar_entrada
    from galapagos_fewshot.mlp import Standardizer
    x = np.vstack([np.zeros(14), np.full(14, 2.)]).astype('float32')
    origen = Standardizer(np.full(14, 10.), np.full(14, 3.))
    adaptado, evaluacion = recalibrar_entrada(x, np.full((1, 14), 3., dtype='float32'), origen)
    assert np.allclose(adaptado.mean(axis=0), 10.)
    assert np.allclose(adaptado.std(axis=0), 3.)
    assert np.allclose(evaluacion, 16.)


def test_huella_tta_cambia_con_el_entrenamiento(tmp_path, monkeypatch):
    import json
    from galapagos_fewshot import dw_tta_estadisticas as modulo
    (tmp_path / 'results/models').mkdir(parents=True)
    (tmp_path / 'results/metrics').mkdir(parents=True)
    (tmp_path / 'results/models/dw_standardizer.json').write_text('{}')
    met = tmp_path / 'results/metrics/dw_student_limpio_sce_0.json'
    met.write_text(json.dumps({'hash': 'a'}))
    monkeypatch.setattr(modulo, 'RAIZ', tmp_path)
    anterior = modulo.huella_origen()
    met.write_text(json.dumps({'hash': 'b'}))
    assert modulo.huella_origen() != anterior


def test_muestreo_few_shot_anidado_por_semilla():
    referencia = np.repeat(np.arange(1, 4), 120)
    adaptacion = np.ones(len(referencia), dtype=bool)
    anterior = set()
    for k in (10, 20, 50, 100):
        indices, cantidades = seleccionar_few_shot(referencia, adaptacion, k, 4)
        assert anterior <= set(indices)
        assert all(v == k for v in cantidades.values())
        anterior = set(indices)


def test_sce_ejecuta_epocas_minimas_y_registra_f1():
    from galapagos_fewshot.dw_estudiante import entrenar
    rng = np.random.default_rng(12)
    x = rng.normal(size=(60, 14)).astype('float32')
    y = np.tile([1, 2, 3], 20)
    cfg = dict(dropout=0., lr=.001, decaimiento=0., lote=30, alpha=.1, beta=1.,
               epocas_max=8, epocas_min=5, paciencia=1, peso_clase_max=10.)
    _, informe = entrenar(x, y, np.ones(len(y)), x, y, cfg, 0, 'sce')
    assert len(informe['validacion']) >= 5
    assert len(informe['f1_validacion']) == len(informe['validacion'])
    assert 1 <= informe['mejor_epoca'] <= len(informe['validacion'])


def test_few_shot_modifica_solo_cabeza_y_layernorm():
    from galapagos_fewshot.dw_transferencia import few_shot
    torch.manual_seed(4)
    modelo = CompactMLP(in_dim=14, dropout=0).eval()
    x = np.random.default_rng(0).normal(size=(30, 14)).astype('float32')
    y = np.tile([1, 2, 3], 10)
    antes = {k: v.clone() for k, v in modelo.state_dict().items()}
    adaptado, cantidades = few_shot(modelo, x, y, np.ones(30, dtype=bool), 10, 0, .01, 5, 30)
    assert cantidades == {1: 10, 2: 10, 3: 10}
    assert any(not torch.equal(antes[k], v) for k, v in adaptado.state_dict().items() if k.startswith(('norm.', 'head.')))
    assert all(torch.equal(antes[k], v) for k, v in adaptado.state_dict().items() if not k.startswith(('norm.', 'head.')))


def test_agregacion_probabilidades_y_nll_macro():
    from galapagos_fewshot.dw_transferencia import probabilidades_macro, nll_macro
    from galapagos_fewshot.dw_cubo import a_tres_clases
    logits = torch.tensor([[0.2, -0.1, 0.4, 0.1, -0.3, 0.5, 0.2, -0.2, 0.3]], requires_grad=True)
    probabilidades = logits.softmax(dim=1)
    agregadas = probabilidades_macro(probabilidades)
    assert torch.allclose(agregadas.sum(dim=1), torch.ones(1))
    mascara = torch.tensor(a_tres_clases(np.arange(9)) == 2)
    esperado = -torch.log(probabilidades[0, mascara].sum())
    perdida = nll_macro(logits, torch.tensor([2]))
    assert torch.allclose(perdida, esperado)
    perdida.backward()
    assert torch.isfinite(logits.grad).all()


def test_metricas_nueve_clases_soporte_y_promedio():
    from galapagos_fewshot.dw_evaluacion import metricas_nueve_clases
    met = metricas_nueve_clases(np.array([0, 0, 1]), np.array([0, 2, 1]), np.array([1, 1, 2]), 20, 42)
    assert met['soporte'] == [2, 1, 0, 0, 0, 0, 0, 0, 0]
    assert met['n_clases_promediadas'] == 2
    assert met['f1_macro'] == pytest.approx((2 / 3 + 1) / 2)
    assert len(met['confusion']) == 9


def test_entrenar_nueve_clases_y_soporte_ausente():
    from galapagos_fewshot.dw_estudiante import entrenar
    from galapagos_fewshot.dw_mensual import _clases
    x = np.random.default_rng(1).normal(size=(12, 4)).astype('float32')
    y = np.tile([0, 2, 8], 4)
    cfg = dict(dropout=0., lr=.001, decaimiento=0., lote=12, alpha=.1, beta=1.,
               epocas_max=2, epocas_min=1, paciencia=1, peso_clase_max=10.)
    modelo, informe = entrenar(x, y, np.ones(len(y)), x, y, cfg, 0, 'sce', clases_dw=True)
    assert modelo.head.out_features == len(_clases())
    assert informe['conteos_clase'] == [4, 0, 4, 0, 0, 0, 0, 0, 4]
    assert np.isfinite(informe['mejor_f1_validacion'])


def test_etiquetas_dw_cargan_nueve_y_macro_con_mismo_mapeo():
    from galapagos_fewshot.dw_datos import etiquetas_dw
    limpio = {'etiquetas9': np.array([0, 1, 6, 255]),
              'etiquetas3': np.array([3, 2, 1, 0])}
    conteos = np.zeros((9, 4), dtype='float32')
    conteos[0, 0], conteos[1, 1], conteos[6, 2] = 1, 1, 1
    valores = etiquetas_dw(limpio, {'conteos': conteos})
    np.testing.assert_array_equal(valores['y9'], limpio['etiquetas9'])
    np.testing.assert_array_equal(valores['y'], limpio['etiquetas3'])
    np.testing.assert_array_equal(valores['cruda9'], [0, 1, 6, 255])
    np.testing.assert_array_equal(valores['cruda'], [3, 2, 1, 0])


def test_zero_shot_nueve_clases_devuelve_codigos_dw():
    from galapagos_fewshot.dw_transferencia import zero_shot
    modelo = CompactMLP(in_dim=2, n_classes=9, dropout=0).eval()
    with torch.no_grad():
        for parametro in modelo.parameters():
            parametro.zero_()
        modelo.head.bias[0] = 5
    assert zero_shot(modelo, np.zeros((2, 2), dtype='float32'), clases_dw=True).tolist() == [0, 0]


def test_entropia_nueve_clases_normalizada():
    from galapagos_fewshot.dw_gradiente import entropia_predictiva
    from galapagos_fewshot.dw_mensual import _clases
    n = len(_clases())
    p = np.vstack([np.eye(n)[0], np.ones(n) / n])
    np.testing.assert_allclose(entropia_predictiva(p), [0., 1.], atol=1e-7)


def test_macro_agregado_solo_clases_con_referencia():
    from galapagos_fewshot.dw_evaluacion import metricas_bloques
    r = metricas_bloques(np.array([1, 1, 2]), np.array([1, 3, 2]), np.array([1, 1, 2]), 20, 1, solo_presentes=True)
    assert r['f1_macro'] == pytest.approx((2/3 + 1)/2)
    assert r['n_clases_promediadas'] == 2
    assert r['soporte'] == [2, 1, 0]
