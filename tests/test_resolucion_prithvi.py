import numpy as np
import torch

from galapagos_fewshot import resolucion_modelos as rm
from galapagos_fewshot import resolucion_prithvi as rpr
from galapagos_fewshot.rivales_clasicos import configuracion
from galapagos_fewshot.rivales_cnn import LADO, ajustar_cnn


class CodificadorFalso(rpr.Codificador):
    """Misma interfaz que el encoder real, sin pesos: promedia cada parche en una malla de 4×4 con las 6 bandas como rasgos."""

    def __init__(self):
        self.llamadas, self.ultima = 0, (None, None)

    def __call__(self, X):
        self.llamadas += 1
        return torch.nn.functional.avg_pool2d(torch.as_tensor(X[:, :6]), 16).numpy().astype(np.float16)


def franja_aleatoria(semilla, n=60):
    rng = np.random.default_rng(semilla)
    pares = rng.choice(60 * 60, n, replace=False)
    return {'x': rng.normal(0.1, 0.02, (n, 8)).astype('float32'), 'bloque': np.repeat([7, 9], n // 2),
            'fila': pares // 60, 'columna': pares % 60}


def identidad():
    return rpr.NormalizadorPrithvi(np.zeros(6), np.ones(6) * 10000)


def test_el_normalizador_aplica_media_y_desviacion_oficiales_sobre_reflectancia_por_10000():
    media, desviacion = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0]), np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0])
    normalizador = rpr.NormalizadorPrithvi(media, desviacion)
    assert np.allclose(normalizador(((media + desviacion) / 10000)[None]), 1.0, atol=1e-5)
    assert np.allclose(normalizador(media[None] / 10000), 0.0, atol=1e-5)


def test_la_cabeza_devuelve_logits_de_3_clases_en_64x64():
    assert rpr.CabezaPrithvi(4096)(torch.zeros(2, 4096, 4, 4)).shape == (2, 3, LADO, LADO)


def test_los_predictores_comparten_el_encoder_y_cada_fila_va_en_su_sitio():
    codificador, franja = CodificadorFalso(), franja_aleatoria(0)
    torch.manual_seed(0)
    predecir = rpr.predictor_prithvi(codificador, rpr.CabezaPrithvi(6, 16), identidad(), 'cpu')
    otra_semilla = rpr.predictor_prithvi(codificador, rpr.CabezaPrithvi(6, 16), identidad(), 'cpu')
    p = predecir(franja)
    otra_semilla(franja)
    assert codificador.llamadas == 1 and p.shape == (60, 3) and np.allclose(p.sum(axis=1), 1, atol=1e-5)
    orden = np.random.default_rng(1).permutation(60)
    permutada = {clave: valor[orden] for clave, valor in franja.items()}
    assert np.allclose(predecir(permutada)[np.argsort(orden)], p, atol=1e-5) and codificador.llamadas == 2  # otra franja: se vuelve a codificar


def test_la_cabeza_se_entrena_sobre_rasgos_sin_aumento_de_datos():
    cfg = configuracion()[0]
    cfg = {**cfg, 'cnn': {**cfg['cnn'], 'epocas_max': 2, 'epocas_min': 1, 'lote': 2, 'paciencia': 1}}
    rng = np.random.default_rng(0)
    datos = {'X': rng.normal(size=(4, 6, 4, 4)).astype(np.float16), 'Y': rng.integers(-1, 3, (4, LADO, LADO))}
    estado, info = ajustar_cnn('prithvi', 0, datos, datos, cfg, modelo=rpr.CabezaPrithvi(6, 16), aumentando=False)
    assert info['parches_entrenamiento'] == 4 and info['pixeles_con_perdida'] == int((datos['Y'] >= 0).sum())
    rpr.CabezaPrithvi(6, 16).load_state_dict(estado)


def test_el_corredor_de_prithvi_omite_las_semillas_con_resultado(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, 'SALIDA', tmp_path / 'salida')
    monkeypatch.setattr(rm, 'CARPETA_MODELOS', tmp_path / 'modelos')
    rm.SALIDA.mkdir()
    (rm.SALIDA / 'prithvi_mensual8_s0.json').write_text('{}')
    llamadas = []
    monkeypatch.setattr(rpr, 'Codificador', lambda cfg, dispositivo: CodificadorFalso())
    monkeypatch.setattr(rpr, 'entrenar_cabeza', lambda nombre, semilla, codificador, cfg: (llamadas.append(semilla), (rpr.CabezaPrithvi(4096, 256).state_dict(), {}))[1])
    monkeypatch.setattr(rm, 'evaluar_y_escribir', lambda nombre, predictores, entrenamiento, alineadas=False: llamadas.append((sorted(predictores), alineadas)))
    rpr.correr('mensual8', [0, 1])
    assert llamadas == [1, ([('prithvi', 1)], True)]
