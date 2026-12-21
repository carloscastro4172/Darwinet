import numpy as np
import pytest
import torch
from rasterio.transform import from_origin
from torch import nn

from galapagos_fewshot import resolucion_cnn as rcnn
from galapagos_fewshot import resolucion_modelos as rm
from galapagos_fewshot import resolucion_piloto as rp
from galapagos_fewshot.mlp import Standardizer
from galapagos_fewshot.resolucion_disponibilidad import ventanas_del_anio
from galapagos_fewshot.rivales_clasicos import configuracion
from galapagos_fewshot.rivales_cnn import ESCALA_DEM, LADO, ajustar_cnn, armar, crear
from galapagos_fewshot.split import block_indices

T30 = from_origin(0, 120, 30, 30)


def identidad():
    return Standardizer(np.zeros(6), np.ones(6))


def test_las_franjas_alineadas_no_parten_ningun_bloque():
    assert rp.limites_de_franjas({'forma': (4, 6), 'transformada': T30, 'bloque_m': 30}, True) == [(0, 2), (2, 4)]  # una fila de bloques por fila de píxeles
    assert rp.limites_de_franjas({'forma': (4, 6), 'transformada': T30, 'bloque_m': 60}, True) == [(0, 4)]  # dos filas de bloques: una franja
    assert rp.limites_de_franjas({'forma': (300, 6), 'transformada': T30, 'bloque_m': 1920}, False) == [(0, 128), (128, 256), (256, 300)]


def test_el_generador_alineado_rinde_bloques_enteros_por_franja(isla_sintetica, monkeypatch):
    ctx = {**rp.contexto_isla('isabela'), 'bloque_m': 30}
    bx, by = block_indices(ctx['forma'], ctx['transformada'], 30)
    monkeypatch.setattr(rp, 'contexto_isla', lambda isla: ctx)
    monkeypatch.setattr(rp, 'claves_de_bloques', lambda isla, grupo: np.unique(bx * 1000003 + by))
    franjas = list(rp.franjas_de_ventanas('isabela', 2024, [isla_sintetica], 'evaluacion', alineadas=True))
    assert [(f['fila0'], f['fila1']) for f in franjas] == [(0, 2), (2, 4)]
    bloques = [set(np.unique(f['bloque'])) for f in franjas]
    assert not bloques[0] & bloques[1]


def test_el_detalle_de_la_muestra_no_cambia_la_muestra(monkeypatch):
    ventanas = [next(v for v in ventanas_del_anio(2019) if v.tipo == 'mes' and v.indice == i) for i in (1, 2, 3)]

    def candidatos(isla, anio, ventana, grupo, tope, rng):
        n = 50
        fila = rng.integers(0, 100, n)
        x = rng.normal(size=(n, 8)).astype('float32')
        x[:, 0] = fila  # permite comprobar que `fila` queda alineada con `x`
        return [{'x': x, 'y': rng.integers(1, 4, n), 'bloque': rng.integers(0, 5, n), 'fila': fila, 'columna': rng.integers(0, 100, n)}], np.array([n])

    monkeypatch.setattr(rp, 'ANIOS_ENTRENAMIENTO', (2019, 2020))
    monkeypatch.setattr(rp, 'ventanas_de_configuracion', lambda nombre, anio: ventanas)
    monkeypatch.setattr(rp, 'candidatos_de_ventana', candidatos)
    x, y, informe = rp.datos_de_entrenamiento('mensual8', 3)
    x2, y2, informe2, detalle = rp.datos_de_entrenamiento('mensual8', 3, detalle=True)
    assert np.array_equal(x, x2) and np.array_equal(y, y2) and informe == informe2
    assert np.array_equal(detalle['fila'], x2[:, 0]) and set(detalle['anio']) == {2019, 2020} and set(detalle['ventana']) == {0, 1, 2}
    assert all(len(v) == len(y) for v in detalle.values())


def test_armar_con_8_canales_escala_elevacion_y_pendiente():
    d = {'x': np.tile(np.array([1, 2, 3, 4, 5, 6, 500, 15], dtype='float32'), (3, 1)), 'bloque': np.zeros(3, dtype=np.int64),
         'anio': np.zeros(3, dtype=np.int64), 'fila': np.array([0, 0, 1]), 'columna': np.array([0, 1, 0])}
    X = armar(d)['X']
    assert X.shape == (1, 8, LADO, LADO)
    assert np.allclose(X[0, 6:, 0, 0], np.array([500, 15]) / ESCALA_DEM) and X[0, 0, 0, 0] == 1 and X[0, 0, 5, 5] == 0


def test_la_perdida_solo_cuenta_en_los_pixeles_de_la_muestra(isla_sintetica):
    con_etiqueta = rcnn.parches_de_ventanas('isabela', 2024, [isla_sintetica], 'evaluacion', identidad())
    assert int((con_etiqueta['X'][:, 0] != 0).sum()) == 22  # sin el mar (0, 0) y sin la observación faltante (1, 1)
    assert int((con_etiqueta['Y'] >= 0).sum()) == 21  # el píxel (2, 2) no tiene votos de DW
    elegido = rcnn.parches_de_ventanas('isabela', 2024, [isla_sintetica], 'evaluacion', identidad(),
                                       lambda indice, fila, columna: (fila == 3) & (columna == 3))
    assert int((elegido['Y'] >= 0).sum()) == 1 and int((elegido['X'][:, 0] != 0).sum()) == 22  # la entrada sigue siendo densa


class CanalesComoLogits(nn.Module):
    def forward(self, x):
        return x[:, :3]


def test_el_predictor_devuelve_cada_fila_en_su_sitio():
    rng = np.random.default_rng(0)
    n = 40
    franja = {'x': rng.normal(size=(n, 8)).astype('float32'), 'bloque': np.repeat([7, 9], n // 2), 'fila': rng.integers(0, 60, n),
              'columna': rng.integers(0, 60, n)}
    franja['fila'][0], franja['columna'][0] = 0, 0
    pares = set(zip(franja['bloque'], franja['fila'], franja['columna']))
    assert len(pares) == n  # sin píxeles repetidos
    p = rcnn.predictor_cnn(CanalesComoLogits(), identidad(), 'cpu')(franja)
    esperado = torch.softmax(torch.as_tensor(franja['x'][:, :3]), 1).numpy()
    assert p.shape == (n, 3) and np.allclose(p, esperado, atol=1e-6)


def test_ajustar_cnn_entrena_y_el_estado_se_carga_con_8_canales():
    cfg = configuracion()[0]
    cfg = {**cfg, 'cnn': {**cfg['cnn'], 'epocas_max': 2, 'epocas_min': 1, 'lote': 2, 'paciencia': 1}}
    rng = np.random.default_rng(0)
    datos = {'X': rng.normal(size=(4, 8, LADO, LADO)).astype('float32'), 'Y': rng.integers(-1, 3, (4, LADO, LADO))}
    estado, info = ajustar_cnn('unet_pequena', 0, datos, datos, cfg, entradas=8)
    assert info['epocas_ejecutadas'] >= 1 and info['parches_entrenamiento'] == 4 and info['pixeles_con_perdida'] == int((datos['Y'] >= 0).sum())
    red = crear('unet_pequena', cfg, 8)
    red.load_state_dict(estado)
    assert red.eval()(torch.zeros(1, 8, LADO, LADO)).shape == (1, 3, LADO, LADO)
    assert crear('unet_r18_aleatoria', cfg, 8).eval()(torch.zeros(1, 8, LADO, LADO)).shape == (1, 3, LADO, LADO)


def test_el_corredor_de_cnn_omite_los_resultados_existentes(tmp_path, monkeypatch):
    monkeypatch.setattr(rm, 'SALIDA', tmp_path / 'salida')
    monkeypatch.setattr(rm, 'CARPETA_MODELOS', tmp_path / 'modelos')
    rm.SALIDA.mkdir()
    (rm.SALIDA / 'unet_pequena_mensual8_s0.json').write_text('{}')
    llamadas = []

    def entrenar_falso(nombre, semilla, modelos):
        llamadas.append((semilla, list(modelos)))
        return {m: ({k: v for k, v in crear(m, configuracion()[0], 8).state_dict().items()}, {'segundos': 0.0}) for m in modelos}, identidad(), {}

    monkeypatch.setattr(rcnn, 'entrenar_cnn', entrenar_falso)
    monkeypatch.setattr(rm, 'evaluar_y_escribir', lambda nombre, predictores, entrenamiento, alineadas=False: llamadas.append((sorted(predictores), alineadas)))
    rcnn.correr('mensual8', [0], ['unet_pequena', 'unet_r18_aleatoria'])
    assert llamadas == [(0, ['unet_r18_aleatoria']), ([('unet_r18_aleatoria', 0)], True)]
