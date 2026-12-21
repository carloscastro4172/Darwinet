import numpy as np
import torch

from galapagos_fewshot import resolucion_prithvi as rpr
from galapagos_fewshot import rivales_cnn
from galapagos_fewshot import rivales_prithvi as rp_anual
from galapagos_fewshot.rivales_clasicos import configuracion
from galapagos_fewshot.rivales_cnn import LADO, few_shot_cnn


class RedFalsa:
    """Registra la entrada y devuelve 24 estados con 1024 canales por cuadro, como el encoder real."""

    def __call__(self, x):
        self.entrada = x
        return [x] * 24

    def prepare_features_for_image_model(self, ocultos):
        return [torch.zeros(len(self.entrada), 1024 * self.entrada.shape[2], 4, 4)] * 24


def codificador_falso(cuadros):
    c = rpr.Codificador.__new__(rpr.Codificador)
    c.red, c.capas, c.dispositivo, c.cuadros, c.canales, c.ultima = RedFalsa(), [5, 11, 17, 23], 'cpu', cuadros, 4 * 1024 * cuadros, (None, None)
    return c


def test_el_encoder_recibe_las_bandas_de_cada_cuadro_en_su_sitio():
    c, X = codificador_falso(2), np.random.default_rng(0).normal(size=(3, 14, LADO, LADO)).astype('float32')
    rasgos = c(X)
    entrada = c.red.entrada.numpy()
    assert rasgos.shape == (3, 8192, 4, 4) and rasgos.dtype == np.float16 and entrada.shape == (3, 6, 2, LADO, LADO)
    assert all(np.array_equal(entrada[:, b, t], X[:, 6 * t + b]) for b in range(6) for t in range(2))  # cuadro 0 = cálida, 1 = garúa
    c1 = codificador_falso(1)
    c1(X)
    assert c1.red.entrada.shape == (3, 6, 1, LADO, LADO) and np.array_equal(c1.red.entrada.numpy()[:, :, 0], X[:, :6])


def test_la_familia_anual_normaliza_ambas_estaciones_con_las_estadisticas_oficiales():
    cfg = configuracion()[0]
    c = codificador_falso(2)
    media, desviacion = np.array(cfg['prithvi']['media']), np.array(cfg['prithvi']['desviacion'])
    fila = np.concatenate([(media + desviacion) / 10000, media / 10000, [500.0, 15.0]]).astype('float32')
    d = {'x': np.tile(fila, (2, 1)), 'bloque': np.zeros(2, dtype=np.int64), 'anio': np.zeros(2, dtype=np.int64), 'fila': np.array([0, 1]), 'columna': np.array([0, 0])}
    parches = rp_anual.familia_prithvi(c, cfg).armar(d)
    entrada = c.red.entrada.numpy()  # (parches, bandas, cuadros, alto, ancho)
    assert np.allclose(entrada[0, :, 0, 0, 0], 1.0, atol=1e-5) and np.allclose(entrada[0, :, 1, 0, 0], 0.0, atol=1e-5)  # cálida: +1σ; garúa: la media
    assert entrada[0, 0, 0, 5, 5] == 0 and parches['X'].shape == (1, 8192, 4, 4)  # donde no hay píxel válido, 0 (la media tras normalizar)


def test_el_few_shot_de_la_cabeza_solo_afina_la_clasificacion_y_las_normalizaciones():
    torch.manual_seed(0)
    cabeza = rpr.CabezaPrithvi(6, 16)
    elegidos = rp_anual.ajustables_cabeza(cabeza)
    assert any(p is cabeza.red[-1].weight for p in elegidos) and not any(p is cabeza.red[0].weight for p in elegidos)
    rng = np.random.default_rng(0)
    parches = {'X': rng.normal(size=(2, 6, 4, 4)).astype(np.float16), 'Y': np.full((2, LADO, LADO), -1), 'parche': np.array([0, 1]), 'r': np.array([3, 5]), 'c': np.array([4, 6])}
    antes = {n: p.detach().clone() for n, p in cabeza.named_parameters()}
    ajustado = few_shot_cnn(cabeza, parches, np.array([1, 2]), np.array([0, 1]), {'lr': 0.1, 'epocas': 3, 'lote': 2}, 0, 'cpu', ajustables_de=rp_anual.ajustables_cabeza)
    cambiados = {n for n, p in ajustado.named_parameters() if not torch.equal(p, antes[n])}
    assert 'red.7.weight' in cambiados  # clasificación
    assert {'red.0.weight', 'red.4.0.weight', 'red.6.0.weight'}.isdisjoint(cambiados)  # convoluciones de la cabeza: congeladas


def test_las_unet_siguen_usando_su_familia_por_omision():
    assert rivales_cnn.FAMILIA_UNET.armar is rivales_cnn.armar and rivales_cnn.FAMILIA_UNET.few_shot is rivales_cnn.few_shot_cnn
