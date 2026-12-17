import numpy as np
import torch

from galapagos_fewshot.rivales_cnn import LADO, UNetPequena, ajustables, armar, crear, predecir
from galapagos_fewshot.rivales_clasicos import configuracion


def _datos(n=300, seed=0):
    rng = np.random.default_rng(seed)
    bloque = rng.integers(0, 3, n) * 1000003 + 7
    fila = 500 + rng.integers(0, LADO, n) + (bloque // 1000003) * 100
    columna = 900 + rng.integers(0, LADO, n)
    df = np.unique(np.stack([bloque, fila, columna], 1), axis=0)
    x = rng.normal(size=(len(df), 14)).astype('float32')
    return dict(x=x, bloque=df[:, 0], fila=df[:, 1], columna=df[:, 2], anio=np.full(len(df), 2024))


def test_armar_ida_y_vuelta_y_sin_contexto_entre_bloques():
    d = _datos()
    etiqueta = np.random.default_rng(1).integers(1, 4, len(d['x']))
    p = armar(d, etiqueta)
    assert p['X'].shape[0] == len(np.unique(d['bloque']))
    recuperado = p['X'][p['parche'], :12, p['r'], p['c']]
    assert np.allclose(recuperado, d['x'][:, :12])
    assert np.array_equal(p['Y'][p['parche'], p['r'], p['c']], etiqueta - 1)
    assert (p['Y'] >= 0).sum() == len(etiqueta)


def test_armar_enmascara_la_perdida_fuera_de_la_seleccion():
    d = _datos()
    etiqueta = np.ones(len(d['x']), dtype=int)
    seleccion = np.zeros(len(d['x']), dtype=bool); seleccion[:10] = True
    assert (armar(d, etiqueta, seleccion)['Y'] >= 0).sum() == 10


def test_modelos_14_canales_y_preentrenamiento_cargado():
    cfg, _, _ = configuracion()
    x = torch.zeros(2, 14, LADO, LADO)
    for nombre in ('unet_pequena', 'unet_r18_aleatoria', 'unet_r18_imagenet'):
        assert crear(nombre, cfg).eval()(x).shape == (2, 3, LADO, LADO)
    pesos = torch.load(cfg['cnn']['pesos_resnet18'].replace('results', '/home/carlos/Documents/INVESTIGACION_VISION_QUEST/Galapagos/results'), map_location='cpu')
    capa = crear('unet_r18_imagenet', cfg).encoder.layer1[0].conv1.weight
    assert torch.allclose(capa, pesos['layer1.0.conv1.weight'])
    assert not torch.allclose(crear('unet_r18_aleatoria', cfg).encoder.layer1[0].conv1.weight, pesos['layer1.0.conv1.weight'])


def test_few_shot_solo_ajusta_cabeza_y_normalizaciones_del_decoder():
    cfg, _, _ = configuracion()
    for nombre in ('unet_pequena', 'unet_r18_imagenet'):
        modelo = crear(nombre, cfg)
        elegidos = {id(p) for p in ajustables(modelo)}
        encoder = {id(p) for n, p in modelo.named_parameters() if n.startswith(('encoder', 'enc.'))}
        assert elegidos and not (elegidos & encoder)
        assert len(elegidos) < sum(1 for _ in modelo.parameters())


def test_predecir_devuelve_clases_1_a_3():
    P = predecir(UNetPequena(), np.zeros((3, 14, LADO, LADO), dtype='float32'), 'cpu')
    assert P.shape == (3, LADO, LADO) and set(np.unique(P)) <= {1, 2, 3}
