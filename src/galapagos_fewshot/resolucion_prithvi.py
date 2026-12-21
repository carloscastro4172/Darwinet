"""Prithvi-EO-2.0-300M-TL con el encoder congelado y una cabeza entrenable sobre parches de ventanas temporales (plan 92c)."""
import argparse

import numpy as np
import torch
from torch import nn

from . import resolucion_cnn as rcnn
from . import resolucion_modelos as rm
from . import resolucion_piloto as rp
from .rivales_clasicos import configuracion
from .rivales_cnn import LADO, ajustar_cnn, armar

BANDAS = ('BLUE', 'GREEN', 'RED', 'NIR_NARROW', 'SWIR_1', 'SWIR_2')
LOTE_CODIFICACION = 32
LOTE_PREDICCION = 64


class NormalizadorPrithvi:
    """Media y desviación oficiales del preentrenamiento, en reflectancia ×10000; las columnas de entrada están en reflectancia."""

    def __init__(self, media, desviacion):
        self.media, self.desviacion = np.asarray(media, dtype=np.float32), np.asarray(desviacion, dtype=np.float32)

    def __call__(self, x):
        return ((x * 10000 - self.media) / self.desviacion).astype(np.float32)


class Codificador:
    """Encoder de Prithvi congelado: parches normalizados (n, ≥6·cuadros, 64, 64), con las 6 bandas de cada cuadro seguidas, → rasgos float16
    (n, capas·1024·cuadros, 4, 4). Los cuadros son fechas distintas (en el anual, cálida y garúa)."""

    def __init__(self, cfg, dispositivo, cuadros=1):
        from terratorch.registry import BACKBONE_REGISTRY
        c = cfg['prithvi']
        self.red = BACKBONE_REGISTRY.build(c['modelo'], pretrained=True, num_frames=cuadros, img_size=LADO, bands=list(BANDAS)).to(dispositivo).eval()
        self.red.requires_grad_(False)
        self.capas, self.dispositivo, self.cuadros = c['capas'], dispositivo, cuadros
        self.canales = len(self.capas) * 1024 * cuadros
        self.ultima = (None, None)  # (franja, rasgos): todos los predictores comparten el encoder, que se evalúa una vez por franja

    def __call__(self, X):
        rasgos = np.empty((len(X), self.canales, 4, 4), dtype=np.float16)
        with torch.no_grad(), torch.autocast(self.dispositivo.split(':')[0], dtype=torch.bfloat16):
            for i in range(0, len(X), LOTE_CODIFICACION):
                x = torch.as_tensor(X[i:i + LOTE_CODIFICACION, :6 * self.cuadros]).to(self.dispositivo)
                x = x.reshape(len(x), self.cuadros, 6, LADO, LADO).transpose(1, 2).contiguous()  # (n, bandas, cuadros, alto, ancho)
                ocultos = self.red.prepare_features_for_image_model(self.red(x))
                rasgos[i:i + LOTE_CODIFICACION] = torch.cat([ocultos[c] for c in self.capas], 1).float().cpu().numpy()
        if not np.isfinite(rasgos).all():
            raise ValueError('Rasgos no finitos: desbordamiento al pasar a float16')
        return rasgos

    def rasgos_de(self, franja, normalizador):
        """Parches de la franja y sus rasgos, con los índices para devolver cada píxel; se reutilizan entre predictores."""
        if self.ultima[0] is not franja:
            d = {'x': rp.estandarizar(normalizador, franja['x'], 6), 'bloque': franja['bloque'], 'fila': franja['fila'], 'columna': franja['columna'],
                 'anio': np.zeros(len(franja['bloque']), dtype=np.int64)}
            parches = armar(d)
            self.ultima = (franja, (self(parches['X']), parches['parche'], parches['r'], parches['c']))
        return self.ultima[1]


class CabezaPrithvi(nn.Module):
    """Rasgos (n, entradas, 4, 4) → logits (n, 3, 64, 64): 1×1 y dos subidas ×4 con convoluciones 3×3."""

    def __init__(self, entradas, ancho=256, clases=3):
        super().__init__()

        def bloque(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        subir = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        self.red = nn.Sequential(nn.Conv2d(entradas, ancho, 1, bias=False), nn.BatchNorm2d(ancho), nn.ReLU(inplace=True),
                                 subir, bloque(ancho, ancho // 2), subir, bloque(ancho // 2, ancho // 4), nn.Conv2d(ancho // 4, clases, 1))

    def forward(self, rasgos):
        return self.red(rasgos)


def normalizador_de(cfg):
    return NormalizadorPrithvi(cfg['prithvi']['media'], cfg['prithvi']['desviacion'])


def rasgos_de_parches(codificador, parches):
    return {'X': codificador(parches['X']), 'Y': parches['Y']}


def entrenar_cabeza(nombre, semilla, codificador, cfg):
    """Entrena la cabeza con los mismos píxeles de pérdida que los modelos de píxel; devuelve (estado de la cabeza, información)."""
    normalizador = normalizador_de(cfg)
    _, _, muestreo, detalle = rp.datos_de_entrenamiento(nombre, semilla, detalle=True)
    tr = rasgos_de_parches(codificador, rcnn.parches_de_entrenamiento(nombre, normalizador, detalle))
    va = rasgos_de_parches(codificador, rcnn.parches_de_ventanas('san_cristobal', rp.ANIO_VALIDACION, rp.ventanas_de_configuracion(nombre, rp.ANIO_VALIDACION),
                                                                'validacion', normalizador))
    cabeza = CabezaPrithvi(tr['X'].shape[1], cfg['prithvi']['ancho_cabeza'])
    estado, info = ajustar_cnn('prithvi', semilla, tr, va, cfg, modelo=cabeza, aumentando=False)
    return estado, {'muestreo': muestreo, **info}


def predictor_prithvi(codificador, cabeza, normalizador, dispositivo):
    """`f(franja) -> (n, 3)`: probabilidades de la cabeza sobre los rasgos de los parches armados con los píxeles de la franja."""
    cabeza = cabeza.to(dispositivo).eval()

    def predecir(franja):
        rasgos, parche, r, c = codificador.rasgos_de(franja, normalizador)
        probabilidades = np.empty((len(rasgos), 3, LADO, LADO), dtype=np.float32)
        with torch.no_grad():
            for i in range(0, len(rasgos), LOTE_PREDICCION):
                lote = torch.as_tensor(rasgos[i:i + LOTE_PREDICCION]).to(dispositivo).float()
                probabilidades[i:i + LOTE_PREDICCION] = torch.softmax(cabeza(lote), 1).cpu().numpy()
        return probabilidades[parche, :, r, c]
    return predecir


def correr(nombre, semillas=None):
    """Entrena y evalúa Prithvi (encoder congelado) en una configuración temporal, con franjas alineadas a los bloques."""
    cfg = configuracion()[0]
    pendientes = [s for s in (semillas or cfg['cnn']['semillas']) if not rm.ruta_resultado('prithvi', nombre, s).exists()]
    if not pendientes:
        return
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    codificador, normalizador = Codificador(cfg, dispositivo), normalizador_de(cfg)
    rm.CARPETA_MODELOS.mkdir(parents=True, exist_ok=True)
    predictores, entrenamiento = {}, {}
    for semilla in pendientes:
        estado, info = entrenar_cabeza(nombre, semilla, codificador, cfg)
        torch.save(estado, rm.CARPETA_MODELOS / f'prithvi_{nombre}_s{semilla}.pt')
        cabeza = CabezaPrithvi(len(cfg['prithvi']['capas']) * 1024, cfg['prithvi']['ancho_cabeza'])
        cabeza.load_state_dict(estado)
        predictores[('prithvi', semilla)] = predictor_prithvi(codificador, cabeza, normalizador, dispositivo)
        entrenamiento[('prithvi', semilla)] = info
    rm.evaluar_y_escribir(nombre, predictores, entrenamiento, alineadas=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, choices=rm.CONFIGURACIONES_TEMPORALES)
    parser.add_argument('--semillas', type=int, nargs='+')
    args = parser.parse_args()
    correr(args.config, args.semillas)


if __name__ == '__main__':
    main()
