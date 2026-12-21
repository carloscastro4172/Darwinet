"""CNN en 3 clases sobre bloques de 64x64 px (1920 m): U-Net pequeña, U-Net ResNet-18 aleatoria y preentrenada en ImageNet."""
import argparse
import json
import time

import numpy as np
import torch
import yaml
from torch import nn

from .dw_cubo import RAIZ
from .rivales_clasicos import CLASES, COLUMNAS_PUNTOS, configuracion

LADO = 64
ESCALA_DEM = np.array([1000.0, 30.0], dtype='float32')  # elevación (m) y pendiente (°): escala fija, no aprendida
NOMBRES = ('unet_pequena', 'unet_r18_aleatoria', 'unet_r18_imagenet')


def armar(d, etiqueta=None, seleccion=None):
    """Agrupa los píxeles válidos de cargar_isla por (año, bloque) en parches de canales×64×64; fuera de bloque no hay contexto."""
    clave = d['bloque'].astype('int64') * 4096 + (d['anio'].astype('int64') - 2000)
    _, parche = np.unique(clave, return_inverse=True)
    n = int(parche.max()) + 1
    fila_min, col_min = np.full(n, np.iinfo(np.int64).max), np.full(n, np.iinfo(np.int64).max)
    np.minimum.at(fila_min, parche, d['fila']); np.minimum.at(col_min, parche, d['columna'])
    r, c = d['fila'] - fila_min[parche], d['columna'] - col_min[parche]
    if r.max() >= LADO or c.max() >= LADO:
        raise ValueError('Un bloque excede 64x64 píxeles')
    x = d['x'].copy()
    x[:, -2:] /= ESCALA_DEM  # elevación y pendiente son siempre las dos últimas columnas
    X = np.zeros((n, x.shape[1], LADO, LADO), dtype='float32')
    X[parche, :, r, c] = x
    Y = np.full((n, LADO, LADO), -1, dtype='int64')
    if etiqueta is not None:
        valido = np.isin(etiqueta, CLASES) if seleccion is None else np.isin(etiqueta, CLASES) & seleccion
        Y[parche[valido], r[valido], c[valido]] = etiqueta[valido] - 1
    return {'X': X, 'Y': Y, 'parche': parche, 'r': r, 'c': c}


class UNetPequena(nn.Module):
    def __init__(self, entradas=14, base=16, clases=3):
        super().__init__()
        def bloque(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                                 nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        anchos = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([bloque(entradas, anchos[0])] + [bloque(a, b) for a, b in zip(anchos, anchos[1:])])
        self.centro = bloque(anchos[-1], anchos[-1] * 2)
        self.subida = nn.ModuleList([nn.ConvTranspose2d(a * 2, a, 2, stride=2) for a in reversed(anchos)])
        self.decoder = nn.ModuleList([bloque(a * 2, a) for a in reversed(anchos)])
        self.cabeza = nn.Conv2d(anchos[0], clases, 1)

    def forward(self, x):
        saltos = []
        for bloque in self.enc:
            x = bloque(x); saltos.append(x); x = nn.functional.max_pool2d(x, 2)
        x = self.centro(x)
        for subir, bloque, salto in zip(self.subida, self.decoder, reversed(saltos)):
            x = bloque(torch.cat([subir(x), salto], 1))
        return self.cabeza(x)


def crear(nombre, cfg, entradas=14):
    if nombre == 'unet_pequena':
        return UNetPequena(entradas=entradas, base=cfg['cnn']['anchura_base'])
    import segmentation_models_pytorch as smp
    modelo = smp.Unet('resnet18', encoder_weights=None, in_channels=3, classes=3)
    if nombre == 'unet_r18_imagenet':
        modelo.encoder.load_state_dict(torch.load(RAIZ / cfg['cnn']['pesos_resnet18'], map_location='cpu'))
    elif nombre != 'unet_r18_aleatoria':
        raise ValueError(f'Modelo desconocido: {nombre}')
    from segmentation_models_pytorch.encoders._utils import patch_first_conv
    patch_first_conv(modelo.encoder, new_in_channels=entradas, pretrained=(nombre == 'unet_r18_imagenet'))
    return modelo


def ajustables(modelo):
    """Few-shot: solo la cabeza de clasificación y la afinidad de las normalizaciones del decoder."""
    elegidos = []
    for nombre, m in modelo.named_modules():
        if nombre.startswith(('segmentation_head', 'cabeza')) and hasattr(m, 'weight'):
            elegidos += list(m.parameters(recurse=False))
        elif nombre.startswith('decoder') and isinstance(m, nn.BatchNorm2d):
            elegidos += list(m.parameters(recurse=False))
    return elegidos


def predecir(modelo, X, dispositivo, lote=64):
    modelo = modelo.to(dispositivo).eval()
    salida = np.empty((len(X), LADO, LADO), dtype='int64')
    with torch.no_grad():
        for i in range(0, len(X), lote):
            salida[i:i + lote] = modelo(torch.as_tensor(X[i:i + lote]).to(dispositivo).float()).argmax(1).cpu().numpy() + 1
    return salida


def f1_macro(Y, P):
    from sklearn.metrics import f1_score
    m = Y >= 0
    return float(f1_score(Y[m] + 1, P[m], labels=list(CLASES), average='macro', zero_division=0))


def aumentar(x, y, generador):
    k = int(torch.randint(0, 4, (1,), generator=generador))
    if k:
        x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2))
    if int(torch.randint(0, 2, (1,), generator=generador)):
        x, y = x.flip(3), y.flip(2)
    return x, y


def ajustar_cnn(nombre, semilla, tr, va, cfg, entradas=14, modelo=None, aumentando=True):
    """Entrena una U-Net con parches ya armados (pérdida solo donde Y ≥ 0; parada por F1 macro de validación).

    `modelo` sustituye a la U-Net (p. ej. la cabeza de Prithvi sobre rasgos ya calculados) y `aumentando=False` quita los giros, que no
    valen para rasgos. Devuelve el mejor estado de pesos y la información del entrenamiento.
    """
    c = cfg['cnn']
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(semilla); np.random.seed(semilla)
    modelo = (crear(nombre, cfg, entradas) if modelo is None else modelo).to(dispositivo)
    if nombre == 'unet_r18_imagenet':
        grupos = [{'params': modelo.encoder.parameters(), 'lr': c['lr_encoder_preentrenado']},
                  {'params': [p for n, p in modelo.named_parameters() if not n.startswith('encoder')], 'lr': c['lr']}]
    else:
        grupos = [{'params': modelo.parameters(), 'lr': c['lr']}]
    optimizador = torch.optim.AdamW(grupos)
    generador = torch.Generator().manual_seed(semilla)
    mejor, mejor_epoca, estado, sin_mejora = -1.0, 0, None, 0
    inicio = time.perf_counter()
    for epoca in range(c['epocas_max']):
        modelo.train()
        for lote in torch.randperm(len(tr['X']), generator=generador).split(c['lote']):
            x, y = torch.as_tensor(tr['X'][lote.numpy()]), torch.as_tensor(tr['Y'][lote.numpy()])
            if aumentando:
                x, y = aumentar(x, y, generador)
            perdida = nn.functional.cross_entropy(modelo(x.to(dispositivo).float()), y.to(dispositivo), ignore_index=-1)
            optimizador.zero_grad(); perdida.backward(); optimizador.step()
        f1 = f1_macro(va['Y'], predecir(modelo, va['X'], dispositivo))
        if f1 > mejor:
            mejor, mejor_epoca, sin_mejora = f1, epoca, 0
            estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            sin_mejora += 1
            if sin_mejora >= c['paciencia'] and epoca + 1 >= c['epocas_min']:
                break
    segundos = time.perf_counter() - inicio
    return estado, {'segundos': segundos, 'dispositivo': dispositivo, 'mejor_f1_validacion': mejor, 'mejor_epoca': mejor_epoca,
                    'epocas_ejecutadas': epoca + 1, 'parametros': int(sum(p.numel() for p in modelo.parameters())),
                    'parches_entrenamiento': int(len(tr['X'])), 'pixeles_con_perdida': int((tr['Y'] >= 0).sum())}


def entrenar(nombre, semilla):
    from .rivales_clasicos import datos_san_cristobal
    from .dw_datos import cargar_isla
    cfg, base, etapa = configuracion()
    salida_m, salida_r = RAIZ / cfg['salidas']['modelos'], RAIZ / cfg['salidas']['metricas']
    salida_m.mkdir(parents=True, exist_ok=True); salida_r.mkdir(parents=True, exist_ok=True)
    ruta_json = salida_r / f'entrenamiento_{nombre}_{semilla}.json'
    if ruta_json.exists():
        print(nombre, semilla, 'reanudado', flush=True)
        return
    seleccionado, validacion, normalizador = datos_san_cristobal(etapa)  # mismos píxeles de pérdida que los modelos de píxel
    completo = cargar_isla('san_cristobal', etapa['anios']['entrenamiento'], 'entrenamiento', normalizador)
    clave = lambda d: (d['anio'].astype('int64') * 100000 + d['fila']) * 100000 + d['columna']
    marca = np.isin(clave(completo), clave(seleccionado))
    tr = armar(completo, completo['cruda'], marca)
    va = armar(validacion, validacion['cruda'])
    estado, info = ajustar_cnn(nombre, semilla, tr, va, cfg)
    torch.save(estado, salida_m / f'{nombre}_{semilla}.pt')
    ruta_json.write_text(json.dumps({'modelo': nombre, 'semilla': semilla, **info}, indent=2) + '\n')
    print(nombre, semilla, f"{info['segundos']:.0f} s, F1 val {info['mejor_f1_validacion']:.3f}, época {info['mejor_epoca']}", flush=True)


def cargar(nombre, semilla):
    cfg = yaml.safe_load((RAIZ / 'configs/rivales_3c.yaml').read_text())
    modelo = crear(nombre, cfg)
    modelo.load_state_dict(torch.load(RAIZ / cfg['salidas']['modelos'] / f'{nombre}_{semilla}.pt', map_location='cpu'))
    return modelo.eval()


def few_shot_cnn(modelo, adapt_parches, referencia, indices, c, semilla, dispositivo, ajustables_de=None):
    import copy
    ajustado = copy.deepcopy(modelo).to(dispositivo).eval()  # BN con estadísticos de entrenamiento
    for p in ajustado.parameters():
        p.requires_grad_(False)
    parametros = (ajustables_de or ajustables)(ajustado)
    for p in parametros:
        p.requires_grad_(True)
    seleccion = np.zeros(len(referencia), dtype=bool); seleccion[indices] = True
    Y = np.full_like(adapt_parches['Y'], -1)
    Y[adapt_parches['parche'][seleccion], adapt_parches['r'][seleccion], adapt_parches['c'][seleccion]] = referencia[seleccion] - 1
    usados = np.flatnonzero((Y >= 0).reshape(len(Y), -1).any(1))
    optimizador = torch.optim.Adam(parametros, lr=c['lr'])
    generador = torch.Generator().manual_seed(semilla)
    for _ in range(c['epocas']):
        for lote in torch.as_tensor(usados)[torch.randperm(len(usados), generator=generador)].split(c['lote']):
            x = torch.as_tensor(adapt_parches['X'][lote.numpy()]).to(dispositivo).float()
            y = torch.as_tensor(Y[lote.numpy()]).to(dispositivo)
            perdida = nn.functional.cross_entropy(ajustado(x), y, ignore_index=-1)
            optimizador.zero_grad(); perdida.backward(); optimizador.step()
    return ajustado.eval()


class FamiliaCNN:
    """Lo que cambia entre familias en el protocolo anual: normalización de la entrada, armado de parches, carga del modelo y afinado."""

    def __init__(self, normalizador, armar, cargar, few_shot):
        self.normalizador, self.armar, self.cargar, self.few_shot = normalizador, armar, cargar, few_shot


def normalizador_estandar():
    from .mlp import Standardizer
    return Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')


FAMILIA_UNET = FamiliaCNN(normalizador_estandar, armar, lambda nombre, semilla: cargar(nombre, semilla), few_shot_cnn)


def evaluar(isla, nombres, familia=FAMILIA_UNET):
    from .dw_datos import cargar_isla
    from .dw_evaluacion import metricas_bloques
    from .dw_transferencia import seleccionar_few_shot
    cfg, base, etapa = configuracion()
    salida = RAIZ / cfg['salidas']['metricas']
    normalizador = familia.normalizador()
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    ev = cargar_isla(isla, [2024], 'evaluacion', normalizador)
    comun = np.isin(ev['referencia'], CLASES) & np.isin(ev['cruda'], CLASES)
    y, bloques = ev['referencia'][comun], ev['bloque'][comun]
    parches_ev = familia.armar(ev)
    adapt = cargar_isla(isla, [2022], 'adaptacion', normalizador)
    parches_ad = familia.armar(adapt)
    intervalo = etapa['evaluacion']['intervalos']
    p = cfg['cnn']['few_shot']

    def guardar(nombre, P, extra):
        ruta = salida / f'transferencia_{isla}_{nombre}.json'
        if ruta.exists():
            return
        pred = P[parches_ev['parche'], parches_ev['r'], parches_ev['c']][comun]
        met = metricas_bloques(y, pred, bloques, intervalo['remuestreos'], intervalo['semilla'])
        met.update(isla=isla, escenario=nombre, anio_evaluacion=2024, pixeles_comunes=int(len(y)), **extra)
        ruta.write_text(json.dumps(met, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        print(isla, nombre, flush=True)

    for modelo_nombre in nombres:
        for semilla in base['estudiante']['semillas'][:len(cfg['cnn']['semillas'])]:
            if not (RAIZ / cfg['salidas']['modelos'] / f'{modelo_nombre}_{semilla}.pt').exists():
                continue
            modelo = familia.cargar(modelo_nombre, semilla)
            nombre = f'{modelo_nombre}_{semilla}'
            if not (salida / f'transferencia_{isla}_{nombre}.json').exists():
                if dispositivo == 'cuda':
                    torch.cuda.synchronize()
                inicio = time.perf_counter()
                P = predecir(modelo, parches_ev['X'], dispositivo)
                if dispositivo == 'cuda':
                    torch.cuda.synchronize()
                segundos = time.perf_counter() - inicio
                guardar(nombre, P, {'segundos_inferencia': segundos, 'segundos_por_millon_px': segundos / int(len(comun)) * 1e6})
            for k in base['transferencia']['few_shot']['k']:
                nombre_fs = f'fs_{modelo_nombre}_{k}_{semilla}'
                if (salida / f'transferencia_{isla}_{nombre_fs}.json').exists():
                    continue
                indices, cantidades = seleccionar_few_shot(adapt['referencia'], np.ones(len(adapt['x']), dtype=bool), k, semilla)
                ajustado = familia.few_shot(modelo, parches_ad, adapt['referencia'], indices, p, semilla, dispositivo)
                guardar(nombre_fs, predecir(ajustado, parches_ev['X'], dispositivo), {'muestras_por_clase': cantidades})


def puntos_ciegos(nombres, familia=FAMILIA_UNET):
    import pandas as pd
    from .dw_datos import cargar_isla
    from .rivales_clasicos import semilla_mediana
    cfg, base, _ = configuracion()
    normalizador = familia.normalizador()
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'
    salida = RAIZ / cfg['salidas']['metricas']
    semillas = cfg['cnn']['semillas']
    for isla in ('isabela', 'fernandina'):
        d = cargar_isla(isla, [2024], 'evaluacion', normalizador, todos_los_bloques=True)  # incluye bloques de costa sin grupo
        parches = familia.armar(d)
        llave = d['fila'].astype('int64') * 100000 + d['columna']
        orden = np.argsort(llave)
        maestra = pd.read_csv(RAIZ / f'data/reference/validacion/tabla_maestra_{isla}.csv')
        buscado = maestra.fila.to_numpy('int64') * 100000 + maestra.columna.to_numpy()
        posicion = orden[np.searchsorted(llave[orden], buscado)]
        if not np.array_equal(llave[posicion], buscado):
            raise ValueError('Hay puntos ciegos fuera de los píxeles válidos')
        archivo = salida / f'puntos_ciegos_{isla}.csv'
        tabla = pd.read_csv(archivo) if archivo.exists() else pd.DataFrame({'point_id': maestra.point_id, 'estrato': maestra.estrato})
        for nombre in nombres:
            semilla = semilla_mediana(nombre, semillas)
            P = predecir(familia.cargar(nombre, semilla), parches['X'], dispositivo)
            tabla[f'clase_{nombre}'] = P[parches['parche'], parches['r'], parches['c']][posicion]
            tabla[f'semilla_{nombre}'] = semilla
        tabla.to_csv(archivo, index=False)
        print(isla, 'puntos ciegos CNN', nombres, flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='orden', required=True)
    e = sub.add_parser('entrenar'); e.add_argument('--modelo', choices=NOMBRES, required=True)
    v = sub.add_parser('evaluar'); v.add_argument('--isla', choices=['isabela', 'fernandina'], required=True)
    v.add_argument('--modelos', nargs='+', default=list(NOMBRES))
    sub.add_parser('puntos')
    args = parser.parse_args()
    cfg = yaml.safe_load((RAIZ / 'configs/rivales_3c.yaml').read_text())
    if args.orden == 'entrenar':
        for semilla in cfg['cnn']['semillas']:
            entrenar(args.modelo, semilla)
    elif args.orden == 'evaluar':
        evaluar(args.isla, args.modelos)
    else:
        puntos_ciegos(list(NOMBRES))


if __name__ == '__main__':
    main()
