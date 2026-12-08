"""Piloto de viabilidad de OlmoEarth con compuestos Landsat mensuales."""

from datetime import date
import warnings

import numpy as np


def mascara_qa_numpy(qa, radsat):
    qa, radsat = np.broadcast_arrays(np.asarray(qa), np.asarray(radsat))
    return ((qa.astype(np.uint32) & 31) == 0) & (radsat == 0)


def compuesto_mensual(observaciones, qa, radsat):
    valores = np.asarray(observaciones, dtype=float)
    mascara = mascara_qa_numpy(qa, radsat)
    if valores.ndim != mascara.ndim + 1 or valores.shape[:-1] != mascara.shape:
        raise ValueError('Las observaciones y máscaras deben tener dimensiones compatibles.')
    if not len(valores):
        return np.full(valores.shape[1:], np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='All-NaN slice encountered', category=RuntimeWarning)
        return np.nanmedian(np.where(mascara[..., None], valores, np.nan), axis=0)


def secuencia_causal(anio, temporada):
    inicio = date.fromisoformat(f"{anio}-{temporada['inicio']}")
    fin = date.fromisoformat(f"{anio}-{temporada['fin']}")
    if inicio > fin:
        raise ValueError('La temporada debe estar contenida en un año.')
    return [date(anio, mes, 1) for mes in range(inicio.month, fin.month + 1)]


def verificar_sin_futuro(meses, temporada):
    if not meses:
        raise ValueError('La secuencia no puede estar vacía.')
    anio = meses[0].year
    permitidos = secuencia_causal(anio, temporada)
    if any(m not in permitidos for m in meses) or list(meses) != sorted(set(meses)):
        raise ValueError('La secuencia contiene meses fuera de la temporada o desordenados.')
    return True


def resolucion_efectiva(tamano_parche):
    if not isinstance(tamano_parche, int) or tamano_parche < 1:
        raise ValueError('El tamaño del parche debe ser un entero positivo.')
    return tamano_parche * 30, tamano_parche


def componentes_principales(embeddings, n=3):
    datos = np.asarray(embeddings, dtype=float)
    if datos.ndim != 2 or not 1 <= n <= min(datos.shape) or not np.isfinite(datos).all():
        raise ValueError('La PCA necesita una matriz finita y suficientes dimensiones.')
    centrados = datos - datos.mean(axis=0)
    _, _, componentes = np.linalg.svd(centrados, full_matrices=False)
    componentes = componentes[:n]
    signos = np.sign(componentes[np.arange(n), np.abs(componentes).argmax(axis=1)])
    return centrados @ (componentes * signos[:, None]).T


def _leer_mes(items, transformacion, crs, lado, escala):
    import time
    import rasterio
    from rasterio.errors import RasterioIOError
    from pystac_client.exceptions import APIError
    from rasterio.vrt import WarpedVRT

    nombres = ('blue', 'green', 'red', 'nir08', 'swir16', 'swir22', 'qa_pixel', 'qa_radsat')
    observaciones, mascaras, saturaciones = [], [], []
    for item in items:
        bandas, validas = [], []
        for nombre in nombres:
            for intento in range(3):
                try:
                    with rasterio.open(item.assets[nombre].href) as origen:
                        with WarpedVRT(origen, crs=crs, transform=transformacion,
                                       width=lado, height=lado) as ventana:
                            banda = ventana.read(1, masked=True)
                    break
                except RasterioIOError:
                    if intento == 2:
                        raise
                    time.sleep(2 ** intento)
            bandas.append(banda.filled(0))
            validas.append(~np.ma.getmaskarray(banda))
        valido = np.logical_and.reduce(validas)
        reflectancia = np.stack(bandas[:6], axis=-1).astype(float)
        reflectancia = reflectancia * escala['multiplicador'] + escala['desplazamiento']
        observaciones.append(np.where(valido[..., None], reflectancia, np.nan))
        mascaras.append(bandas[6])
        saturaciones.append(bandas[7])
    if not observaciones:
        return np.full((lado, lado, 6), np.nan)
    return compuesto_mensual(observaciones, mascaras, saturaciones)


def ejecutar(raiz):
    import calendar
    import csv
    import json
    import time
    from pathlib import Path

    from rasterio.errors import RasterioIOError
    from pystac_client.exceptions import APIError

    import matplotlib.pyplot as plt
    import pandas as pd
    import planetary_computer
    import pystac_client
    import torch
    import yaml
    from pyproj import Transformer
    from rasterio.transform import from_origin
    from olmoearth_pretrain_minimal import ModelID, NormalizerV1_2, load_model_from_id
    from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.utils.constants import Modality
    from olmoearth_pretrain_minimal.olmoearth_pretrain_v1.utils.datatypes import MaskedOlmoEarthSample, MaskValue
    from galapagos_fewshot.dynamic_world_piloto import seleccionar_bloques

    raiz = Path(raiz)
    cfg = yaml.safe_load((raiz / 'configs/stage1b.yaml').read_text())
    with (raiz / cfg['particiones']['archivos_congelados']['sc']).open(newline='') as archivo:
        bloques = pd.DataFrame(fila for fila in csv.DictReader(archivo) if fila['grupo'] == 'entrenamiento')
    bloques[['bloque_x', 'bloque_y']] = bloques[['bloque_x', 'bloque_y']].astype(int)
    bloques = seleccionar_bloques(bloques)
    crs = cfg['islas']['crs']['san_cristobal']
    lado_m = cfg['particiones']['bloque_m']
    lado = lado_m // 30
    if lado * 30 != lado_m:
        raise ValueError('El bloque debe contener un número entero de píxeles de 30 m.')
    transformar = Transformer.from_crs(crs, 'EPSG:4326', always_xy=True)
    catalogo = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1', modifier=planetary_computer.sign_inplace)
    torch.manual_seed(0)
    dispositivo = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    modelo = load_model_from_id(ModelID.OLMOEARTH_V1_2_TINY).to(dispositivo).eval()
    parche = modelo.encoder.max_patch_size
    if lado % parche:
        raise ValueError('El tamaño de bloque no es divisible por el parche.')
    normalizador = NormalizerV1_2()
    orden = Modality.LANDSAT.band_order
    salida = raiz / 'results/olmoearth_piloto'
    figuras = raiz / 'results/figures'
    salida.mkdir(parents=True, exist_ok=True)
    figuras.mkdir(parents=True, exist_ok=True)
    filas = []
    figura_guardada = False
    for bloque in bloques.itertuples():
        inicio_bloque = time.perf_counter()
        if dispositivo.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dispositivo)
        izquierda, abajo = bloque.bloque_x * lado_m, bloque.bloque_y * lado_m
        arriba = abajo + lado_m
        transformacion = from_origin(izquierda, arriba, 30, 30)
        bbox = transformar.transform_bounds(izquierda, abajo, izquierda + lado_m, arriba, densify_pts=21)
        filas_bloque = []
        for nombre, temporada in cfg['composicion']['temporadas'].items():
            meses = secuencia_causal(2019, temporada)
            verificar_sin_futuro(meses, temporada)
            mensuales = []
            for mes in meses:
                fin = date(mes.year, mes.month, calendar.monthrange(mes.year, mes.month)[1])
                for intento in range(3):
                    # Cada intento busca de nuevo para obtener URLs firmadas con token vigente.
                    try:
                        items = list(catalogo.search(collections=['landsat-c2-l2'], bbox=bbox,
                            datetime=f'{mes.isoformat()}/{fin.isoformat()}',
                            query={'platform': {'in': ['landsat-8', 'landsat-9']}}).items())
                        compuesto = _leer_mes(items, transformacion, crs, lado, cfg['composicion']['escala'])
                        break
                    except (RasterioIOError, APIError):
                        if intento == 2:
                            raise
                        time.sleep(5)
                mensuales.append(compuesto)
                filas_bloque.append({'bloque_x': bloque.bloque_x, 'bloque_y': bloque.bloque_y,
                    'temporada': nombre, 'mes': mes.isoformat(), 'escenas': len(items),
                    'cobertura': float(np.isfinite(compuesto).all(axis=-1).mean()), 'sin_futuro': True})
            serie = np.stack(mensuales, axis=2)
            valido = np.isfinite(serie).all(axis=-1)
            entrada = np.full((1, lado, lado, len(meses), len(orden)), np.nan, dtype=np.float32)
            escala = cfg['composicion']['escala']
            for i in range(6):
                entrada[0, ..., orden.index(f'B{i + 2}')] = (serie[..., i] - escala['desplazamiento']) / escala['multiplicador']
            normalizada = normalizador.normalize(Modality.LANDSAT, entrada).astype(np.float32)
            # El codificador toma una máscara por parche; un parche vacío se excluye.
            presente = valido.reshape(lado // parche, parche, lado // parche, parche, len(meses)).any(axis=(1, 3))
            mascara = np.repeat(np.repeat(presente, parche, axis=0), parche, axis=1)
            mascara = np.where(mascara, MaskValue.ONLINE_ENCODER.value, MaskValue.MISSING.value)
            marcas = np.array([[[calendar.monthrange(m.year, m.month)[1], m.month - 1, m.year] for m in meses]])
            muestra = MaskedOlmoEarthSample(timestamps=torch.as_tensor(marcas, device=dispositivo),
                landsat=torch.as_tensor(normalizada, device=dispositivo),
                landsat_mask=torch.as_tensor(mascara[None, ..., None], device=dispositivo))
            if not presente.any():
                resolucion, factor = resolucion_efectiva(parche)
                for fila in filas_bloque[-len(meses):]:
                    fila.update({'parche_px': parche, 'resolucion_m': resolucion,
                                 'factor_remuestreo': factor, 'salida_alto': None,
                                 'salida_ancho': None, 'embedding': 'sin observaciones'})
                continue
            with torch.no_grad():
                tokens = modelo.encoder(muestra, patch_size=parche, input_res=30)['tokens_and_masks'].landsat
            if dispositivo.type == 'cuda':
                torch.cuda.synchronize(dispositivo)
            emb = tokens[0, :, :, -1, 0, :].detach().cpu().numpy()
            resolucion, factor = resolucion_efectiva(parche)
            for fila in filas_bloque[-len(meses):]:
                fila.update({'parche_px': parche, 'resolucion_m': resolucion, 'factor_remuestreo': factor,
                             'salida_alto': emb.shape[0], 'salida_ancho': emb.shape[1], 'embedding': 'calculado'})
            validos_ultimo = presente[..., -1]
            if not figura_guardada and validos_ultimo.sum() >= 3:
                mapa = np.zeros((*emb.shape[:2], 3))
                pca = componentes_principales(emb[validos_ultimo])
                rango = np.ptp(pca, axis=0)
                mapa[validos_ultimo] = (pca - pca.min(axis=0)) / np.where(rango == 0, 1, rango)
                fig, ax = plt.subplots()
                ax.imshow(np.repeat(np.repeat(mapa, factor, axis=0), factor, axis=1))
                ax.set_title(f'PCA OlmoEarth: bloque {bloque.bloque_x}, {bloque.bloque_y}, {nombre}')
                fig.tight_layout()
                fig.savefig(figuras / 'olmoearth_piloto_pca.png', dpi=150)
                plt.close(fig)
                figura_guardada = True
        tiempo = time.perf_counter() - inicio_bloque
        memoria = torch.cuda.max_memory_allocated(dispositivo) if dispositivo.type == 'cuda' else None
        for fila in filas_bloque:
            fila.update({'tiempo_bloque_s': tiempo, 'memoria_gpu_pico_bytes': memoria, 'dispositivo': str(dispositivo)})
        filas.extend(filas_bloque)
    tabla = pd.DataFrame(filas)
    tabla.to_csv(salida / 'resultados.csv', index=False)
    (salida / 'resultados.json').write_text(json.dumps(filas, ensure_ascii=False, indent=2), encoding='utf-8')
    (salida / 'resumen.md').write_text('# Piloto OlmoEarth\n\nCobertura y viabilidad, sin precisión. '
        'Las cinco bandas Landsat no disponibles se indican al normalizador como ausentes; '
        'los parches se amplían por vecino más cercano y no recuperan detalle espacial.\n\n```\n'
        + tabla.to_string(index=False) + '\n```\n', encoding='utf-8')
    return tabla


def main():
    from pathlib import Path
    from dotenv import load_dotenv
    raiz = Path(__file__).resolve().parents[2]
    load_dotenv(raiz / '.env')
    ejecutar(raiz)


if __name__ == '__main__':
    main()
