"""Lectura local y alineada de entradas para la destilación DW."""
from pathlib import Path

import numpy as np
import rasterio
import yaml
from affine import Affine

from .dw_cubo import RAIZ, a_tres_clases, moda_anual, mascara_terrestre
from .dw_limpieza import mascara_bloques
from .mlp import Standardizer
from .split import block_indices


def etiquetas_dw(limpio, cubo):
    """Conserva los códigos DW 0..8 y deriva las macroclases con el mapeo de fase A."""
    y9 = limpio['etiquetas9']
    y = a_tres_clases(y9)
    if not np.array_equal(y, limpio['etiquetas3']):
        raise ValueError('Las etiquetas limpias de 9 y 3 clases no coinciden')
    cruda9 = moda_anual(cubo['conteos'])
    return {'y9': y9, 'y': y, 'cruda9': cruda9, 'cruda': a_tres_clases(cruda9)}


def cargar_isla(isla, anios, grupo, normalizador=None, *, maximo_por_anio=None, semilla=0, todos_los_bloques=False):
    """Carga únicamente píxeles válidos del grupo; nunca ajusta el normalizador."""
    if isla not in ('san_cristobal', 'isabela', 'fernandina') or not anios:
        raise ValueError('Isla o años inválidos')
    cfg = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    protocolo = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())['anios_protocolo'][isla]
    for anio_protocolo in protocolo:
        requeridos = [RAIZ / f'data/processed/{carpeta}/{isla}_{anio_protocolo}.npz'
                      for carpeta in ('dw_cubo', 'dw_limpio')]
        requeridos.extend(RAIZ / f'data/interim/1b/{isla}_{anio_protocolo}_{temporada}.tif'
                          for temporada in ('calida', 'garua'))
        for ruta in requeridos:
            if not ruta.is_file():
                raise FileNotFoundError(f'Falta año del protocolo {isla} {anio_protocolo}: {ruta}')
    anios = list(anios)
    if 2021 in anios:
        raise ValueError('2021 está excluido del protocolo')
    if not set(anios) <= set(protocolo):
        raise ValueError(f'Año fuera del protocolo de {isla}: {anios}')
    grupos = {'san_cristobal': ('entrenamiento', 'validacion', 'prueba'),
              'isabela': ('adaptacion', 'evaluacion'), 'fernandina': ('adaptacion', 'evaluacion')}
    if grupo not in grupos[isla]:
        raise ValueError('Grupo incompatible con la isla')
    particion = RAIZ / 'results/stage1b_registro' / ('particiones_sc.csv' if isla == 'san_cristobal' else f'particiones_{isla}.csv')
    rng = np.random.default_rng(semilla)
    resultado = {k: [] for k in ('x', 'y', 'y9', 'cruda', 'cruda9', 'peso', 'retenido', 'bloque', 'anio', 'referencia', 'fila', 'columna', 'f_valid', 'tierra')}
    for anio in anios:
        rutas = [RAIZ / 'data/processed/dw_limpio' / f'{isla}_{anio}.npz',
                 RAIZ / 'data/processed/dw_cubo' / f'{isla}_{anio}.npz']
        rutas += [RAIZ / 'data/interim/1b' / f'{isla}_{anio}_{t}.tif' for t in ('calida', 'garua')]
        for ruta in rutas:
            if not ruta.is_file():
                raise FileNotFoundError(f'Falta archivo del protocolo {isla} {anio}: {ruta}')
        with np.load(rutas[0]) as limpio, np.load(rutas[1]) as cubo:
            etiquetas = etiquetas_dw(limpio, cubo)
            peso, retenido = limpio['confianza'], limpio['retenido']
            validez = cubo['meses_validos'].astype('float32') / 12
            meta_limpio = (etiquetas['y'].shape, Affine(*limpio['transform']), str(limpio['crs']))
            meta_cubo = (validez.shape, Affine(*cubo['transform']), str(cubo['crs']))
        capas = []
        for ruta in rutas[2:]:
            with rasterio.open(ruta) as src:
                actual = (src.shape, src.transform, src.crs)
                if capas and actual != metadatos:
                    raise ValueError(f'Rejillas de temporadas incompatibles: {ruta}')
                metadatos = actual
                bandas = src.read(indexes=list(range(1, 9)), masked=True).astype('float32').filled(np.nan)
                capas.append(bandas)
        forma, transformada, crs = metadatos
        if meta_limpio != (forma, transformada, str(crs)) or meta_cubo != meta_limpio:
            raise ValueError(f'Las etiquetas no coinciden con la rejilla: {isla} {anio}')
        dem = []
        for nombre in ('elevacion', 'pendiente'):
            with rasterio.open(RAIZ / 'data/interim/dem30' / f'{isla}_{nombre}.tif') as src:
                if (src.shape, src.transform, src.crs) != metadatos:
                    raise ValueError(f'DEM no alineado: {isla} {nombre}')
                dem.append(src.read(1, masked=True).astype('float32').filled(np.nan))
        with rasterio.open(RAIZ / 'data/reference' / f'referencias_{isla}_30m.tif') as src:
            if (src.shape, src.transform, src.crs) != metadatos:
                raise ValueError(f'Referencia no alineada: {isla}')
            referencia = src.read(1)
        tierra = mascara_terrestre(RAIZ / cfg['islas']['aoi'][isla], forma, transformada, crs)
        # todos_los_bloques solo sirve para predecir puntos ciegos en bloques sin grupo (borde de costa); nunca para entrenar ni evaluar
        dentro = np.ones(forma, dtype=bool) if todos_los_bloques else mascara_bloques(forma, transformada, cfg['particiones']['bloque_m'], particion, grupo)
        minimo = cfg['composicion']['min_observaciones_por_pixel_temporada_anio']
        valido = tierra & dentro & np.isfinite(dem[0]) & np.isfinite(dem[1])
        for capa in capas:
            valido &= np.isfinite(capa[:6]).all(axis=0) & (capa[6] >= minimo)
        indices = np.flatnonzero(valido)
        if maximo_por_anio is not None and len(indices) > maximo_por_anio:
            indices = np.sort(rng.choice(indices, maximo_por_anio, replace=False))
        x = np.column_stack([capa[i].ravel()[indices] / 10000 for capa in capas for i in range(6)] +
                            [d.ravel()[indices] for d in dem]).astype('float32')
        if normalizador is not None:
            x[:, :12] = normalizador(x[:, :12])
        bx, by = block_indices(forma, transformada, cfg['particiones']['bloque_m'])
        fila, columna = np.unravel_index(indices, forma)
        valores = dict(x=x, **{k: v.ravel()[indices] for k, v in etiquetas.items()},
                       peso=peso.ravel()[indices], retenido=retenido.ravel()[indices],
                       bloque=bx.ravel()[indices] * 1000003 + by.ravel()[indices],
                       anio=np.full(len(indices), anio), referencia=referencia.ravel()[indices],
                       fila=fila, columna=columna, f_valid=validez.ravel()[indices],
                       tierra=tierra.ravel()[indices])
        for clave in resultado:
            resultado[clave].append(valores[clave])
    return {clave: np.concatenate(valores) for clave, valores in resultado.items()}


def ajustar_normalizador(datos, ruta):
    """Ajusta exclusivamente sobre las muestras ya seleccionadas de entrenamiento SC."""
    if not len(datos['x']) or not np.isfinite(datos['x'][:, :12]).all():
        raise ValueError('Entrenamiento sin entradas válidas')
    normalizador = Standardizer.fit(datos['x'][:, :12])
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    normalizador.to_json(ruta)
    return normalizador
