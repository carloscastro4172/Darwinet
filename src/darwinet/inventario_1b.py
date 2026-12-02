"""Inventario local de los compuestos y las particiones de la etapa 1b."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd
import rasterio
import yaml

RAIZ = Path(__file__).resolve().parents[2]
BANDAS = ('blue', 'green', 'red', 'nir', 'swir1', 'swir2', 'n_obs', 'land')


def _ruta(raiz, isla, anio, temporada):
    return Path(raiz) / 'data' / 'interim' / '1b' / f'{isla}_{anio}_{temporada}.tif'


def _config():
    with (RAIZ / 'configs/stage1b.yaml').open() as archivo:
        return yaml.safe_load(archivo)


def leer_compuesto(isla, anio, temporada, raiz):
    ruta = _ruta(raiz, isla, anio, temporada)
    if not ruta.exists():
        return None
    with rasterio.open(ruta) as fuente:
        datos = fuente.read(masked=True).astype('float32').filled(np.nan)
    return dict(zip(BANDAS, datos))


def rgb(compuesto, bandas=('red', 'green', 'blue')):
    canales = []
    for banda in bandas:
        valores = compuesto[banda]
        finitos = np.isfinite(valores)
        salida = np.full(valores.shape, np.nan, dtype='float32')
        if finitos.any():
            bajo, alto = np.percentile(valores[finitos], [2, 98])
            salida[finitos] = np.clip((valores[finitos] - bajo) / (alto - bajo), 0, 1) if alto > bajo else 0
        canales.append(salida)
    imagen = np.stack(canales, axis=-1)
    imagen[~np.isfinite(imagen).all(axis=-1)] = np.nan
    return imagen


def cobertura(raiz, islas, anios, temporadas, min_obs=3):
    filas = []
    for isla in islas:
        for anio in anios:
            for temporada in temporadas:
                ruta = _ruta(raiz, isla, anio, temporada)
                tierra = validos = 0
                if ruta.exists():
                    with rasterio.open(ruta) as fuente:
                        for _, ventana in fuente.block_windows(1):
                            obs, land = fuente.read([7, 8], window=ventana, masked=True)
                            mascara = (land == 1).filled(False)
                            tierra += int(mascara.sum())
                            validos += int((mascara & (obs >= min_obs).filled(False)).sum())
                    fraccion = validos / tierra if tierra else np.nan
                else:
                    tierra = fraccion = np.nan
                filas.append((isla, anio, temporada, tierra, fraccion))
    return pd.DataFrame(filas, columns=['isla', 'anio', 'temporada', 'pixeles_tierra', 'fraccion_con_min_obs'])


def _guardar_figura(figura, nombre):
    ruta = RAIZ / 'results/figures' / nombre
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, dpi=150, bbox_inches='tight')


def graficar_rgb_grilla(raiz, islas, anios, temporadas):
    figura, ejes = plt.subplots(len(islas) * len(temporadas), len(anios),
                                figsize=(2.1 * len(anios), 2.3 * len(islas) * len(temporadas)), squeeze=False)
    for fila, (isla, temporada) in enumerate((i, t) for i in islas for t in temporadas):
        for columna, anio in enumerate(anios):
            eje = ejes[fila, columna]
            ruta = _ruta(raiz, isla, anio, temporada)
            if ruta.exists():
                with rasterio.open(ruta) as fuente:
                    escala = min(1, 500 / max(fuente.height, fuente.width))
                    forma = (3, max(1, round(fuente.height * escala)), max(1, round(fuente.width * escala)))
                    datos = fuente.read([3, 2, 1], out_shape=forma, masked=True).astype('float32').filled(np.nan)
                eje.imshow(rgb(dict(zip(('red', 'green', 'blue'), datos))))
            else:
                eje.text(0.5, 0.5, 'sin exportar', ha='center', va='center', transform=eje.transAxes)
            eje.set_xticks([])
            eje.set_yticks([])
            if fila == 0:
                eje.set_title(str(anio))
            if columna == 0:
                eje.set_ylabel(f'{isla.replace("_", " ")}\n{temporada}')
    figura.tight_layout()
    _guardar_figura(figura, '1b_rgb_compuestos.png')
    return figura


def graficar_cobertura(df):
    islas = df['isla'].drop_duplicates().tolist()
    figura, ejes = plt.subplots(len(islas), 1, figsize=(10, 3.5 * len(islas)), squeeze=False, sharex=True)
    excluidos = _config()['anios']['excluido_entrenamiento_y_pca']
    for eje, isla in zip(ejes[:, 0], islas):
        for temporada, grupo in df[df.isla == isla].groupby('temporada', sort=False):
            eje.plot(grupo.anio, grupo.fraccion_con_min_obs, marker='o', label=temporada)
        for anio in excluidos:
            eje.axvline(anio, color='gray', linestyle='--', label=f'{anio}: excluido de entrenamiento')
        eje.set_title(isla.replace('_', ' ').title())
        eje.set_ylabel('Fracción de tierra con observaciones suficientes')
        eje.set_ylim(0, 1.05)
        eje.legend()
        eje.grid(alpha=0.25)
    ejes[-1, 0].set_xlabel('Año')
    figura.tight_layout()
    _guardar_figura(figura, '1b_cobertura_observaciones.png')
    return figura


def graficar_bloques(csv_sc, csv_isabela):
    colores = {'entrenamiento': '#2878b5', 'validacion': '#e99b29', 'prueba': '#cc4c4c',
               'adaptacion': '#3e9b69', 'evaluacion': '#8864a8'}
    tamano = _config()['particiones']['bloque_m']
    figura, ejes = plt.subplots(1, 2, figsize=(12, 8))
    for eje, ruta, titulo in zip(ejes, (csv_sc, csv_isabela), ('San Cristóbal', 'Isabela')):
        tabla = pd.read_csv(ruta)
        for fila in tabla.itertuples(index=False):
            eje.add_patch(Rectangle((fila.bloque_x * tamano, fila.bloque_y * tamano), tamano, tamano,
                                    facecolor=colores[fila.grupo], edgecolor='none'))
        eje.autoscale_view()
        eje.set_aspect('equal')
        eje.set_title(titulo)
        eje.set_xlabel('Este UTM (m)')
        eje.set_ylabel('Norte UTM (m)')
        eje.legend(handles=[Patch(color=colores[g], label=g) for g in tabla.grupo.unique()], loc='best')
    figura.tight_layout()
    _guardar_figura(figura, '1b_bloques_congelados.png')
    return figura


def guardar_cobertura(df):
    ruta = RAIZ / 'results/stage1b_mediciones/G10_cobertura_obs_feb_may.csv'
    ruta.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ruta, index=False)
    return ruta


def ejecutar_inventario():
    config = _config()
    islas = list(config['islas'][clave] for clave in ('calibracion', 'transferencia'))
    anios = config['composicion']['anios_exportados']
    temporadas = list(config['composicion']['temporadas'])
    df = cobertura(RAIZ, islas, anios, temporadas,
                   config['composicion']['min_observaciones_por_pixel_temporada_anio'])
    guardar_cobertura(df)
    return df


def mostrar_rgb():
    config = _config()
    return graficar_rgb_grilla(RAIZ, [config['islas']['calibracion'], config['islas']['transferencia']],
                               config['composicion']['anios_exportados'], config['composicion']['temporadas'])


def mostrar_bloques():
    rutas = _config()['particiones']['archivos_congelados']
    return graficar_bloques(RAIZ / rutas['sc'], RAIZ / rutas['isabela'])


def compuestos_ausentes(df):
    return df.loc[df.pixeles_tierra.isna(), ['isla', 'anio', 'temporada']]


def reporte_exportacion():
    return pd.read_csv(RAIZ / 'results/stage1b_exportacion/exportacion.csv')
