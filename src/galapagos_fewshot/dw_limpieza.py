"""Reglas físicas y filtrado de pseudo-etiquetas Dynamic World."""
import numpy as np
from scipy import ndimage

from .dw_cubo import a_tres_clases, entropia_votos, f_valid, mascara_tau, moda_anual


def limpiar(cubo, dem, isla, cfg):
    if 'umbrales_fijos' not in cfg:
        raise ValueError('Se requieren umbrales de entrenamiento de San Cristóbal')
    votos = np.asarray(cubo['conteos'])
    original = moda_anual(votos)
    etiquetas = original.copy()
    pendiente = np.asarray(dem['pendiente'])
    elevacion = np.asarray(dem['elevacion'])
    natural = np.array([0, 1, 2, 3, 5, 7])
    reemplazo = natural[votos[natural].argmax(axis=0)]
    afectados = {}
    artificial = (etiquetas == 4) | (etiquetas == 6)
    mascara = artificial & (pendiente > cfg['pendiente_grados'])
    etiquetas[mascara] = reemplazo[mascara]
    afectados['pendiente'] = int(mascara.sum())
    mascara = ((etiquetas == 4) | (etiquetas == 6)) if isla == 'fernandina' else np.zeros_like(etiquetas, dtype=bool)
    etiquetas[mascara] = reemplazo[mascara]
    afectados['fernandina'] = int(mascara.sum())
    agua = etiquetas == 0
    parches, cantidad = ndimage.label(agua, structure=np.ones((3, 3)))
    tamanos = np.bincount(parches.ravel(), minlength=cantidad + 1)
    total = votos.sum(axis=0)
    proporcion = np.divide(votos[0], total, out=np.zeros_like(total, dtype=float), where=total > 0)
    mascara = agua & (elevacion > cfg['elevacion_agua_m']) & ((proporcion < cfg['voto_minimo_agua']) | (tamanos[parches] < cfg['parche_minimo']))
    etiquetas[mascara] = 7
    afectados['agua_elevada'] = int(mascara.sum())
    mascara = etiquetas == 8
    etiquetas[mascara] = 7
    afectados['nieve'] = int(mascara.sum())
    entropia = entropia_votos(votos)
    valido = mascara_tau(f_valid(cubo['meses_validos']), cfg['tau_principal']) & np.isfinite(entropia)
    umbrales = dict(cfg.get('umbrales_fijos', {}))
    retenido = np.zeros_like(valido)
    for clase, umbral in umbrales.items():
        retenido |= valido & (original == int(clase)) & (entropia <= umbral)
    afectados['umbrales'] = umbrales
    afectados['retenidos'] = int(retenido.sum())
    return etiquetas, a_tres_clases(etiquetas), 1 - entropia, retenido, afectados


def mascara_bloques(forma, transformada, lado_m, ruta, grupo):
    import csv
    from .split import block_indices
    with open(ruta, encoding='utf-8', newline='') as archivo:
        bloques = {(int(fila['bloque_x']), int(fila['bloque_y'])) for fila in csv.DictReader(archivo)
                   if fila['grupo'] == grupo}
    bx, by = block_indices(forma, transformada, lado_m)
    pares = np.column_stack((bx.ravel(), by.ravel()))
    unicos, inverso = np.unique(pares, axis=0, return_inverse=True)
    seleccion = np.array([tuple(par) in bloques for par in unicos])
    return seleccion[inverso].reshape(forma)


def mascara_adaptacion_fernandina(forma, transformada, lado_m, semilla, fraccion):
    from .split import block_indices, _block_uniform
    bx, by = block_indices(forma, transformada, lado_m)
    pares = np.column_stack((bx.ravel(), by.ravel()))
    unicos, inverso = np.unique(pares, axis=0, return_inverse=True)
    seleccion = np.array([_block_uniform(x, y, semilla) < fraccion for x, y in unicos])
    return seleccion[inverso].reshape(forma)


from .dw_cubo import RAIZ


def cargar_dem(isla):
    import rasterio
    dem = {}
    metadatos = None
    for capa in ('elevacion', 'pendiente'):
        ruta = RAIZ / 'data/interim/dem30' / f'{isla}_{capa}.tif'
        if not ruta.exists():
            raise FileNotFoundError(f'DEM local ausente: {ruta}')
        with rasterio.open(ruta) as fuente:
            actual = (fuente.shape, fuente.transform, fuente.crs)
            if metadatos is not None and actual != metadatos:
                raise ValueError('Las rejillas de elevación y pendiente no coinciden')
            dem[capa] = fuente.read(1, masked=True).filled(np.nan)
            metadatos = actual
    return dem, metadatos


def ajustar_umbrales(anios, cfg, bloque_m):
    """Ajusta cuantiles conjuntos usando únicamente bloques SC de entrenamiento."""
    from affine import Affine
    permitidos = set(cfg['anios_entrenamiento'])
    if not anios or not set(anios) <= permitidos:
        raise ValueError('Solo se permiten años de entrenamiento de San Cristóbal')
    muestras = [[] for _ in range(9)]
    particion = RAIZ / 'results/stage1b_registro/particiones_sc.csv'
    for anio in sorted(anios):
        ruta = RAIZ / 'data/processed/dw_cubo' / f'san_cristobal_{anio}.npz'
        with np.load(ruta) as cubo:
            votos = cubo['conteos']
            entropia = entropia_votos(votos)
            original = moda_anual(votos)
            bloques = mascara_bloques(original.shape, Affine(*cubo['transform']), bloque_m, particion, 'entrenamiento')
            valido = bloques & mascara_tau(f_valid(cubo['meses_validos']), cfg['tau_principal']) & np.isfinite(entropia)
            for clase in range(9):
                muestras[clase].append(entropia[valido & (original == clase)])
    muestras = [np.concatenate(m) for m in muestras]
    conjunto = np.concatenate(muestras)
    if not conjunto.size:
        raise ValueError('No hay píxeles de entrenamiento con datos')
    global_ = bool(cfg.get('ablacion_cuantil_global', False))
    umbrales = {str(c): float(np.quantile(conjunto if global_ else m, cfg['cuantil']))
                for c, m in enumerate(muestras) if m.size}
    return {'anios': sorted(anios), 'umbrales': umbrales, 'muestras_por_clase': {str(c): int(m.size) for c, m in enumerate(muestras)},
            'cuantil': cfg['cuantil'], 'tau': cfg['tau_principal'], 'ablacion_cuantil_global': global_}


def procesar(isla, anio, cfg, bloque_m):
    if 'anios_protocolo' in cfg and anio not in cfg['anios_protocolo'].get(isla, []):
        raise ValueError(f'Año fuera del protocolo: {isla} {anio}')
    if anio == 2021 or (isla == 'san_cristobal' and anio == 2025):
        raise ValueError(f'Año restringido para ajuste de limpieza: {isla} {anio}')
    import json
    from affine import Affine
    from rasterio.crs import CRS
    if 'umbrales_fijos' not in cfg:
        raise ValueError('Se requieren umbrales ajustados previamente con entrenamiento de San Cristóbal')
    ruta = RAIZ / 'data/processed/dw_cubo' / f'{isla}_{anio}.npz'
    with np.load(ruta) as archivo:
        cubo = {clave: archivo[clave] for clave in ('conteos', 'meses_validos', 'transform', 'crs')}
    transformada = Affine(*cubo['transform'])
    dem, (forma, transform_dem, crs_dem) = cargar_dem(isla)
    if forma != cubo['meses_validos'].shape or transformada != transform_dem or CRS.from_user_input(str(cubo['crs'])) != CRS.from_user_input(crs_dem):
        raise ValueError('El DEM y el cubo no comparten rejilla')
    cubo['entrenamiento'] = np.array(False)  # El ajuste se hizo previamente en San Cristóbal.
    etiquetas, macro, confianza, retenido, metricas = limpiar(cubo, dem, isla, cfg)
    original = moda_anual(cubo['conteos'])
    entropia = entropia_votos(cubo['conteos'])
    aceptado = np.zeros(forma, dtype=bool)
    for clase, umbral in metricas['umbrales'].items():
        aceptado |= (original == int(clase)) & (entropia <= umbral)
    metricas['retenidos_por_tau'] = {str(tau): int((aceptado & mascara_tau(f_valid(cubo['meses_validos']), tau)).sum()) for tau in cfg['escalera_tau']}
    salida = RAIZ / 'data/processed/dw_limpio' / f'{isla}_{anio}.npz'
    salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(salida, etiquetas9=etiquetas, etiquetas3=macro, confianza=confianza,
                        retenido=retenido, transform=cubo['transform'], crs=cubo['crs'])
    ruta_metricas = RAIZ / 'results/metrics' / f'dw_limpieza_{isla}_{anio}.json'
    ruta_metricas.parent.mkdir(parents=True, exist_ok=True)
    ruta_metricas.write_text(json.dumps(metricas, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return salida


def main():
    import argparse
    import yaml
    from .manifiesto_dw import _anios
    parser = argparse.ArgumentParser()
    parser.add_argument('--isla', required=True)
    parser.add_argument('--anios', required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    import json
    referencia = json.loads((RAIZ / 'results/metrics/dw_umbrales_entrenamiento.json').read_text())
    cfg['umbrales_fijos'] = referencia['umbrales']
    for anio in _anios(args.anios):
        try:
            print(procesar(args.isla, anio, cfg, etapa['particiones']['bloque_m']))
        except FileNotFoundError as error:
            print(f'{anio}: {error}')


def pendiente_dem(elevacion, resolucion):
    elevacion = np.asarray(elevacion, dtype='float32')
    dx = ndimage.sobel(elevacion, axis=1, mode='nearest') / (8 * resolucion)
    dy = ndimage.sobel(elevacion, axis=0, mode='nearest') / (8 * resolucion)
    return np.degrees(np.arctan(np.hypot(dx, dy)))


def preparar_dem(isla):
    """Descarga y cachea DEM solo cuando se llama explícitamente."""
    import rasterio
    import yaml
    from rasterio.warp import transform_bounds
    from darwinet.referencias import _leer_capa, _teselas
    compuestos = sorted((RAIZ / 'data/interim/1b').glob(f'{isla}_*_calida.tif'))
    if not compuestos:
        raise FileNotFoundError(f'No hay compuesto Landsat para {isla}')
    cfg = yaml.safe_load((RAIZ / 'configs/base.yaml').read_text())['referencias']
    with rasterio.open(compuestos[0]) as fuente:
        bbox = transform_bounds(fuente.crs, 'EPSG:4326', *fuente.bounds, densify_pts=21)
        urls = _teselas(cfg, bbox, nombres=('dem',))[0]
        elevacion = _leer_capa(urls, fuente.crs, fuente.transform, fuente.shape)
        pendiente = pendiente_dem(elevacion, abs(fuente.transform.a))
        perfil = fuente.profile.copy()
        perfil.update(count=1, dtype='float32', nodata=np.nan, compress='deflate')
        carpeta = RAIZ / 'data/interim/dem30'
        carpeta.mkdir(parents=True, exist_ok=True)
        for nombre, datos in (('elevacion', elevacion), ('pendiente', pendiente)):
            with rasterio.open(carpeta / f'{isla}_{nombre}.tif', 'w', **perfil) as destino:
                destino.write(datos.astype('float32'), 1)


if __name__ == '__main__':
    main()
