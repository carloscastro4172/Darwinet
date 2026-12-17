"""Viabilidad de tamaños comunes en bloques de entrenamiento de San Cristóbal."""
import json

from affine import Affine
import numpy as np
import rasterio
import yaml

from . import dw_v4
from .dw_cubo import mascara_terrestre


RAIZ = dw_v4.RAIZ
DESTINO = RAIZ / 'results/metrics/v4_tamano/viabilidad.json'


def resumir_viabilidad(*, anio, y9, retenidos, n0, clases, n_semillas):
    """Cruza los filtros ajustados con las identidades de entrada y etiqueta válidas."""
    if n0 <= 0 or n_semillas <= 0:
        raise ValueError('Presupuesto y número de semillas deben ser positivos')
    validas = (y9 >= 0) & (y9 < len(clases))
    cruzados = {filtro: seleccion & validas for filtro, seleccion in retenidos.items()}
    elegibles = {filtro: int(mascara.sum()) for filtro, mascara in cruzados.items()}
    n_comun = min(elegibles.values())
    viable = n_comun > n0
    rejilla = []
    if viable:
        n = n0
        while n < n_comun:
            rejilla.append(n)
            n *= 2
        rejilla.append(n_comun)
    recuentos = {'pool_entradas_validas': validas}
    for filtro, seleccion in retenidos.items():
        recuentos[f'{filtro}_antes_cruce'] = seleccion
        recuentos[f'{filtro}_despues_cruce'] = cruzados[filtro]
    por_anio = []
    for year in np.unique(anio):
        en_anio = anio == year
        por_anio.append({
            'anio': int(year),
            'pool_ajuste': int(en_anio.sum()),
            **{clave: int((en_anio & mascara).sum()) for clave, mascara in recuentos.items()},
        })
    return {
        'n0': n0,
        'n_elegibles': elegibles,
        'n_comun': n_comun,
        'rango_comun_viable': viable,
        'rejilla': rejilla,
        'e3_viable': viable and elegibles['v3'] >= elegibles['alt'],
        'entrenamientos_previstos_si_se_autoriza': (
            n_semillas * (2 * len(rejilla) + int(elegibles['alt'] > n_comun)) if viable else 0
        ),
        'n_pool_ajuste': len(anio),
        'n_pool_entradas_validas': int(validas.sum()),
        'elegibilidad': {
            filtro: {'antes_cruce': int(seleccion.sum()), 'despues_cruce': elegibles[filtro]}
            for filtro, seleccion in retenidos.items()
        },
        'por_anio': por_anio,
        'clases': clases,
        'elegibles_por_clase_limpia': {
            filtro: dict(zip(clases, np.bincount(y9[mascara], minlength=len(clases)).tolist(), strict=True))
            for filtro, mascara in cruzados.items()
        },
    }


def _etiquetas_con_entradas_validas(anio, indices, etapa):
    """Aplica la máscara Landsat y DEM de v3 a las identidades del pool de ajuste."""
    isla = 'san_cristobal'
    minimo = etapa['composicion']['min_observaciones_por_pixel_temporada_anio']
    rutas_temporadas = [RAIZ / f'data/interim/1b/{isla}_{anio}_{t}.tif' for t in ('calida', 'garua')]
    rutas_dem = [RAIZ / f'data/interim/dem30/{isla}_{b}.tif' for b in ('elevacion', 'pendiente')]
    with np.load(RAIZ / f'data/processed/dw_limpio/{isla}_{anio}.npz') as limpio:
        etiquetas = limpio['etiquetas9']
        meta = (etiquetas.shape, Affine(*limpio['transform']), str(limpio['crs']))
    with np.load(RAIZ / f'data/processed/dw_cubo/{isla}_{anio}.npz') as cubo:
        meta_cubo = (cubo['meses_validos'].shape, Affine(*cubo['transform']), str(cubo['crs']))
    if meta_cubo != meta:
        raise ValueError(f'Cubo y etiquetas limpias no alineados en entrenamiento SC {anio}')
    tierra = mascara_terrestre(RAIZ / etapa['islas']['aoi'][isla], *meta)
    validas = tierra.ravel()[indices]
    for ruta in rutas_temporadas + rutas_dem:
        with rasterio.open(ruta) as fuente:
            if (fuente.shape, fuente.transform, str(fuente.crs)) != meta:
                raise ValueError(f'Entrada de entrenamiento no alineada: {ruta}')
            if ruta in rutas_temporadas:
                bandas = fuente.read(list(range(1, 8)), masked=True).astype('float32').filled(np.nan)
                valores = bandas.reshape(len(bandas), -1)[:, indices]
                validas &= np.isfinite(valores[:6]).all(axis=0) & (valores[6] >= minimo)
            else:
                valores = fuente.read(1, masked=True).astype('float32').filled(np.nan).ravel()[indices]
                validas &= np.isfinite(valores)
    return np.where(validas, etiquetas.ravel()[indices], -1)


def calcular_viabilidad():
    """Cuenta elegibles con los filtros congelados y sin tope anual."""
    dw_v4.verificar_preregistro()
    etapa = dw_v4._etapa()
    anios = etapa['anios']['entrenamiento']
    if not anios or len(set(anios)) != len(anios) or 2021 in anios:
        raise ValueError('Años de entrenamiento inválidos')
    cfg = dw_v4._config()
    destilacion = yaml.safe_load((RAIZ / 'configs/dw_destilacion.yaml').read_text())
    if cfg['tau'] != destilacion['tau_principal']:
        raise ValueError('Los dos filtros deben compartir la misma cobertura mínima')
    carpeta_v4 = RAIZ / 'results/metrics/v4'
    seleccion = json.loads((carpeta_v4 / 'seleccion.json').read_text())
    fuentes = {
        'codigo': RAIZ / 'src/galapagos_fewshot/dw_v4.py',
        'preregistro': carpeta_v4 / 'preregistro.json',
        'rejilla': carpeta_v4 / 'seleccion_rejilla.csv',
    }
    for nombre, ruta in fuentes.items():
        if dw_v4._hash(ruta) != seleccion[f'sha256_{nombre}']:
            raise ValueError(f'Selección de 19B alterada: {nombre}')
    filtro_alt = seleccion['q*']
    presupuesto = json.loads((RAIZ / cfg['presupuesto_fuente']).read_text())

    pool = dw_v4._pool_umbral()
    cortes_v3 = dw_v4.umbrales_por_clase(anios, destilacion['cuantil'], 'v3')
    identidades_alt, _ = dw_v4._seleccion_pool(filtro_alt)
    claves = (pool['anio'].astype(np.int64) << 32) | pool['indice']
    retenidos = {
        'v3': dw_v4.retenido_por_umbral(pool['H'], pool['n'], pool['moda'], True, cortes_v3),
        'alt': np.isin(claves, identidades_alt),
    }
    y9 = np.full(len(claves), -1, dtype=int)
    for anio in anios:
        en_anio = pool['anio'] == anio
        y9[en_anio] = _etiquetas_con_entradas_validas(anio, pool['indice'][en_anio], etapa)
    resultado = resumir_viabilidad(
        anio=pool['anio'], y9=y9, retenidos=retenidos,
        n0=presupuesto['muestras_entrenamiento'], clases=etapa['dw_mensual']['clases'],
        n_semillas=len(cfg['semillas_modelo']),
    )
    return {
        **resultado,
        'cuantil_v3': destilacion['cuantil'],
        'filtro_alt': filtro_alt,
        'semilla_desempate_alt': cfg['semilla_muestra'],
        'tau': cfg['tau'],
        'semillas_modelo': cfg['semillas_modelo'],
        'presupuesto_fuente': cfg['presupuesto_fuente'],
    }


def main():
    if DESTINO.exists():
        raise FileExistsError(DESTINO)
    resultado = calcular_viabilidad()
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    with DESTINO.open('x', encoding='utf-8') as salida:
        json.dump(resultado, salida, ensure_ascii=False, indent=2)
        salida.write('\n')


if __name__ == '__main__':
    main()
