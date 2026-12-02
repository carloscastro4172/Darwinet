"""Preparación reproducible de particiones y hashes del registro 1b."""
import csv
import hashlib
import json
import logging
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from shapely.geometry import box, shape
from shapely.ops import transform as transformar, unary_union

from . import stage1b_config
from .data import coastal_zone, load_scene, valid_mask
from .split import _block_uniform, block_indices

logger = logging.getLogger(__name__)


def bloques_sc(particion, valido, transform, bloque_m, semilla, fracciones, grupos):
    bx, by = block_indices(particion.shape, transform, bloque_m)
    coords = np.column_stack((bx[valido], by[valido]))
    bloques, inverso, conteos = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    cortes = np.cumsum(fracciones)
    asignados = np.array([min(np.searchsorted(cortes, _block_uniform(x, y, semilla), side="right"), len(grupos) - 1) for x, y in bloques], dtype=int)
    discrepantes = np.unique(inverso[particion[valido] != asignados[inverso]])
    if discrepantes.size:
        raise ValueError(f"Partición de San Cristóbal discrepante en {discrepantes.size} bloques")
    return [dict(bloque_x=int(x), bloque_y=int(y), grupo=grupos[g], pixeles_validos=int(n)) for (x, y), g, n in zip(bloques, asignados, conteos)]


def bloques_isabela(aoi, bloque_m, semilla, fracciones, grupos, minimo):
    xmin, ymin, xmax, ymax = aoi.bounds
    cortes = np.cumsum(fracciones)
    filas = []
    tocan = 0
    for bx in range(math.floor(xmin / bloque_m), math.floor(xmax / bloque_m) + 1):
        for by in range(math.floor(ymin / bloque_m), math.floor(ymax / bloque_m) + 1):
            bloque = box(bx * bloque_m, by * bloque_m, (bx + 1) * bloque_m, (by + 1) * bloque_m)
            fraccion = aoi.intersection(bloque).area / bloque.area
            if fraccion <= 0:
                continue
            tocan += 1
            if fraccion >= minimo:
                indice = min(np.searchsorted(cortes, _block_uniform(bx, by, semilla), side="right"), len(grupos) - 1)
                filas.append(dict(bloque_x=bx, bloque_y=by, fraccion_en_aoi=fraccion, grupo=grupos[indice]))
    return filas, tocan


def _aoi_proyectada(ruta, crs):
    with open(ruta, encoding="utf-8") as archivo:
        geojson = json.load(archivo)
    if geojson["type"] == "FeatureCollection":
        geometrias = [shape(feature["geometry"]) for feature in geojson["features"]]
    elif geojson["type"] == "Feature":
        geometrias = [shape(geojson["geometry"])]
    else:
        raise ValueError(f"{ruta}: se esperaba Feature o FeatureCollection, no {geojson['type']}")
    geometria = unary_union(geometrias)
    return transformar(Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform, geometria)


def _escribir_csv(ruta, filas, columnas):
    with open(ruta, "w", newline="", encoding="utf-8") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=columnas)
        escritor.writeheader()
        escritor.writerows(filas)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    cfg = stage1b_config.cargar()
    particiones = cfg["particiones"]
    sc = particiones["sc"]
    isabela = particiones["isabela"]
    escena = load_scene(sc["escena_stage1"])
    zona = coastal_zone(escena.land, escena.res, particiones["zona_costera_m"]) & valid_mask(escena)
    with rasterio.open(sc["referencia_stage1"]) as src:
        if src.count != 1:
            raise ValueError("La partición de San Cristóbal debe tener una banda")
        if src.shape != zona.shape:
            raise ValueError(f"La partición {src.shape} no coincide con la escena {zona.shape}")
        datos = src.read(1)
        filas_sc = bloques_sc(datos, zona, src.transform, particiones["bloque_m"], particiones["semilla"], sc["fracciones"], sc["grupos"])
    conteo_sc = Counter(fila["grupo"] for fila in filas_sc)
    with open("results/stage1b_mediciones/M5_bloques_sc.csv", encoding="utf-8", newline="") as archivo:
        esperado_sc = {fila["particion"]: int(fila["bloques"]) for fila in csv.DictReader(archivo) if int(fila["bloque_m"]) == particiones["bloque_m"]}
    logger.info("San Cristóbal: %s; referencia: %s", dict(conteo_sc), esperado_sc)
    if any(conteo_sc[grupo] != esperado_sc.get(grupo) for grupo in sc["grupos"]):
        raise ValueError(f"Conteos SC diferentes: observados {dict(conteo_sc)}, esperados {esperado_sc}")
    aoi = _aoi_proyectada(cfg["islas"]["aoi"]["isabela"], cfg["islas"]["crs"]["isabela"])
    area = aoi.area / 1_000_000
    area_esperada = cfg["islas"]["area_aoi_km2_medida"]["isabela"]
    logger.info("Área Isabela: %.3f km²; referencia: %.3f km²", area, area_esperada)
    if abs(area - area_esperada) > 0.5:
        raise ValueError(f"Área de Isabela {area:.3f} km² fuera de tolerancia respecto a {area_esperada}")
    filas_isabela, tocan = bloques_isabela(aoi, particiones["bloque_m"], particiones["semilla"], isabela["fracciones"], isabela["grupos"], isabela["min_fraccion_area_en_aoi"])
    grupos = Counter(fila["grupo"] for fila in filas_isabela)
    medido = {"tocan_aoi": tocan, "con_50_pct_tierra": len(filas_isabela), **{g: grupos[g] for g in isabela["grupos"]}}
    previo = isabela["referencia_conteo_previo"]
    diferencias = {clave: medido[clave] - previo[clave] for clave in previo}
    logger.info("Isabela: %s; referencia: %s; diferencias: %s", medido, previo, diferencias)
    rutas = particiones["archivos_congelados"]
    salida_hashes = Path(rutas["sc"]).parent / "hashes.json"
    existentes = [str(ruta) for ruta in [*map(Path, rutas.values()), salida_hashes] if ruta.exists()]
    if existentes:
        raise FileExistsError(f"El registro ya contiene archivos congelados: {existentes}")
    for ruta in rutas.values():
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    _escribir_csv(rutas["sc"], filas_sc, ["bloque_x", "bloque_y", "grupo", "pixeles_validos"])
    _escribir_csv(rutas["isabela"], filas_isabela, ["bloque_x", "bloque_y", "fraccion_en_aoi", "grupo"])
    archivos = [cfg["registro"]["documento"], "configs/stage1b.yaml", rutas["sc"], rutas["isabela"], cfg["islas"]["aoi"]["san_cristobal"], cfg["islas"]["aoi"]["isabela"], sc["referencia_stage1"], sc["escena_stage1"], "docs/literatura/1b-referencias-metodos.md"]
    hashes = {"fecha_generacion": datetime.now(timezone.utc).isoformat(), "archivos": {}}
    for nombre in archivos:
        contenido = Path(nombre).read_bytes()
        hashes["archivos"][nombre] = {"nombre": nombre, "bytes": len(contenido), "sha256": hashlib.sha256(contenido).hexdigest()}
    with open(salida_hashes, "w", encoding="utf-8") as archivo:
        json.dump(hashes, archivo, indent=2, ensure_ascii=False)
        archivo.write("\n")


if __name__ == "__main__":
    main()
