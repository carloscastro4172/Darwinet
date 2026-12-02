"""Lectura y validación del registro de la etapa 1b."""
from datetime import datetime
from itertools import product
from math import prod

import numpy as np
import yaml


def cargar(ruta="configs/stage1b.yaml"):
    with open(ruta, encoding="utf-8") as archivo:
        cfg = yaml.safe_load(archivo)
    validar(cfg)
    return cfg


def validar(cfg):
    anios = cfg["anios"]
    campos = ("entrenamiento", "validacion", "prueba_sc_con_esri", "prueba_sc_descriptiva_sin_esri", "aplicacion_sin_metricas")
    conjuntos = [set(anios[campo]) for campo in campos]
    if sum(map(len, conjuntos)) != len(set().union(*conjuntos)):
        raise ValueError("Los años de entrenamiento, validación y prueba deben ser disjuntos")
    if 2021 in anios["entrenamiento"] or 2021 in anios["isabela_adaptacion"]:
        raise ValueError("2021 está excluido de entrenamiento y adaptación")
    for isla in ("sc", "isabela"):
        fracciones = cfg["particiones"][isla]["fracciones"]
        if not np.isclose(sum(fracciones), 1) or any(f < 0 for f in fracciones):
            raise ValueError(f"Las fracciones de {isla} deben sumar 1 y ser no negativas")
    teacher = cfg["teacher"]
    if teacher["corridas"] != len(teacher["nsga2"]["semillas"]) * len(cfg["muestreo"]["semillas_muestra_descubrimiento"]):
        raise ValueError("El número de corridas del teacher no coincide con las semillas")
    for nombre, listas in (("mlp", cfg["mlp"]["rejilla"]), ("knn", {k: cfg["knn"][k] for k in ("k", "pesos")}), ("xgboost", {k: cfg["xgboost"][k] for k in ("profundidad", "tasa_aprendizaje", "arboles")})):
        if cfg[nombre]["configuraciones"] != prod(len(v) for v in listas.values()):
            raise ValueError(f"El número de configuraciones de {nombre} no coincide con su rejilla")
    for campo in ("inicio", "fin"):
        fecha = cfg["composicion"]["temporadas"]["calida"][campo]
        try:
            if not isinstance(fecha, str) or len(fecha) != 5 or datetime.strptime("2000-" + fecha, "%Y-%m-%d").strftime("%m-%d") != fecha:
                raise ValueError
        except ValueError as error:
            raise ValueError(f"Fecha cálida {campo} inválida: {fecha}") from error


def anios_entrenamiento(cfg):
    return cfg["anios"]["entrenamiento"]


def anios_validacion(cfg):
    return cfg["anios"]["validacion"]


def anios_prueba_sc(cfg):
    return cfg["anios"]["prueba_sc_con_esri"] + cfg["anios"]["prueba_sc_descriptiva_sin_esri"]


def rejilla_mlp(cfg):
    rejilla = cfg["mlp"]["rejilla"]
    return [dict(zip(rejilla, valores)) for valores in product(*rejilla.values())]


def rejilla_knn(cfg):
    rejilla = {k: cfg["knn"][k] for k in ("k", "pesos")}
    return [dict(zip(rejilla, valores)) for valores in product(*rejilla.values())]


def rejilla_xgboost(cfg):
    rejilla = {k: cfg["xgboost"][k] for k in ("profundidad", "tasa_aprendizaje", "arboles")}
    return [dict(zip(rejilla, valores)) for valores in product(*rejilla.values())]
