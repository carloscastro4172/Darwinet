"""Lectura y visualización de los resultados disponibles de la etapa 1."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def load_stage1():
    root = Path(__file__).resolve().parents[2] / "results" / "stage1_sc"
    loaded = {}
    for key, name in (("metrics", "metrics.json"),
                      ("evaluations", "nsga2_evaluations.csv"),
                      ("audit", "audit_per_cluster.csv")):
        path = root / name
        if not path.exists():
            print(f"Aviso: no existe {path}.")
            loaded[key] = None
            continue
        with path.open(encoding="utf-8", newline="") as file:
            loaded[key] = json.load(file) if key == "metrics" else list(csv.DictReader(file))
    print("Aviso: run_stage1.py no guarda un mapa espacial de identificadores de clúster.")
    return loaded


def plot_pareto(rows):
    fig, ax = plt.subplots()
    feasible = [r for r in rows if str(r["feasible"]).lower() == "true"]
    front = sorted((r for r in feasible if str(r["pareto"]).lower() == "true"),
                   key=lambda r: float(r["noise"]))
    chosen = [r for r in feasible if str(r["chosen"]).lower() == "true"]
    if feasible:
        ax.scatter([float(r["noise"]) for r in feasible],
                   [float(r["dbcv_rel"]) for r in feasible], label="Evaluaciones", color="0.7")
    if front:
        ax.plot([float(r["noise"]) for r in front],
                [float(r["dbcv_rel"]) for r in front], "o-", label="Frente de Pareto")
    if chosen:
        ax.scatter([float(r["noise"]) for r in chosen],
                   [float(r["dbcv_rel"]) for r in chosen], marker="*", s=100,
                   color="tab:red", label="Rodilla", zorder=3)
    ax.set(xlabel="Fracción de ruido", ylabel="DBCV relativo")
    if feasible:
        ax.legend()
    fig.tight_layout()
    return fig


def plot_clusters(labels):
    fig, ax = plt.subplots()
    image = ax.imshow(labels, interpolation="nearest")
    ax.set_title("Identificadores de clúster")
    fig.colorbar(image, ax=ax, label="Clúster")
    fig.tight_layout()
    return fig


def plot_cluster_counts(rows):
    fig, ax = plt.subplots()
    ax.bar([str(r["cluster"]) for r in rows], [int(r["n"]) for r in rows])
    ax.set(xlabel="Clúster", ylabel="Píxeles de entrenamiento", title="Conteo por clúster")
    fig.tight_layout()
    return fig
