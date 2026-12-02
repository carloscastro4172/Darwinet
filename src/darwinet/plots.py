"""Gráficas compartidas de la etapa de referencias."""
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np


def graficar_referencias(reducido, wc, esri, mascara, metricas, ruta):
    figura, ejes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    ejes[0].imshow(reducido, cmap=ListedColormap(['lightgray', 'saddlebrown', 'forestgreen', 'royalblue']), vmin=0, vmax=3)
    ejes[0].set_title('Referencia a 30 m: suelo, vegetación y agua')
    comparables = mascara & (wc != 0) & (esri != 0)
    acuerdo = np.where(comparables, np.where(wc == esri, 2, 1), 0)
    ejes[1].imshow(acuerdo, cmap=ListedColormap(['lightgray', 'firebrick', 'forestgreen']), vmin=0, vmax=2)
    ejes[1].set_title('Acuerdo a 10 m: gris sin dato, rojo desacuerdo')
    nombres = list(metricas['antes_10m'])
    x = np.arange(len(nombres))
    ejes[2].bar(x - .2, [metricas['antes_10m'][n] for n in nombres], .4, label='10 m')
    ejes[2].bar(x + .2, [metricas['despues_30m'][n] for n in nombres], .4, label='30 m')
    ejes[2].set_xticks(x, nombres, rotation=20)
    ejes[2].set_ylabel('Píxeles')
    ejes[2].legend()
    for eje in ejes[:2]:
        eje.set_axis_off()
    figura.savefig(ruta, dpi=150)
    plt.close(figura)
