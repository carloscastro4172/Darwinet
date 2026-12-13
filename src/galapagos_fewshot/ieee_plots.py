"""Estilo y guardado común de figuras IEEE."""
from pathlib import Path
import matplotlib.pyplot as plt

ANCHO_1COL = 3.5
ANCHO_2COL = 7.16
FIGURAS = Path(__file__).resolve().parents[2] / 'results/figures'


def usar_estilo_ieee():
    try:
        import scienceplots  # noqa: F401
    except ImportError as error:
        raise ImportError('Se necesita scienceplots para el estilo IEEE.') from error
    plt.style.use(['science', 'ieee', 'no-latex'])


def guardar(fig, nombre):
    FIGURAS.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        fig.savefig(FIGURAS / f'{nombre}.{extension}', dpi=300, bbox_inches='tight')
