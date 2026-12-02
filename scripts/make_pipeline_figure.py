"""Genera la figura del pipeline del paper (EN y ES) como HTML con SVG inline.

Tipo: Steps de diagram-design (riel ordenado de fases), adaptado a una columna IEEE:
lienzo de 624 px (6,5 in a 96 dpi), tipografía serif tipo Times, escala de grises con un
único acento (fase focal) y un panel suave detrás de la fase focal.

Iconos: Tabler Icons (MIT, https://github.com/tabler/tabler-icons), trazos copiados de
scripts/vendor/icons/tabler del repositorio diagram-design (cathrynlavery/diagram-design, MIT).

Un solo generador garantiza que ambas versiones tengan la misma geometría.
Exportar el PDF con Chromium headless (ver paper/figures).
"""
from pathlib import Path
from xml.sax.saxutils import escape

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = RAIZ / 'paper' / 'figures'

ANCHO, ALTO = 624, 192          # 6,5 in de ancho en 96 dpi
MARGEN_X, ANCHO_FASE = 32, 112  # 5 fases x 112 px centradas
Y_RIEL = 72                     # centro de los medallones
RADIO = 22
FOCAL = 3                       # índice de la fase focal (Transferencia)

TINTA, GRIS, TENUE = '#000000', '#333333', '#555555'
ACENTO, ACENTO_SUAVE, PANEL = '#0b5394', '#d6e4f0', '#f1f5f9'
RIEL = '#9a9a9a'
FUENTE = "'Times New Roman', 'Nimbus Roman', 'Liberation Serif', Times, serif"

# Trazos Tabler (viewBox 24x24, trazo 2), copiados tal cual.
ICONOS = {
    'world': [
        'M3 12a9 9 0 1 0 18 0a9 9 0 0 0 -18 0',
        'M3.6 9h16.8', 'M3.6 15h16.8',
        'M11.5 3a17 17 0 0 0 0 18', 'M12.5 3a17 17 0 0 1 0 18',
    ],
    'topology': [
        'M8 18a2 2 0 1 0 -4 0a2 2 0 0 0 4 0', 'M20 6a2 2 0 1 0 -4 0a2 2 0 0 0 4 0',
        'M8 6a2 2 0 1 0 -4 0a2 2 0 0 0 4 0', 'M20 18a2 2 0 1 0 -4 0a2 2 0 0 0 4 0',
        'M14 12a2 2 0 1 0 -4 0a2 2 0 0 0 4 0',
        'M7.5 7.5l3 3', 'M7.5 16.5l3 -3', 'M13.5 13.5l3 3', 'M16.5 7.5l-3 3',
    ],
    'cube': [
        'M21 16.008v-8.018a1.98 1.98 0 0 0 -1 -1.717l-7 -4.008a2.016 2.016 0 0 0 -2 0l-7 4.008c-.619 .355 -1 1.01 -1 1.718v8.018c0 .709 .381 1.363 1 1.717l7 4.008a2.016 2.016 0 0 0 2 0l7 -4.008c.619 -.355 1 -1.01 1 -1.718',
        'M12 22v-10', 'M12 12l8.73 -5.04', 'M3.27 6.96l8.73 5.04',
    ],
    'arrows': [
        'M21 17h-8l-3.5 -5h-6.5', 'M21 7h-8l-3.495 5',
        'M18 10l3 -3l-3 -3', 'M18 20l3 -3l-3 -3',
    ],
    'chart': ['M4 19l16 0', 'M4 15l4 -6l4 2l4 -5l4 4'],
}
ICONO_POR_FASE = ['world', 'topology', 'cube', 'arrows', 'chart']

FASES = {
    'en': {
        'titulo': 'Darwinet pipeline',
        'descripcion': 'Five stages from data to cost-benefit. Phase 04 (transfer to Isabela) is the focal phase.',
        'fases': [
            ('01', 'Data', ['Landsat, Sentinel-2;', 'WorldCover + Esri'], '→ scenes, labels'),
            ('02', 'Discovery', ['NSGA-II tunes', 'HDBSCAN (bands only)'], '→ clusters (origin)'),
            ('03', 'Distillation', ['DVI/MSI audit;', 'MLP on soft labels'], '→ compact MLP'),
            ('04', 'Transfer', ['Zero- and few-shot', 'to Isabela, S2 check'], '→ F1 macro, Kappa'),
            ('05', 'Cost', ['Accuracy against', 'parameters and time'], '→ cost-benefit table'),
        ],
    },
    'es': {
        'titulo': 'Pipeline de Darwinet',
        'descripcion': 'Cinco etapas desde los datos hasta el costo-beneficio. La fase 04 (transferencia a Isabela) es la focal.',
        'fases': [
            ('01', 'Datos', ['Landsat, Sentinel-2;', 'WorldCover y Esri'], '→ escenas, etiquetas'),
            ('02', 'Descubrimiento', ['NSGA-II ajusta', 'HDBSCAN (solo bandas)'], '→ grupos (origen)'),
            ('03', 'Destilación', ['Auditoría DVI/MSI', 'MLP, etiquetas suaves'], '→ MLP compacto'),
            ('04', 'Transferencia', ['Cero y pocas muestras', 'a Isabela; chequeo S2'], '→ F1 macro, Kappa'),
            ('05', 'Costo', ['Precisión frente a', 'parámetros y tiempo'], '→ tabla costo-beneficio'),
        ],
    },
}


def icono(nombre, cx, cy, color):
    """Icono Tabler de 24 px centrado en (cx, cy)."""
    trazos = ''.join(f'<path d="{d}"/>' for d in ICONOS[nombre])
    return (f'<g transform="translate({cx - 12} {cy - 12})" fill="none" stroke="{color}" '
            f'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">{trazos}</g>')


def figura(idioma):
    datos = FASES[idioma]
    fondo, medallones, textos = [], [], []
    centros = [MARGEN_X + i * ANCHO_FASE + ANCHO_FASE / 2 for i in range(len(datos['fases']))]

    # Panel suave detrás de la fase focal.
    xf = MARGEN_X + FOCAL * ANCHO_FASE + 4
    fondo.append(f'<rect x="{xf}" y="8" width="{ANCHO_FASE - 8}" height="178" rx="6" fill="{PANEL}"/>')
    # Riel que une los medallones.
    fondo.append(f'<line x1="{centros[0]}" y1="{Y_RIEL}" x2="{centros[-1]}" y2="{Y_RIEL}" stroke="{RIEL}" stroke-width="1"/>')

    for i, (numero, titulo, descripcion, salida) in enumerate(datos['fases']):
        cx = centros[i]
        focal = i == FOCAL
        color_trazo = ACENTO if focal else TINTA
        color_num = ACENTO if focal else TENUE
        medallones.append(f'<circle cx="{cx}" cy="{Y_RIEL}" r="{RADIO}" fill="{"#ffffff"}" '
                          f'stroke="{color_trazo}" stroke-width="{1.5 if focal else 1}"/>')
        medallones.append(icono(ICONO_POR_FASE[i], cx, Y_RIEL, color_trazo))
        textos.append(f'<text x="{cx}" y="30" text-anchor="middle" font-size="11" font-weight="700" fill="{color_num}">{numero}</text>')
        color_titulo = ACENTO if focal else TINTA
        textos.append(f'<text x="{cx}" y="116" text-anchor="middle" font-size="13" font-weight="700" fill="{color_titulo}">{escape(titulo)}</text>')
        for k, linea in enumerate(descripcion):
            textos.append(f'<text x="{cx}" y="{136 + 14 * k}" text-anchor="middle" font-size="10.5" fill="{GRIS}">{escape(linea)}</text>')
        textos.append(f'<line x1="{cx - 40}" y1="162" x2="{cx + 40}" y2="162" stroke="#bdbdbd" stroke-width="0.75"/>')
        textos.append(f'<text x="{cx}" y="178" text-anchor="middle" font-size="10.5" font-style="italic" fill="{TENUE}">{escape(salida)}</text>')

    cuerpo = '\n    '.join(fondo + medallones + textos)
    return f'''<svg viewBox="0 0 {ANCHO} {ALTO}" width="{ANCHO}" height="{ALTO}" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="pipeline-{idioma}-title pipeline-{idioma}-desc" font-family="{FUENTE}">
    <title id="pipeline-{idioma}-title">{escape(datos['titulo'])}</title>
    <desc id="pipeline-{idioma}-desc">{escape(datos['descripcion'])}</desc>
    <rect width="{ANCHO}" height="{ALTO}" fill="#ffffff"/>
    {cuerpo}
  </svg>'''


def pagina(idioma):
    datos = FASES[idioma]
    alto_in = ALTO / 96
    return f'''<!doctype html>
<html lang="{idioma}">
<head>
<meta charset="utf-8">
<title>{escape(datos['titulo'])}</title>
<style>
  @page {{ size: 6.5in {alto_in:.3f}in; margin: 0; }}
  html, body {{ margin: 0; padding: 0; background: #ffffff; }}
  svg {{ display: block; width: 6.5in; height: {alto_in:.3f}in; }}
</style>
</head>
<body>
  {figura(idioma)}
</body>
</html>
'''


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    for idioma in FASES:
        destino = SALIDA / f'pipeline_{idioma}.html'
        destino.write_text(pagina(idioma), encoding='utf-8')
        print(destino)


if __name__ == '__main__':
    main()
