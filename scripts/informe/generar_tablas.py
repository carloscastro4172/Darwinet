"""Genera fragmentos LaTeX a partir de resultados existentes."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


ENTRADAS = (
    'results/metrics/entrenamiento_landsat_dw.json',
    'results/metrics/evaluacion_landsat_dw.json',
    'results/dw_piloto_completo/resultados.csv',
    'results/olmoearth_piloto/resultados.csv',
)
ESCENARIOS = {
    'san_cristobal_prueba_2024': 'San Cristóbal 2024',
    'isabela_evaluacion_2024': 'Isabela 2024',
}
MODELOS = {'mlp': 'MLP', 'knn': 'KNN', 'xgboost': 'XGBoost'}
CLASES = {1: 'Suelo/roca', 2: 'Vegetación', 3: 'Agua'}


def formato_numero(valor):
    return f'{valor:.3f}'


def porcentaje(valor):
    return f'{100 * valor:.1f}\\%'


def formato_intervalo(valor, intervalo):
    return f'{formato_numero(valor)} [{formato_numero(intervalo[0])}, {formato_numero(intervalo[1])}]'


def formato_recall(valor, intervalo):
    return 'no estimable' if intervalo == [0, 1] else formato_intervalo(valor, intervalo)


def tabla(cabeceras, filas):
    lineas = [r'\begin{tabular}{' + 'l' * len(cabeceras) + '}', r'\toprule',
              ' & '.join(cabeceras) + r' \\', r'\midrule']
    lineas.extend(' & '.join(map(str, fila)) + r' \\' for fila in filas)
    return '\n'.join(lineas + [r'\bottomrule', r'\end{tabular}', ''])


def tablas(entrenamiento, evaluacion, dw, olmo):
    validacion = []
    for modelo, nombre in MODELOS.items():
        seleccion = entrenamiento['modelos'][modelo]['seleccion']
        parametros = ', '.join(f'{k.replace("_", " ")}: {v}' for k, v in seleccion['parametros'].items())
        validacion.append((nombre, parametros, *(formato_numero(seleccion[k]) for k in ('f1_macro', 'kappa', 'log_loss'))))

    evaluaciones, recalls = [], []
    for clave, nombre in ESCENARIOS.items():
        escenario = evaluacion['escenarios'][clave]
        for modelo, datos in list(escenario['modelos'].items()) + [('linea_base', escenario['linea_base'])]:
            etiqueta = MODELOS.get(modelo, 'Línea base')
            intervalos = datos['intervalos_95']
            evaluaciones.append((nombre, etiqueta, *(formato_intervalo(datos[k], intervalos[k]) for k in ('f1_macro', 'kappa'))))
            if modelo in ('mlp', 'xgboost'):
                limites = intervalos['recall_por_clase']
                for i, clase in enumerate(evaluacion['clases']):
                    recalls.append((nombre, etiqueta, CLASES[clase], formato_recall(datos['recall_por_clase'][i], [limites[0][i], limites[1][i]])))

    agrupado = defaultdict(lambda: defaultdict(int))
    for fila in dw:
        for campo in ('suelo_roca', 'vegetacion', 'agua', 'sin_dato', 'pixeles_aoi'):
            agrupado[float(fila['umbral'])][campo] += int(fila[campo])
    cobertura = [(f'{umbral:.1f}', *(porcentaje(c[f] / c['pixeles_aoi']) for f in ('suelo_roca', 'vegetacion', 'agua', 'sin_dato'))) for umbral, c in sorted(agrupado.items())]

    temporadas = defaultdict(list)
    for fila in olmo:
        temporadas[fila['temporada']].append(fila)
    resumen = []
    for temporada, filas in sorted(temporadas.items()):
        bloques = {(f['bloque_x'], f['bloque_y']): float(f['tiempo_bloque_s']) for f in filas}
        resoluciones = ', '.join(sorted({f['resolucion_m'] for f in filas}, key=float))
        tamanos = ', '.join(sorted({f"{f['salida_alto']} x {f['salida_ancho']}" for f in filas}))
        resumen.append((temporada, porcentaje(mean(float(f['cobertura']) for f in filas)), resoluciones, tamanos,
                        f'{mean(bloques.values()):.1f}', f"{max(int(f['memoria_gpu_pico_bytes']) for f in filas) / 1048576:.1f}"))

    sc = evaluacion['escenarios']['san_cristobal_prueba_2024']
    isa = evaluacion['escenarios']['isabela_evaluacion_2024']
    comandos = {'MLPfUnoSC': formato_numero(sc['modelos']['mlp']['f1_macro']),
                'MLPfUnoIsabela': formato_numero(isa['modelos']['mlp']['f1_macro']),
                'FraccionRetenidaSC': porcentaje(sc['fraccion_retenida']),
                'FraccionRetenidaIsabela': porcentaje(isa['fraccion_retenida']),
                'NumBloquesPrueba': str(sc['n_bloques']), 'NumBloquesIsabela': str(isa['n_bloques']),
                'NumPixelesPrueba': str(sc['n_pixeles']), 'NumPixelesIsabela': str(isa['n_pixeles'])}
    return {
        'tabla_validacion.tex': tabla(('Modelo', 'Configuración', 'F1 macro', 'Kappa', 'Log-loss'), validacion),
        'tabla_evaluacion.tex': tabla(('Escenario', 'Modelo', 'F1 macro (IC 95\\%)', 'Kappa (IC 95\\%)'), evaluaciones),
        'tabla_recall.tex': tabla(('Escenario', 'Modelo', 'Clase', 'Recall (IC 95\\%)'), recalls),
        'tabla_cobertura_dw.tex': tabla(('Umbral', 'Suelo/roca', 'Vegetación', 'Agua', 'Sin dato'), cobertura),
        'tabla_olmoearth.tex': tabla(('Temporada', 'Cobertura media', 'Resolución (m)', 'Salida (px)', 'Tiempo/bloque (s)', 'Memoria pico (MiB)'), resumen),
        'cifras.tex': ''.join(f'\\newcommand{{\\{k}}}{{{v}}}\n' for k, v in comandos.items()),
    }


def main(raiz=None):
    raiz = Path(raiz) if raiz is not None else Path(__file__).resolve().parents[2]
    rutas = [raiz / entrada for entrada in ENTRADAS]
    for ruta in rutas:
        if not ruta.is_file():
            raise FileNotFoundError(f'Falta archivo de entrada: {ruta}')
    with rutas[0].open(encoding='utf-8') as archivo:
        entrenamiento = json.load(archivo)
    with rutas[1].open(encoding='utf-8') as archivo:
        evaluacion = json.load(archivo)
    with rutas[2].open(encoding='utf-8', newline='') as archivo:
        dw = list(csv.DictReader(archivo))
    with rutas[3].open(encoding='utf-8', newline='') as archivo:
        olmo = list(csv.DictReader(archivo))
    fragmentos = tablas(entrenamiento, evaluacion, dw, olmo)
    destino = raiz / 'paper/generated'
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, contenido in fragmentos.items():
        (destino / nombre).write_text(contenido, encoding='utf-8')


if __name__ == '__main__':
    main()
