"""Comparación reproducible de las métricas conservadas v1 y los resultados v2."""
import csv
import json
import numpy as np

from .dw_cubo import RAIZ


def main():
    carpeta = RAIZ / 'results/metrics'
    escenarios = ('dw_crudo', 'crudo_ce', 'limpio_ce', 'limpio_sce', 'xgboost', 'tta',
                  'few_shot_10', 'few_shot_20', 'few_shot_50', 'few_shot_100')
    filas, diagnostico = [], {}
    for isla in ('isabela', 'fernandina'):
        diagnostico[isla] = {}
        for escenario in escenarios:
            semillas = [None] if escenario == 'dw_crudo' else range(5)
            versiones = {}
            for version, base in (('v1', carpeta / 'v1'), ('v2', carpeta)):
                archivos = [base / f'dw_transferencia_{isla}_{escenario}{"" if s is None else "_" + str(s)}.json' for s in semillas]
                datos = [json.loads(p.read_text()) for p in archivos]
                versiones[version] = datos
                filas.append({'isla': isla, 'metodo': escenario, 'version': version,
                              'semillas': len(datos), 'f1_macro_medio': float(np.mean([d['f1_macro'] for d in datos])),
                              'pixeles_comunes': datos[0]['pixeles_comunes']})
            if any(a['pixeles_comunes'] != b['pixeles_comunes'] for a, b in zip(versiones['v1'], versiones['v2'])):
                raise ValueError(f'Distinto número de píxeles en {isla} {escenario}')
            if escenario in ('limpio_sce', 'tta', 'few_shot_10', 'few_shot_20', 'few_shot_50', 'few_shot_100'):
                diagnostico[isla][escenario] = {}
                for version, datos in versiones.items():
                    registros = []
                    for dato in datos:
                        matriz = np.array(dato['matriz_confusion'])
                        fraccion = matriz.sum(axis=0) / matriz.sum()
                        registros.append({'fraccion_predicha': fraccion.tolist(),
                                          'muestras_por_clase': dato.get('muestras_por_clase')})
                    diagnostico[isla][escenario][version] = registros
        diagnostico[isla]['tent'] = {'reinicio_por_lote': False, 'parametros_entrenables': 'LayerNorm afín',
                                     'etiquetas_adaptacion_usadas': False}
    ruta = carpeta / 'dw_comparacion_v1_v2.csv'
    with ruta.open('w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=['isla', 'metodo', 'version', 'semillas', 'f1_macro_medio', 'pixeles_comunes'])
        escritor.writeheader(); escritor.writerows(filas)
    entrenamientos = [json.loads((carpeta / f'dw_student_limpio_sce_{s}.json').read_text()) for s in range(5)]
    diagnostico['entrenamiento_sce_v2'] = [dict(semilla=s, epocas=len(d['validacion']), mejor_epoca=d['mejor_epoca'],
                                                 mejor_f1_validacion=d['mejor_f1_validacion'],
                                                 conteos_clase=d['conteos_clase'], pesos_clase=d['pesos_clase'])
                                           for s, d in enumerate(entrenamientos)]
    (carpeta / 'dw_diagnostico_v2.json').write_text(json.dumps(diagnostico, indent=2, ensure_ascii=False) + '\n')
    print(ruta)


if __name__ == '__main__':
    main()
