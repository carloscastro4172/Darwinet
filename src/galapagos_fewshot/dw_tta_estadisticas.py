"""Estadísticos de entrada de origen para recalibración de transferencia."""
import hashlib
import json
import yaml

from .dw_cubo import RAIZ
from .dw_datos import cargar_isla
from .mlp import Standardizer


def huella_origen():
    normalizador = RAIZ / 'results/models/dw_standardizer.json'
    metricas = RAIZ / 'results/metrics/dw_student_limpio_sce_0.json'
    h = hashlib.sha256(normalizador.read_bytes())
    h.update(json.loads(metricas.read_text())['hash'].encode())
    return h.hexdigest()


def main():
    etapa = yaml.safe_load((RAIZ / 'configs/stage1b.yaml').read_text())
    normalizador = Standardizer.from_json(RAIZ / 'results/models/dw_standardizer.json')
    datos = cargar_isla('san_cristobal', etapa['anios']['entrenamiento'], 'entrenamiento', normalizador,
                        maximo_por_anio=etapa['muestreo']['px_entrenamiento_por_anio'])
    ruta = RAIZ / 'results/models/dw_tta_origen.json'
    estadisticas = Standardizer.fit(datos['x'])
    ruta.write_text(json.dumps({'mean': estadisticas.mean.tolist(), 'std': estadisticas.std.tolist(),
                                'hash_origen': huella_origen()}, indent=2) + '\n')
    print(ruta)


if __name__ == '__main__':
    main()
