"""Diagnóstico de reproducibilidad de la PCA de crear_muestra (solo lectura del pipeline).

No modifica src/, configs/ ni resultados del teacher. Escribe en results/dv10_diagnostico_pca/.
"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[v] = '1'

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, 'src')
threadpool_limits(1)
from galapagos_fewshot import muestra_1b as m  # noqa: E402
from galapagos_fewshot.stage1b_config import cargar  # noqa: E402

SALIDA = Path('results/dv10_diagnostico_pca')
FIGURA = Path('results/figures/dv10_diagnostico_pca.png')
SALIDA.mkdir(parents=True, exist_ok=True)
FIGURA.parent.mkdir(parents=True, exist_ok=True)

CAP = {}


class ScalerCapturado(StandardScaler):
    """Registra la matriz X exacta que recibe crear_muestra."""

    def fit(self, X, y=None):
        CAP['X'] = np.array(X, copy=True)
        return super().fit(X, y)


m.StandardScaler = ScalerCapturado

cfg = cargar()
Z_ref, meta, scaler_ref, pca_ref = m.crear_muestra(cfg)
X32 = CAP['X']
print('X dtype', X32.dtype, X32.shape, '| Z_ref dtype', Z_ref.dtype, Z_ref.shape, flush=True)

# Paso de lectura: los compuestos guardan enteros ×10000. Recuperar el valor exacto.
enteros = np.rint(X32.astype(np.float64) * 10000)
residuo_lectura = np.abs(X32.astype(np.float64) - enteros / 10000)
print('residuo máximo de la lectura float32 frente al entero/10000:', residuo_lectura.max(), flush=True)
X64 = enteros / 10000  # float64 exacto
assert np.array_equal(X64.astype(np.float32), X32), 'la recuperación del entero no es exacta'


def estadisticas(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    return {
        'max': float(d.max()), 'media': float(d.mean()),
        'p95': float(np.percentile(d, 95)), 'p99': float(np.percentile(d, 99)),
        'max_relativo': float(d.max() / np.abs(a).max()),
    }


def rmse_por_componente(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return [float(np.sqrt(np.mean((a[:, k] - b[:, k]) ** 2)) / np.std(a[:, k])) for k in range(a.shape[1])]


# 1) Reproducción exacta del pipeline original (float32, fit_transform)
s32 = StandardScaler().fit(X32)
p32 = PCA(n_components=cfg['teacher']['reduccion']['varianza_acumulada'], svd_solver='full')
Z32 = p32.fit_transform(s32.transform(X32))
reproduccion_bit_a_bit = bool(np.array_equal(Z32, Z_ref))
print('reproducción bit a bit de crear_muestra:', reproduccion_bit_a_bit, flush=True)

# 2) Comprobación de DV10 (transform en lugar de fit_transform), mismo tipo
Z32_transform = p32.transform(s32.transform(X32))

# 3) Pipeline completo en float64 con los mismos datos exactos
s64 = StandardScaler().fit(X64)
p64 = PCA(n_components=5, svd_solver='full')
Z64 = p64.fit_transform(s64.transform(X64))
Z64_transform = p64.transform(s64.transform(X64))

# 4) Escalado solo: float32 frente a float64
E32 = s32.transform(X32)
E64 = s64.transform(X64)

# Comparaciones
comparaciones = {
    'escalado_float32_vs_float64': (E32, E64),
    'Z_fit_transform_vs_transform_float32': (Z32, Z32_transform),
    'Z_fit_transform_float32_vs_float64': (Z32, Z64),
    'Z_transform_float32_vs_float64': (Z32_transform, Z64_transform),
    'Z_referencia_frente_a_transform_float32': (Z_ref, pca_ref.transform(scaler_ref.transform(X32))),
    'Z_fit_transform_vs_transform_float64': (Z64, Z64_transform),
}
resultados = {k: {'error': estadisticas(a, b), 'rmse_relativo_por_componente': rmse_por_componente(a, b)}
              for k, (a, b) in comparaciones.items()}

# Autovalores, cargas y varianza
signo = np.sign(np.sum(p32.components_ * p64.components_, axis=1))
signo[signo == 0] = 1
autovalores = {
    'float32': p32.explained_variance_.tolist(),
    'float64': p64.explained_variance_.tolist(),
    'diferencia_relativa': (np.abs(p32.explained_variance_ - p64.explained_variance_) / p64.explained_variance_).tolist(),
}
cargas = {
    'max_abs_diferencia_con_signo_alineado': float(np.abs(p32.components_ * signo[:, None] - p64.components_).max()),
    'varianza_explicada_float32': p32.explained_variance_ratio_.tolist(),
    'varianza_explicada_float64': p64.explained_variance_ratio_.tolist(),
}

# Impacto en diagnósticos posteriores: umbral de colas (percentil 99,5 de |PC1|),
# cruces del umbral y distancia W1 por componente entre la referencia y la versión por transform.
from scipy.stats import wasserstein_distance  # noqa: E402

umbral_ref = np.percentile(np.abs(Z_ref[:, 0]), 99.5)
umbral_t = np.percentile(np.abs(Z32_transform[:, 0]), 99.5)
cruces = int(np.sum((np.abs(Z_ref[:, 0]) > umbral_ref) != (np.abs(Z32_transform[:, 0]) > umbral_ref)))
impacto = {
    'umbral_colas_referencia': float(umbral_ref),
    'umbral_colas_transform': float(umbral_t),
    'diferencia_umbral': float(abs(umbral_ref - umbral_t)),
    'filas_que_cambian_de_cola': cruces,
    'W1_por_componente_referencia_vs_transform': [
        float(wasserstein_distance(Z_ref[:, k], Z32_transform[:, k])) for k in range(Z_ref.shape[1])],
    'desv_tipica_por_componente': [float(np.std(Z_ref[:, k])) for k in range(Z_ref.shape[1])],
    'max_abs_por_componente': [float(np.max(np.abs(Z_ref[:, k]))) for k in range(Z_ref.shape[1])],
}
print('impacto:', json.dumps(impacto, indent=1), flush=True)

# Regla de tolerancia propuesta a priori: |a - b| <= atol + rtol * |b|, con atol=1e-6, rtol=1e-5 (≈84 × eps float32).
# Se cuenta cuántas celdas la incumplen; no se ajusta para que pase.
regla = {}
for k in ('Z_fit_transform_vs_transform_float32', 'Z_transform_float32_vs_float64', 'Z_fit_transform_float32_vs_float64'):
    a, b = comparaciones[k]
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    limite = 1e-6 + 1e-5 * np.abs(b.astype(np.float64))
    regla[k] = {'celdas_fuera': int(np.sum(d > limite)), 'celdas_totales': int(d.size),
                'max_cociente_error_entre_limite': float(np.max(d / limite))}
regla['eps_float32'] = float(np.finfo(np.float32).eps)

# Alternativa: tolerancia relativa a la escala de cada componente, max_i |Z_ik|.
escala = np.max(np.abs(Z_ref.astype(np.float64)), axis=0)
for k in ('Z_fit_transform_vs_transform_float32', 'Z_transform_float32_vs_float64', 'Z_fit_transform_float32_vs_float64', 'Z_fit_transform_vs_transform_float64'):
    a, b = comparaciones[k]
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    limite = 1e-5 * escala[None, :]
    regla['escala_componente_' + k] = {'celdas_fuera': int(np.sum(d > limite)), 'max_error_sobre_escala': float(np.max(d / escala[None, :])),
                                      'por_componente_max_error_sobre_escala': (np.max(d, axis=0) / escala).tolist()}
regla['escala_componente_max_abs'] = escala.tolist()
print('regla rtol=1e-5 atol=1e-6:', json.dumps(regla, indent=1), flush=True)

# Operación donde aparece la primera discrepancia
primera = {
    'lectura': residuo_lectura.max(),
    'escalado': resultados['escalado_float32_vs_float64']['error']['max'],
    'proyeccion_pca_mismo_tipo': resultados['Z_fit_transform_vs_transform_float32']['error']['max'],
    'pipeline_float32_vs_float64': resultados['Z_fit_transform_float32_vs_float64']['error']['max'],
}

informe = {
    'dtypes': {'X_pipeline': str(X32.dtype), 'Z_referencia': str(Z_ref.dtype)},
    'n_filas': int(X32.shape[0]),
    'reproduccion_bit_a_bit': reproduccion_bit_a_bit,
    'error_por_operacion_max_abs': primera,
    'comparaciones': resultados,
    'autovalores': autovalores,
    'cargas_y_varianza': cargas,
    'objetos_persistidos_en_disco': False,
    'impacto_diagnosticos': impacto,
    'regla_tolerancia_propuesta': regla,
}
(SALIDA / 'diagnostico_pca.json').write_text(json.dumps(informe, indent=2, ensure_ascii=False))
print(json.dumps({k: v['error'] for k, v in resultados.items()}, indent=1), flush=True)
print('primera discrepancia por operación:', json.dumps(primera, indent=1), flush=True)

# Figura
fig, ejes = plt.subplots(1, 3, figsize=(16, 4.8))
for k, nombre in [('Z_fit_transform_vs_transform_float32', 'fit_transform vs transform (float32)'),
                  ('Z_fit_transform_float32_vs_float64', 'float32 vs float64 (fit_transform)')]:
    d = np.abs(np.asarray(comparaciones[k][0], np.float64) - np.asarray(comparaciones[k][1], np.float64))
    ejes[0].hist(np.log10(d.ravel() + 1e-16), bins=120, histtype='step', label=nombre)
ejes[0].axvline(np.log10(1e-6), color='k', ls='--', label='atol 1e-6')
ejes[0].axvline(np.log10(1e-4), color='grey', ls=':', label='atol 1e-4')
ejes[0].set_xlabel('log10 |diferencia|'); ejes[0].set_ylabel('celdas'); ejes[0].legend(fontsize=8)
ejes[0].set_title('Distribución de diferencias en Z')

comp = np.arange(1, 6)
claves_z = [k for k in comparaciones if k != 'escalado_float32_vs_float64']
w = 0.8 / len(claves_z)
for i, k in enumerate(claves_z):
    ejes[1].bar(comp + (i - (len(claves_z) - 1) / 2) * w, resultados[k]['rmse_relativo_por_componente'], width=w, label=k)
ejes[1].set_yscale('log'); ejes[1].set_xlabel('componente PCA'); ejes[1].set_ylabel('RMSE / desv. típica')
ejes[1].set_title('Error relativo por componente'); ejes[1].legend(fontsize=6)

ejes[2].scatter(Z32[:, 0], Z32[:, 0] - Z64[:, 0], s=1, alpha=0.3)
ejes[2].set_xlabel('PC1 (float32 fit_transform)'); ejes[2].set_ylabel('PC1 float32 − float64')
ejes[2].set_title('Diferencia en PC1 frente al valor')
fig.tight_layout()
fig.savefig(FIGURA, dpi=130)
print('figura', FIGURA, flush=True)
