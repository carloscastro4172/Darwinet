"""Figuras reproducibles para la validación preliminar de 2023."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, average_precision_score
from sklearn.manifold import TSNE

import scienceplots  # noqa: F401: registra los estilos de Matplotlib

MARCA = 'PRELIMINARY 2016–2019'
COLORES = ('#8C6D31', '#009E73', '#0072B2')
PALETA = {'Water': '#0072B2', 'Bare soil and rock': '#8C6D31', 'Vegetation': '#009E73'}

def _color(nombre, i):
    return PALETA.get(nombre, COLORES[i % len(COLORES)])
MODELOS = ('mlp', 'knn', 'xgboost')


def _guardar(fig, datos, salida, nombre):
    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)
    fig.suptitle(MARCA)
    fig.tight_layout()
    fig.savefig(salida / f'{nombre}.png', dpi=300)
    fig.savefig(salida / f'{nombre}.pdf')
    datos.to_csv(salida / f'{nombre}.csv', index=False)
    plt.close(fig)
    return fig


def _predicciones(rutas, clases):
    resultado = {}
    for nombre in MODELOS:
        ruta = Path(rutas[nombre])
        with np.load(ruta, allow_pickle=False) as archivo:
            datos = {campo: archivo[campo] for campo in ('y_true', 'y_pred', 'proba')}
        if datos['proba'].shape != (len(datos['y_true']), len(clases)):
            raise ValueError(f'Probabilidades incompatibles con las clases: {ruta}')
        if not np.isin(datos['y_true'], list(clases)).all() or not np.isin(datos['y_pred'], list(clases)).all():
            raise ValueError(f'Etiquetas ajenas a la configuración: {ruta}')
        resultado[nombre] = datos
    return resultado


def curvas_aprendizaje(historial_mlp, historial_xgboost, salida):
    mlp = pd.read_csv(historial_mlp)
    xgb = pd.read_csv(historial_xgboost)
    datos = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, tabla, modelo, paso, train, val in (
        (axes[0], mlp, 'MLP', 'epoca', 'perdida_train', 'perdida_val'),
        (axes[1], xgb, 'XGBoost', 'ronda', 'logloss_train', 'logloss_val'),
    ):
        for columna, grupo in ((train, 'Train'), (val, 'Validation')):
            ax.plot(tabla[paso], tabla[columna], label=grupo)
            datos.extend({'model': modelo, 'step': p, 'split': grupo, 'loss': v}
                         for p, v in zip(tabla[paso], tabla[columna]))
        ax.set(title=modelo, xlabel='Epoch' if modelo == 'MLP' else 'Round', ylabel='Loss')
        if modelo == 'MLP':
            ax.axvline(tabla[paso].iloc[-1], color='black', linestyle='--', label='Last epoch')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.25))
    return _guardar(fig, pd.DataFrame(datos), salida, 'f6_curvas_aprendizaje')


def matrices_confusion(rutas, clases, salida):
    predicciones = _predicciones(rutas, clases)
    etiquetas = list(clases)
    datos = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, (modelo, pred) in zip(axes, predicciones.items()):
        matriz = confusion_matrix(pred['y_true'], pred['y_pred'], labels=etiquetas, normalize='true')
        ax.imshow(matriz, vmin=0, vmax=1, cmap='Blues')
        for i, real in enumerate(etiquetas):
            for j, calculada in enumerate(etiquetas):
                datos.append({'model': modelo, 'true_class': clases[real],
                              'predicted_class': clases[calculada], 'fraction': matriz[i, j]})
                ax.text(j, i, f'{matriz[i, j]:.2f}', ha='center', va='center')
        ax.set(title={'mlp': 'MLP', 'knn': 'KNN', 'xgboost': 'XGBoost'}[modelo], xlabel='Predicted class', ylabel='Reference class',
               xticks=range(len(etiquetas)), yticks=range(len(etiquetas)),
               xticklabels=clases.values(), yticklabels=[f'{clases[c]} (n={np.count_nonzero(pred["y_true"] == c)})' for c in etiquetas])
        ax.tick_params(axis='x', labelrotation=45)
    return _guardar(fig, pd.DataFrame(datos), salida, 'f7_matrices_confusion')


def curvas_precision_recall(rutas, clases, salida):
    predicciones = _predicciones(rutas, clases)
    datos = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, (modelo, pred) in zip(axes, predicciones.items()):
        for i, (clase, nombre) in enumerate(clases.items()):
            precision, recall, _ = precision_recall_curve(pred['y_true'] == clase, pred['proba'][:, i])
            ap = average_precision_score(pred['y_true'] == clase, pred['proba'][:, i])
            ax.plot(recall, precision, label=f'{nombre} (AP={ap:.3f})', color=_color(nombre, i))
            datos.extend({'model': modelo, 'class': nombre, 'recall': r, 'precision': p}
                         for p, r in zip(precision, recall))
        ax.set(title=modelo.upper(), xlabel='Recall', ylabel='Precision', xlim=(.8, 1), ylim=(.8, 1))
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.25))
    return _guardar(fig, pd.DataFrame(datos), salida, 'f8_precision_recall')


def distribucion_clases(tabla, salida):
    plt.style.use(['science', 'ieee'])
    fig, ax = plt.subplots(figsize=(10, 4))
    grupos = tabla.groupby(['split', 'year', 'class'], sort=False)['pixels'].sum().unstack(fill_value=0)
    grupos.plot.bar(ax=ax, color=[_color(n, i) for i, n in enumerate(grupos.columns)])
    for barras in ax.containers:
        ax.bar_label(barras, padding=2, fontsize=6, fmt='%d')
    ax.set_xticklabels([str(year) for _, year in grupos.index], rotation=0)
    for i, (split, _) in enumerate(grupos.index):
        ax.text(i, -.13, split, transform=ax.get_xaxis_transform(), ha='center', fontsize=7)
    ax.set(ylabel='Labeled pixels', xlabel='')
    ax.legend(title='Class', loc='upper center', bbox_to_anchor=(.5, 1.25), ncol=3)
    return _guardar(fig, tabla, salida, 'f1_distribucion_clases')


def firmas_espectrales(x, y, clases, salida):
    x, y = np.asarray(x), np.asarray(y)
    if x.ndim != 2 or x.shape != (len(y), 12):
        raise ValueError('Expected X with shape (n, 12)')
    filas = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for s, ax in enumerate(axes):
        for i, (clase, nombre) in enumerate(clases.items()):
            valores = x[y == clase, s * 6:(s + 1) * 6]
            if not len(valores):
                continue
            valores = valores[np.isfinite(valores).all(axis=1)]
            if not len(valores):
                continue
            p25, media, p75 = np.percentile(valores, [25, 50, 75], axis=0)
            ax.plot(range(2, 8), media, label=nombre, color=_color(nombre, i))
            ax.fill_between(range(2, 8), p25, p75, color=_color(nombre, i), alpha=.2)
            filas.extend({'season': ('Warm', 'Garúa')[s], 'class': nombre, 'band': b,
                          'median': m, 'p25': lo, 'p75': hi} for b, m, lo, hi in zip(range(2, 8), media, p25, p75))
        ax.set(title=('Warm', 'Garúa')[s], xlabel='Landsat band', ylabel='Reflectance')
        ax.set_xticks(range(2, 8), ['B2 blue\n0.48', 'B3 green\n0.56', 'B4 red\n0.65', 'B5 NIR\n0.86', 'B6 SWIR1\n1.61', 'B7 SWIR2\n2.20'], rotation=45, ha='right')
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.52))
    return _guardar(fig, pd.DataFrame(filas), salida, 'f2_firmas_espectrales')


def histogramas_espectrales(x, y, clases, salida):
    x, y = np.asarray(x), np.asarray(y)
    filas = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(2, 6, figsize=(12, 5))
    for s in range(2):
        for b in range(6):
            ax = axes[s, b]
            for i, (clase, nombre) in enumerate(clases.items()):
                v = x[y == clase, s * 6 + b]
                if not len(v):
                    continue
                v = v[np.isfinite(v)]
                if not len(v):
                    continue
                conteos, bordes = np.histogram(v, bins=30, density=True)
                ax.stairs(conteos, bordes, color=_color(nombre, i), label=nombre)
                filas.extend({'season': ('Warm', 'Garúa')[s], 'band': b + 2, 'class': nombre,
                              'left': l, 'right': r, 'density': n}
                             for l, r, n in zip(bordes[:-1], bordes[1:], conteos))
            ax.set(title=f"{('Warm', 'Garúa')[s]} B{b + 2}", xlabel='Reflectance', ylabel='Density')
            finitos = x[:, s * 6 + b]
            finitos = finitos[np.isfinite(finitos)]
            if len(finitos):
                ax.set_xlim(right=np.percentile(finitos, 99.5))
    axes[0, 0].legend(loc='upper center', bbox_to_anchor=(.5, 1.5))
    return _guardar(fig, pd.DataFrame(filas), salida, 'f3_histogramas')


def tsne_validacion(ruta, clases, salida):
    with np.load(ruta, allow_pickle=False) as archivo:
        x, y = archivo['X'], archivo['y']
    if x.shape != (len(y), 12):
        raise ValueError(f'Expected X with shape (n, 12): {ruta}')
    if not np.isin(y, list(clases)).all():
        raise ValueError(f'Unexpected validation labels: {ruta}')
    rng = np.random.default_rng(0)
    indices = np.concatenate([rng.choice(np.flatnonzero(y == c), min(5000, np.count_nonzero(y == c)), replace=False)
                              for c in clases])
    if len(indices) <= 30:
        raise ValueError('t-SNE requires more than 30 validation pixels')
    coords = TSNE(perplexity=30, init='pca', random_state=0).fit_transform(x[indices])
    datos = pd.DataFrame({'index': indices, 'class': [clases[v] for v in y[indices]],
                          'tsne_1': coords[:, 0], 'tsne_2': coords[:, 1]})
    plt.style.use(['science', 'ieee'])
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, nombre in enumerate(clases.values()):
        d = datos[datos['class'] == nombre]
        ax.scatter(d.tsne_1, d.tsne_2, s=3, alpha=.5, color=_color(nombre, i), label=nombre)
    ax.set(xlabel='t-SNE 1', ylabel='t-SNE 2', title='Validation 2023')
    ax.legend(markerscale=3, loc='upper left', bbox_to_anchor=(1.02, 1))
    return _guardar(fig, datos, salida, 'f12_tsne')


def tabla_comparacion(metricas, clases, salida_csv, salida_tex):
    filas = []
    for modelo in MODELOS:
        m = metricas[modelo]
        fila = {'Model': modelo.upper(), 'Accuracy': m['accuracy'], 'Macro F1': m['f1_macro'],
                'Log loss': m['log_loss'], 'Inference (ms / million pixels)': m['inferencia_ms_millon'],
                'Model size (bytes)': m['tamano_modelo_bytes']}
        for clase, nombre in clases.items():
            fila[f'F1 {nombre}'] = m['por_clase'][str(clase)]['f1']
            intervalo = m['intervalos_95']['por_clase'][str(clase)]['f1']
            fila[f'F1 {nombre} 95 percent CI'] = f'[{intervalo[0]:.3f}, {intervalo[1]:.3f}]' if intervalo else 'N/A'
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    Path(salida_csv).mkdir(parents=True, exist_ok=True)
    Path(salida_tex).mkdir(parents=True, exist_ok=True)
    tabla.insert(0, 'Status', MARCA)
    tabla.to_csv(Path(salida_csv) / 't5_comparacion.csv', index=False)
    formato = tabla.astype(str).copy()
    for columna in tabla.select_dtypes(include='number'):
        valores = tabla[columna]
        mejor = valores.min() if columna in ('Log loss', 'Inference (ms / million pixels)', 'Model size (bytes)') else valores.max()
        formato[columna] = [r'\textbf{' + f'{v:.3g}' + '}' if v == mejor else f'{v:.3g}' for v in valores]
    (Path(salida_tex) / 't5_comparacion.tex').write_text(formato.to_latex(index=False, escape=False, caption=MARCA))
    return tabla


def barras_f1(metricas, salida):
    datos = pd.DataFrame([{'model': n.upper(), 'f1_macro': metricas[n]['f1_macro'],
                           'lower': metricas[n]['intervalos_95']['f1_macro'][0],
                           'upper': metricas[n]['intervalos_95']['f1_macro'][1]} for n in MODELOS])
    plt.style.use(['science', 'ieee'])
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.scatter(datos.model, datos.f1_macro, color='black')
    ax.vlines(datos.model, datos.lower, datos.upper, color='black')
    ax.scatter(datos.model, datos.lower, marker='_', color='black')
    ax.scatter(datos.model, datos.upper, marker='_', color='black')
    ax.set(ylabel='Macro-F1 (95 % block-bootstrap CI)', ylim=(.5, 1))
    return _guardar(fig, datos, salida, 'f9_macro_f1')


def _rgb(entrada):
    return np.clip(np.moveaxis(entrada[[2, 1, 0]], 0, -1) / .3, 0, 1)


def ejemplos_bloques(rutas, clases, salida):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    seleccion = []
    for ruta in rutas:
        with np.load(ruta, allow_pickle=False) as f:
            x, y = f['entradas'], f['etiquetas']
        mascara = (y[0] == y[1]) & np.isin(y[0], list(clases)) & np.isfinite(x).all(axis=(0, 1))
        if mascara.mean() >= .2 and np.count_nonzero(mascara & (y[0] != 3)) >= .1 * mascara.size:
            seleccion.append(ruta)
        if len(seleccion) == 4:
            break
    rutas = seleccion
    if not rutas:
        raise ValueError('No training blocks')
    filas = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(len(rutas), 3, figsize=(8, 2.5 * len(rutas)), squeeze=False)
    for i, ruta in enumerate(rutas):
        with np.load(ruta, allow_pickle=False) as f:
            x, y = f['entradas'], f['etiquetas']
        mascara = (y[0] == y[1]) & np.isin(y[0], list(clases)) & np.isfinite(x).all(axis=(0, 1))
        mapa = np.zeros(y.shape[1:], dtype=int)
        for j, c in enumerate(clases, 1):
            mapa[mascara & (y[0] == c)] = j
        for j in range(2):
            axes[i, j].imshow(_rgb(x[j]))
        axes[i, 2].imshow(mapa, cmap=ListedColormap(['#FFFFFF', *[_color(n, i) for i, n in enumerate(clases.values())]]), vmin=0, vmax=len(clases))
        for ax, titulo in zip(axes[i], ('Warm RGB', 'Garúa RGB', 'Reference')):
            ax.set_title(titulo)
            ax.axis('off')
        for fila, columna in np.ndindex(mapa.shape):
            registro = {'block': Path(ruta).stem, 'row': fila, 'column': columna,
                        'label': y[0, fila, columna] if mascara[fila, columna] else 'discarded'}
            registro.update({f'{s}_B{b+2}': x[k, b, fila, columna] for k, s in enumerate(('warm', 'garua')) for b in range(6)})
            filas.append(registro)
    axes[0, 2].legend(handles=[Patch(facecolor='#FFFFFF', edgecolor='gray', label='No label (discarded) or no Landsat data')] +
                      [Patch(color=_color(n, i), label=n) for i, n in enumerate(clases.values())], loc='upper left', bbox_to_anchor=(1.02, 1))
    return _guardar(fig, pd.DataFrame(filas), salida, 'f4_ejemplos')


def perturbacion_ejemplo(ruta, salida):
    with np.load(ruta, allow_pickle=False) as f:
        x = np.asarray(f['entradas'], dtype=float)[0]
    rng = np.random.default_rng(0)
    versiones = [x] + [x * rng.uniform(.97, 1.03, size=(6, 1, 1)) + rng.normal(0, .005, size=x.shape) for _ in range(3)]
    filas = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(2, 4, figsize=(10, 5))
    rgb_valores = np.concatenate([v[[2, 1, 0]].ravel() for v in versiones])
    rgb_valores = rgb_valores[np.isfinite(rgb_valores)]
    bordes_comunes = np.histogram_bin_edges(rgb_valores, bins=30)
    for i, imagen in enumerate(versiones):
        axes[0, i].imshow(_rgb(imagen))
        axes[0, i].set_title('Original' if i == 0 else f'Perturbation {i}')
        axes[0, i].axis('off')
        for b, color in zip((2, 1, 0), ('#D55E00', '#009E73', '#0072B2')):
            conteos, bordes = np.histogram(imagen[b][np.isfinite(imagen[b])], bins=bordes_comunes)
            axes[1, i].stairs(conteos, bordes, color=color, label=f'B{b+2}')
            filas.extend({'example, not adopted': True, 'version': i, 'band': b+2,
                          'left': l, 'right': r, 'pixels': n} for l, r, n in zip(bordes[:-1], bordes[1:], conteos))
        for fila, columna in np.ndindex(imagen.shape[1:]):
            filas.append({'example, not adopted': True, 'version': i, 'row': fila, 'column': columna,
                          'red': imagen[2, fila, columna], 'green': imagen[1, fila, columna],
                          'blue': imagen[0, fila, columna]})
        axes[1, i].set(xlabel='Reflectance', ylabel='Pixels')
    axes[1, 0].legend()
    fig.text(.5, .92, 'Example, not adopted', ha='center')
    return _guardar(fig, pd.DataFrame(filas), salida, 'f5_perturbacion')


def importancia_temporadas(ruta_modelo, ruta_x, clases, salida):
    import torch
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import f1_score
    from .mlp import CompactMLP
    estado = torch.load(ruta_modelo, map_location='cpu', weights_only=True)
    with np.load(ruta_x, allow_pickle=False) as archivo:
        x, y = archivo['X'], archivo['y']
    if x.shape != (len(y), 12):
        raise ValueError(f'Expected X with shape (n, 12): {ruta_x}')
    modelo = CompactMLP(in_dim=12, h1=estado['inp.weight'].shape[0],
                        h2=estado['hid.weight'].shape[0], n_classes=len(clases))
    modelo.load_state_dict(estado)
    modelo.eval()
    etiquetas = np.array(list(clases))

    def puntuacion(matriz):
        with torch.no_grad():
            pred = modelo(torch.as_tensor(matriz, dtype=torch.float32)).argmax(dim=1).numpy()
        return f1_score(y, etiquetas[pred], labels=etiquetas, average='macro', zero_division=0)

    rng = np.random.RandomState(0)
    base = puntuacion(x)
    filas = []
    for i in range(12):
        for repeticion in range(10):
            permutada = x.copy()
            permutada[:, i] = permutada[rng.permutation(len(x)), i]
            filas.append({'season': ('Warm', 'Garúa')[i // 6], 'band': i % 6 + 2,
                          'repeat': repeticion, 'baseline_f1': base, 'f1_drop': base - puntuacion(permutada)})
    datos = pd.DataFrame(filas)
    resumen = datos.groupby(['season', 'band'], sort=False).f1_drop.agg(['mean', 'std'])
    plt.style.use(['science', 'ieee'])
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.bar(range(12), resumen['mean'], yerr=resumen['std'], capsize=2)
    ax.set_xticks(range(12), [f'{s} B{b}' for s, b in resumen.index], rotation=45, ha='right')
    ax.set(ylabel='Decrease in macro-F1', title='Validation 2023')
    return _guardar(fig, datos, salida, 'f11_importancia')


def mapas_validacion(rutas, carpeta_bloques, clases, salida, criterio):
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from .entrenar_dw import metricas_validacion
    if criterio != 'perdida_blanda_val_2023':
        raise ValueError(f'Unsupported selection criterion: {criterio}')
    predicciones = _predicciones(rutas, clases)
    posiciones = None
    for modelo in MODELOS:
        with np.load(rutas[modelo], allow_pickle=False) as archivo:
            actual = tuple(archivo[k] for k in ('y_true', 'bloque', 'fila', 'columna'))
        if posiciones is not None and any(not np.array_equal(a, b) for a, b in zip(posiciones, actual)):
            raise ValueError(f'Validation pixels differ between models: {rutas[modelo]}')
        posiciones = actual
    perdidas = {m: metricas_validacion(p['y_true'], p['proba'])['log_loss'] for m, p in predicciones.items()}
    mejor = min(perdidas, key=perdidas.get)
    with np.load(rutas[mejor], allow_pickle=False) as f:
        datos = {k: f[k] for k in ('y_true', 'y_pred', 'bloque', 'fila', 'columna')}
    bloques = np.unique(datos['bloque'])[:3]
    if not len(bloques):
        raise ValueError('No validation blocks')
    filas = []
    plt.style.use(['science', 'ieee'])
    fig, axes = plt.subplots(len(bloques), 4, figsize=(10, 2.5 * len(bloques)), squeeze=False)
    for i, bloque in enumerate(bloques):
        ruta = Path(carpeta_bloques) / f'{bloque}.npz'
        with np.load(ruta, allow_pickle=False) as f:
            x = f['entradas']
        forma = x.shape[2:]
        mascara = datos['bloque'] == bloque
        f, c = datos['fila'][mascara], datos['columna'][mascara]
        if np.any(f < 0) or np.any(c < 0) or np.any(f >= forma[0]) or np.any(c >= forma[1]):
            raise ValueError(f'Invalid pixel coordinates: {rutas[mejor]}')
        real, pred = datos['y_true'][mascara], datos['y_pred'][mascara]
        mapas = [np.zeros(forma, dtype=int) for _ in range(3)]
        for j, clase in enumerate(clases, 1):
            mapas[0][f[real == clase], c[real == clase]] = j
            mapas[1][f[pred == clase], c[pred == clase]] = j
        mapas[2][f, c] = np.where(real == pred, 1, 2)
        axes[i, 0].imshow(_rgb(x[0]))
        for j in (0, 1):
            axes[i, j + 1].imshow(mapas[j], cmap=ListedColormap(['#FFFFFF', *[_color(n, i) for i, n in enumerate(clases.values())]]), vmin=0, vmax=len(clases))
        axes[i, 3].imshow(mapas[2], cmap=ListedColormap(['#aaaaaa', '#009E73', '#D55E00']), vmin=0, vmax=2)
        for ax, titulo in zip(axes[i], ('Warm RGB', 'Reference', f'{mejor.upper()} prediction', 'Correct / incorrect')):
            ax.set_title(titulo)
            ax.axis('off')
        for a, b in np.ndindex(forma):
            referencia = next((clase for j, clase in enumerate(clases, 1) if mapas[0][a, b] == j), None)
            prediccion = next((clase for j, clase in enumerate(clases, 1) if mapas[1][a, b] == j), None)
            filas.append({'model': mejor, 'block': bloque, 'row': a, 'column': b,
                          'reference': referencia, 'prediction': prediccion,
                          'correct': None if referencia is None else referencia == prediccion,
                          'validation_loss': perdidas[mejor], 'red': x[0, 2, a, b],
                          'green': x[0, 1, a, b], 'blue': x[0, 0, a, b]})
    axes[0, 1].legend(handles=[Patch(facecolor='#FFFFFF', edgecolor='gray', label='No label (discarded) or no Landsat data')] +
                      [Patch(color=_color(n, i), label=n) for i, n in enumerate(clases.values())], loc='upper left')
    axes[0, 3].legend(handles=[Patch(facecolor='#FFFFFF', edgecolor='gray', label='No label (discarded) or no Landsat data'),
                               Patch(color='#009E73', label='Correct'),
                               Patch(color='#D55E00', label='Incorrect')], loc='upper left')
    return _guardar(fig, pd.DataFrame(filas), salida, 'f10_mapas_validacion')


def bloques_por_clase(ruta, clases):
    with np.load(ruta, allow_pickle=False) as f:
        y, bloques = f['y_true'], f['bloque']
    total = len(np.unique(bloques))
    return {nombre: (len(np.unique(bloques[y == c])), total) for c, nombre in clases.items()}


def conteos_division(carpetas, clases):
    filas = []
    for (grupo, anio), carpeta in carpetas.items():
        rutas = sorted(Path(carpeta).glob('bloque_*.npz'))
        if not rutas:
            raise FileNotFoundError(f'No block files: {Path(carpeta) / "bloque_*.npz"}')
        conteos = dict.fromkeys(clases, 0)
        for ruta in rutas:
            with np.load(ruta, allow_pickle=False) as f:
                y = f['etiquetas']
            if y.ndim != 3 or y.shape[0] != 2:
                raise ValueError(f'Expected two seasonal label maps: {ruta}')
            for clase in clases:
                conteos[clase] += int(np.count_nonzero((y[0] == clase) & (y[1] == clase)))
        filas.extend({'split': grupo, 'year': anio, 'class': nombre, 'pixels': conteos[clase],
                      'blocks': len(rutas)} for clase, nombre in clases.items())
    return pd.DataFrame(filas)


def guardar_tabla(tabla, nombre, salida_csv, salida_tex):
    tabla = tabla.copy()
    tabla.insert(0, 'Status', MARCA)
    Path(salida_csv).mkdir(parents=True, exist_ok=True)
    Path(salida_tex).mkdir(parents=True, exist_ok=True)
    tabla.to_csv(Path(salida_csv) / f'{nombre}.csv', index=False)
    (Path(salida_tex) / f'{nombre}.tex').write_text(tabla.to_latex(index=False, escape=True, caption=MARCA))
    return tabla


def main(argumentos=None):
    import argparse
    import inspect
    import json
    import yaml
    from .dynamic_world_piloto import mapear_clases, mayoria_temporada, reducir_30m
    from .entrenar_dw import construir_muestras, pesos_clase
    from .extraer_entrenamiento import etiquetas_temporada

    parser = argparse.ArgumentParser(description='Preliminary 2016–2019 figures and tables')
    parser.add_argument('--salida', type=Path, default=Path('results/figures/revision'))
    parser.add_argument('--anios', nargs='+', type=int, default=[2016, 2017, 2018, 2019])
    args = parser.parse_args(argumentos)
    if sorted(args.anios) != [2016, 2017, 2018, 2019]:
        raise ValueError('This preliminary run requires exactly 2016, 2017, 2018 and 2019')
    with Path('configs/stage1b.yaml').open() as archivo:
        cfg = yaml.safe_load(archivo)
    nombres_dw = ['water', 'trees', 'grass', 'flooded_vegetation', 'crops', 'shrub_and_scrub', 'built', 'bare', 'snow_and_ice']
    traduccion = {'agua': 'Water', 'suelo_roca': 'Bare soil and rock', 'vegetacion': 'Vegetation'}
    clases = {}
    for i, nombre in enumerate(nombres_dw):
        categoria = cfg['referencia_dynamic_world']['macroclases'][nombre]
        if categoria in traduccion:
            identificador = int(mapear_clases(np.array([i]))[0])
            if identificador in clases and clases[identificador] != traduccion[categoria]:
                raise ValueError('Configured classes disagree with the extraction legend')
            clases[identificador] = traduccion[categoria]
    clases = dict(sorted(clases.items()))
    if len(clases) != 3:
        raise ValueError('The configured Dynamic World legend is not the three-class preliminary legend')
    raiz = Path('results/preliminar')
    csv_dir, tex_dir = Path('results/metrics/preliminar'), Path('results/informe/preliminar')
    carpetas = {('Train', a): Path(f'data/interim/entrenamiento/entrenamiento/{a}') for a in args.anios}
    carpetas[('Validation', 2023)] = Path('data/interim/entrenamiento/validacion/2023')
    carpetas[('Test SC', 2024)] = Path('data/interim/evaluacion/san_cristobal/prueba/2024')
    carpetas[('Test Isabela', 2024)] = Path('data/interim/evaluacion/isabela/evaluacion/2024')
    conteos = conteos_division(carpetas, clases)
    distribucion_clases(conteos, args.salida)
    entrenamiento = [p for (grupo, _), carpeta in carpetas.items() if grupo == 'Train'
                     for p in sorted(carpeta.glob('bloque_*.npz'))]
    muestras, etiquetas = [], []
    for ruta in entrenamiento:
        with np.load(ruta, allow_pickle=False) as f:
            x, y, _ = construir_muestras(f['entradas'], f['etiquetas'])
        muestras.append(x)
        etiquetas.append(y)
    x, y = np.concatenate(muestras), np.concatenate(etiquetas)
    firmas_espectrales(x, y, clases, args.salida)
    histogramas_espectrales(x, y, clases, args.salida)
    ejemplos_bloques(entrenamiento, clases, args.salida)
    sufijo = '_'.join(map(str, args.anios))
    with (raiz / f'entrenamiento_{sufijo}.json').open() as archivo:
        seleccion = json.load(archivo)
    if seleccion.get('anios_entrenamiento') != args.anios:
        raise ValueError(f'Training years do not match {raiz / f"entrenamiento_{sufijo}.json"}')
    pendientes = []
    with (raiz / 'metricas_2023.json').open() as archivo:
        metricas = json.load(archivo)
    historial = raiz / 'entrenamiento'
    curvas_aprendizaje(historial / 'historial_mlp.csv', historial / 'historial_xgboost.csv', args.salida)
    validacion = raiz / 'validacion_2023'
    rutas = {m: validacion / f'{m}.npz' for m in MODELOS}
    matrices_confusion(rutas, clases, args.salida)
    curvas_precision_recall(rutas, clases, args.salida)
    barras_f1(metricas, args.salida)
    mejor = min(MODELOS, key=lambda m: metricas[m]['log_loss'])
    pendientes.append(f'F10: complete-block predictions unavailable; {mejor} model artifact was not saved')
    with np.load(validacion / 'X_validacion.npz', allow_pickle=False) as x_archivo:
        with np.load(rutas['mlp'], allow_pickle=False) as pred_archivo:
            if not np.array_equal(x_archivo['y'], pred_archivo['y_true']):
                raise ValueError(f'Validation labels differ: {validacion / "X_validacion.npz"}')
    importancia_temporadas(raiz / 'modelos/mlp.pt', validacion / 'X_validacion.npz', clases, args.salida)
    tsne_validacion(validacion / 'X_validacion.npz', clases, args.salida)
    nombres = ['Class distribution', 'Spectral signatures', 'Reflectance histograms', 'Training blocks',
               'Radiometric perturbation (example, not adopted)', 'Learning curves', 'Confusion matrices',
               'Precision-recall curves', 'Macro F1', 'Validation block maps', 'Season permutation importance', 't-SNE validation']
    archivos = ['f1_distribucion_clases', 'f2_firmas_espectrales', 'f3_histogramas', 'f4_ejemplos',
                'f5_perturbacion', 'f6_curvas_aprendizaje', 'f7_matrices_confusion', 'f8_precision_recall',
                'f9_macro_f1', 'f10_mapas_validacion', 'f11_importancia', 'f12_tsne']
    conteos_bloques = bloques_por_clase(rutas['mlp'], clases)
    estados = ['suplemento', 'suplemento', 'suplemento', 'suplemento', 'fuera del paper',
               'paper', 'paper', 'suplemento', 'paper', 'pendiente', 'paper', 'suplemento']
    pies = [
        'Class distribution by split; 2024 is shown as counts only.',
        'Median and interquartile range before cloud-mask correction; see plan 46.',
        'Class densities; axes clipped at the 99.5th percentile.',
        'Warm RGB and reference labels; white = no label (discarded) or no Landsat data.',
        'Example, not adopted.',
        f'MLP reaches epoch {pd.read_csv(historial / "historial_mlp.csv").epoca.iloc[-1]} without early stopping; validation loss is lower than training loss with dropout.',
        'Row-normalized confusion matrices and reference pixel counts.',
        'Precision-recall curves and average precision.',
        'Block-bootstrap confidence intervals; validation blocks per class: ' + ', '.join(f'{n}: {v[0]} of {v[1]}' for n, v in conteos_bloques.items()) + '.',
        f'Pending: {mejor} model artifact unavailable for complete-block predictions.',
        'Decrease in macro-F1 after individual-band permutations.',
        'Validation t-SNE; water mixes with soil (see plan 46).']
    indice = ['# Preliminary figures', '', MARCA, '']
    indice.extend(f'- F{i}: {nombre} — {estado}. [PNG]({archivo}.png), [PDF]({archivo}.pdf), [CSV]({archivo}.csv). {pie}'
                  for i, (nombre, archivo, estado, pie) in enumerate(zip(nombres, archivos, estados, pies), 1))
    indice += ['', *[f'- Pending: {p}' for p in pendientes]]
    (args.salida / 'INDICE.md').write_text('\n'.join(indice) + '\n')
    return pendientes


if __name__ == '__main__':
    main()
