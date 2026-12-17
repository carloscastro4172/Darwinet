"""Etiquetado ciego de puntos con imágenes XYZ de Esri."""
from concurrent.futures import ThreadPoolExecutor
import csv
import html
import io
import math
import os
from pathlib import Path
import tempfile
import time
from datetime import date

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image
import requests
import yaml

from .validacion_sentinel2 import compuesto_punto, compuesto_temporada, indices, leer_cache

URL = 'https://services.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
COLUMNAS = {'point_id', 'lon', 'lat', 'clase_real', 'fuente_vhr', 'notas'}
FUENTES = ['Esri World Imagery', 'Bing Aerial', 'Google Earth']
ATRIBUCION = 'Imagery © Esri, Maxar, Earthstar Geographics, and the GIS User Community'


def coordenadas_tesela(lon, lat, z):
    """Coordenadas XYZ continuas en Web Mercator."""
    if not (-180 <= lon <= 180 and -85.05112878 <= lat <= 85.05112878):
        raise ValueError('Coordenadas fuera de Web Mercator')
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n


def lonlat_tesela(x, y, z):
    n = 2 ** z
    return x / n * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def _placeholder(datos, imagen):
    if len(datos) == 2521:
        return True
    a = np.asarray(imagen.convert('RGB').resize((16, 16)), dtype=float)
    return np.std(a) < 2 and abs(a.mean(axis=(0, 1)).max() - a.mean(axis=(0, 1)).min()) < 3


def tesela(z, x, y, cache, get=None):
    """Lee una tesela de la caché o la descarga; rechaza placeholders."""
    ruta = Path(cache) / str(z) / str(x) / f'{y}.jpg'
    if ruta.exists():
        datos = ruta.read_bytes()
    else:
        respuesta = (get or requests.get)(URL.format(z=z, y=y, x=x), timeout=15)
        respuesta.raise_for_status()
        datos = respuesta.content
    imagen = Image.open(io.BytesIO(datos)).convert('RGB')
    if _placeholder(datos, imagen):
        raise ValueError('Imagen no disponible en este zoom')
    if not ruta.exists():
        ruta.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=ruta.parent, delete=False) as f:
            temporal = f.name
            f.write(datos)
        try:
            os.replace(temporal, ruta)
        finally:
            if os.path.exists(temporal):
                os.unlink(temporal)
    return imagen


def imagen_centrada(lon, lat, zoom, cache, get=None, lado=512):
    """Mosaico centrado; reduce el zoom si alguna tesela es un placeholder."""
    if not 1 <= zoom <= 22 or not 1 <= lado <= 512:
        raise ValueError('Zoom o tamaño inválido')
    for z in range(zoom, 0, -1):
        x, y = coordenadas_tesela(lon, lat, z)
        ix, iy = math.floor(x), math.floor(y)
        mosaico = Image.new('RGB', (768, 768))
        try:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    mosaico.paste(tesela(z, (ix + dx) % (2 ** z), iy + dy, cache, get), ((dx + 1) * 256, (dy + 1) * 256))
        except ValueError as error:
            if str(error) != 'Imagen no disponible en este zoom':
                raise
            continue
        cx, cy = (x - ix + 1) * 256, (y - iy + 1) * 256
        imagen = mosaico.transform((lado, lado), Image.Transform.EXTENT,
                                   (cx - lado / 2, cy - lado / 2, cx + lado / 2, cy + lado / 2),
                                   resample=Image.Resampling.BILINEAR)
        return imagen, z
    raise ValueError('No hay imagen disponible en ningún zoom')


def siguiente_sin_etiquetar(filas, indice):
    """Devuelve el siguiente índice pendiente, recorriendo también desde el inicio."""
    for i in list(range(indice + 1, len(filas))) + list(range(indice)):
        if not filas[i]['clase_real']:
            return i
    return None


class SesionEtiquetado:
    """Carga exclusivamente archivos ciegos y conserva las etiquetas previas."""
    def __init__(self, ciego):
        self.ciego = Path(ciego)
        self.salida = self.ciego.with_name(self.ciego.stem + '_etiquetado.csv')
        columnas, original = self._leer(self.ciego)
        self.columnas = columnas + (['s2_visible'] if 's2_visible' not in columnas else [])
        self.filas = original
        for fila in original:
            fila.setdefault('s2_visible', 'false')
        if self.salida.exists():
            otras, guardadas = self._leer(self.salida)
            if [c for c in otras if c != 's2_visible'] != columnas or len(guardadas) != len(original):
                raise ValueError('El archivo etiquetado no coincide con el CSV ciego')
            for a, b in zip(original, guardadas):
                if any(a[c] != b[c] for c in columnas if c not in {'clase_real', 'fuente_vhr', 'notas'}):
                    raise ValueError('El archivo etiquetado no coincide con el CSV ciego')
            for fila in guardadas:
                fila.setdefault('s2_visible', 'false')
            self.filas = guardadas
        self.indice = next((i for i, f in enumerate(self.filas) if not f['clase_real']), 0)

    @staticmethod
    def _leer(ruta):
        with ruta.open(encoding='utf-8', newline='') as f:
            lector = csv.DictReader(f)
            columnas = lector.fieldnames or []
            if len(set(columnas)) != len(columnas) or not COLUMNAS.issubset(columnas) or set(columnas) - (COLUMNAS | {'enlace_vhr', 's2_visible'}):
                raise ValueError('El CSV no es ciego o tiene columnas inválidas')
            filas = list(lector)
        if not filas or len({f['point_id'] for f in filas}) != len(filas):
            raise ValueError('El CSV requiere puntos con identificadores únicos')
        for fila in filas:
            if fila['clase_real'] not in ('', '1', '2', '3', '4'):
                raise ValueError('clase_real debe estar vacía o ser 1, 2, 3 o 4')
        return columnas, filas

    def guardar(self, clase, fuente='', notas='', s2_visible=False):
        if clase not in (None, 1, 2, 3, 4) or isinstance(clase, bool):
            raise ValueError('clase_real debe ser 1, 2, 3 o 4')
        fila = self.filas[self.indice]
        anterior = fila.copy()
        fila.update(clase_real='' if clase is None else str(clase), fuente_vhr=fuente if clase else '', notas=notas if clase else '', s2_visible=str(bool(s2_visible) if clase else False).lower())
        temporal = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=self.salida.parent, delete=False) as f:
                temporal = f.name
                escritor = csv.DictWriter(f, fieldnames=self.columnas)
                escritor.writeheader()
                escritor.writerows(self.filas)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporal, self.salida)
        except Exception:
            fila.update(anterior)
            raise
        finally:
            if temporal and os.path.exists(temporal):
                os.unlink(temporal)


CLASES_19C = ('water', 'trees', 'grass', 'flooded_vegetation', 'crops',
              'shrub_and_scrub', 'built', 'bare', 'snow_and_ice', 'mixto', 'indeterminado')
CONFIANZAS_19C = ('alta', 'media', 'baja')
CIEGO_19C = ('point_id', 'isla', 'anio', 'lon', 'lat', 'enlace_wayback')
RESPUESTA_19C = ('codigo_lector', 'clase_real', 'confianza', 'macroclase', 'componentes', 'segunda_clase',
                  'cobertura_dominante_pct', 'segunda_fraccion_pct', 'estado_temporal', 'fuente_vhr', 'fecha_adquisicion_vhr',
                  'proveedor_vhr', 'resolucion_vhr_m', 'vhr_release', 'vhr_identificador',
                  'vhr_url_consultada', 'causa_abstencion',
                  'notas', 'segundos')


def validar_rubrica_19c(clase, cobertura_dominante_pct='', segunda_clase='', segunda_fraccion_pct='', estado_temporal=''):
    """Aplica los umbrales preregistrados de cobertura y cambio temporal."""
    if estado_temporal not in ('concordante', 'transicion', 'no_evaluable'):
        raise ValueError('indique concordancia, transición o evidencia temporal no evaluable')
    dominante = float(cobertura_dominante_pct) if cobertura_dominante_pct not in ('', None) else None
    segundo = float(segunda_fraccion_pct) if segunda_fraccion_pct not in ('', None) else None
    if dominante is not None and not 0 <= dominante <= 100:
        raise ValueError('cobertura dominante fuera de 0–100')
    if segundo is not None and not 0 <= segundo <= 100:
        raise ValueError('cobertura secundaria fuera de 0–100')
    if estado_temporal in ('transicion', 'no_evaluable') and clase != 'indeterminado':
        raise ValueError('transición o evidencia temporal no evaluable requiere indeterminado')
    if clase in CLASES_19C[:9] and (dominante is None or dominante < 60):
        raise ValueError('una clase dominante requiere al menos 60% de la huella')
    if clase in CLASES_19C[:9] and segundo is not None and segundo >= 20:
        raise ValueError('un componente secundario de 20% o más requiere clase mixto')
    if clase == 'mixto' and dominante is not None and (segundo is None or segundo < 20):
        raise ValueError('mixto con dominante requiere componente secundario de al menos 20%')
    if segunda_clase and segundo is None:
        raise ValueError('registre la fracción aproximada de la segunda clase')
    return dominante, segundo


class SesionEtiquetado19C:
    """Sesión independiente de nueve clases; escribe junto al ciego, nunca sobre él."""
    def __init__(self, ciego, lector=None, monotonic=time.monotonic):
        self.ciego = Path(ciego)
        self.salida = self.ciego.with_name(self.ciego.stem + '_respuestas.csv')
        self.lector = lector or (self.ciego.stem[-1:] if self.ciego.stem.endswith(('_A', '_B')) else '')
        if self.lector not in ('A', 'B'):
            raise ValueError('Se requiere un archivo ciego asignado al lector A o B')
        self._monotonic = monotonic
        with self.ciego.open(encoding='utf-8', newline='') as archivo:
            lector = csv.DictReader(archivo)
            if tuple(lector.fieldnames or ()) != CIEGO_19C:
                raise ValueError('El CSV no cumple el esquema ciego 19C')
            originales = list(lector)
        if not originales or len({r['point_id'] for r in originales}) != len(originales):
            raise ValueError('El archivo ciego debe tener IDs únicos y filas')
        self.filas = [{**fila, **{c: '' for c in RESPUESTA_19C}, 'codigo_lector': self.lector} for fila in originales]
        self.indice = next((i for i, fila in enumerate(self.filas) if not fila['clase_real']), 0)
        if self.salida.exists():
            with self.salida.open(encoding='utf-8', newline='') as archivo:
                lector = csv.DictReader(archivo)
                campos = tuple(lector.fieldnames or ())
                guardadas = list(lector)
            if campos != CIEGO_19C + RESPUESTA_19C or len(guardadas) != len(originales):
                raise ValueError('La respuesta guardada no corresponde al archivo ciego')
            for original, guardada in zip(originales, guardadas):
                if any(original[k] != guardada[k] for k in CIEGO_19C):
                    raise ValueError('La respuesta guardada no corresponde al archivo ciego')
            self.filas = guardadas
            self.indice = next((i for i, fila in enumerate(self.filas) if not fila['clase_real']), 0)
        self._inicio = self._monotonic()

    def _persistir(self):
        temporal = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=self.salida.parent, delete=False) as archivo:
                temporal = archivo.name
                escritor = csv.DictWriter(archivo, fieldnames=CIEGO_19C + RESPUESTA_19C)
                escritor.writeheader(); escritor.writerows(self.filas)
                archivo.flush(); os.fsync(archivo.fileno())
            os.replace(temporal, self.salida)
        finally:
            if temporal and os.path.exists(temporal):
                os.unlink(temporal)

    def registrar_tiempo(self):
        """Acumula el tiempo de inspección al cambiar de caso, incluso si hay abstención."""
        fila = self.filas[self.indice]
        fila['segundos'] = float(fila['segundos'] or 0) + max(0.0, self._monotonic() - self._inicio)
        self._inicio = self._monotonic()
        self._persistir()

    def guardar(self, clase, confianza='', fecha_adquisicion_vhr='', fuente_vhr='',
                proveedor_vhr='', resolucion_vhr_m='', vhr_release='', componentes='', segunda_clase='',
                macroclase='', cobertura_dominante_pct='', causa_abstencion='', notas='',
                vhr_identificador='', vhr_url_consultada='', segunda_fraccion_pct='', estado_temporal=''):
        if clase not in CLASES_19C:
            raise ValueError('clase fuera de taxonomía 19C')
        if confianza not in CONFIANZAS_19C:
            raise ValueError('confianza debe ser alta, media o baja')
        if fuente_vhr != 'Sin evidencia VHR' and not fecha_adquisicion_vhr:
            raise ValueError('registre la fecha de adquisición VHR, no solo el release')
        if 'Wayback' in fuente_vhr and not (vhr_identificador.strip() and vhr_url_consultada.strip()):
            raise ValueError('registre el identificador y URL de la escena Wayback consultada')
        if fecha_adquisicion_vhr:
            try:
                date.fromisoformat(fecha_adquisicion_vhr)
            except ValueError as error:
                raise ValueError('fecha de adquisición VHR debe ser YYYY-MM-DD') from error
        if segunda_clase and segunda_clase not in CLASES_19C[:9]:
            raise ValueError('segunda_clase debe ser una clase Dynamic World')
        pct, pct_segunda = validar_rubrica_19c(clase, cobertura_dominante_pct, segunda_clase,
                                               segunda_fraccion_pct, estado_temporal)
        if resolucion_vhr_m:
            resolucion = float(resolucion_vhr_m)
            if resolucion <= 0:
                raise ValueError('resolución VHR debe ser positiva')
        else:
            resolucion = ''
        fila = self.filas[self.indice]
        anterior = fila.copy()
        fila.update(codigo_lector=self.lector, clase_real=clase, confianza=confianza, macroclase=macroclase,
                    componentes=componentes, segunda_clase=segunda_clase,
                    cobertura_dominante_pct=pct if pct is not None else '',
                    segunda_fraccion_pct=pct_segunda if pct_segunda is not None else '',
                    estado_temporal=estado_temporal, fuente_vhr=fuente_vhr,
                    fecha_adquisicion_vhr=fecha_adquisicion_vhr,
                    proveedor_vhr=proveedor_vhr, resolucion_vhr_m=resolucion, vhr_release=vhr_release,
                    vhr_identificador=vhr_identificador.strip(), vhr_url_consultada=vhr_url_consultada.strip(),
                    causa_abstencion=causa_abstencion, notas=notas,
                    segundos=float(fila['segundos'] or 0) + max(0.0, self._monotonic() - self._inicio))
        try:
            self._persistir()
        except Exception:
            fila.update(anterior)
            raise
        self._inicio = self._monotonic()


def lanzar_etiquetador(directorio=None, cache=None, zoom_max=17):
    """Muestra los controles en Jupyter; no accede a tablas maestras."""
    import ipywidgets as w
    from IPython.display import display, clear_output

    raiz = Path(__file__).resolve().parents[2]
    directorio = Path(directorio) if directorio is not None else raiz / 'data/reference/validacion'
    cache = Path(cache) if cache is not None else raiz / 'data/interim/validacion/teselas'
    cache.mkdir(parents=True, exist_ok=True)
    ejecutor = ThreadPoolExecutor(max_workers=3)
    ejecutor_s2 = ThreadPoolExecutor(max_workers=4)
    with (raiz / 'configs/validacion_puntos.yaml').open(encoding='utf-8') as f:
        config_s2 = yaml.safe_load(f)['sentinel2']
    cache_s2 = raiz / 'data/interim/validacion_s2'
    isla = w.Dropdown(options=['isabela', 'fernandina'], description='Isla')
    estado, aviso, enlace = w.HTML(), w.HTML(), w.HTML()
    barra = w.IntProgress(description='Progreso')
    fuente = w.Dropdown(options=FUENTES, description='Fuente')
    notas = w.Textarea(description='Notas')
    salida = w.Output()
    botones = [w.Button(description=t) for t in ('Anterior', 'Siguiente', 'Siguiente sin etiquetar', 'Borrar etiqueta', 'Reintentar')]
    clases = [w.Button(description=t) for t in ('1 Roca/Lava', '2 Vegetación', '3 Agua', '4 Nube/Indeterminado')]
    actual = {'sesion': None, 'futuros': {}, 'futuros_s2': {}, 's2_visible': False}

    def imagenes(fila):
        return imagen_centrada(float(fila['lon']), float(fila['lat']), zoom_max, cache)

    def iniciar_s2(fila):
        clave = (isla.value, fila['point_id'])
        if clave not in actual['futuros_s2']:
            futuro = ejecutor_s2.submit(compuesto_punto, fila['point_id'], float(fila['lon']),
                                         float(fila['lat']), config_s2, cache_s2)
            actual['futuros_s2'][clave] = futuro
            # Matplotlib y widgets se actualizan en el hilo del kernel, no en el trabajador.
            from IPython import get_ipython
            shell = get_ipython()
            kernel = getattr(shell, 'kernel', None)
            if kernel is not None:
                def terminado(_):
                    def refrescar():
                        s = actual['sesion']
                        if s is not None and (isla.value, s.filas[s.indice]['point_id']) == clave:
                            mostrar()
                    kernel.io_loop.add_callback(refrescar)
                futuro.add_done_callback(terminado)
        return actual['futuros_s2'][clave]

    def precargar(s):
        orden = list(range(s.indice + 1, len(s.filas))) + list(range(s.indice))
        pendientes = [s.filas[i].copy() for i in orden if not s.filas[i]['clase_real']][:3]
        claves = {(isla.value, f['point_id']) for f in pendientes}
        actual['futuros'] = {k: v for k, v in actual['futuros'].items() if k in claves}
        for fila in pendientes:
            clave = (isla.value, fila['point_id'])
            if clave not in actual['futuros']:
                actual['futuros'][clave] = ejecutor.submit(imagenes, fila)
            iniciar_s2(fila)

    def mostrar(_=None):
        s = actual['sesion']
        if s is None:
            return
        fila = s.filas[s.indice]
        n = sum(bool(f['clase_real']) for f in s.filas)
        barra.max, barra.value = len(s.filas), n
        estado.value = f"<b>{html.escape(fila['point_id'])}</b> — {n} / {len(s.filas)} etiquetados — lon {html.escape(fila['lon'])}, lat {html.escape(fila['lat'])} — clase: {html.escape(fila['clase_real'] or 'sin etiquetar')}"
        fuente.value = fila['fuente_vhr'] if fila['fuente_vhr'] in FUENTES else FUENTES[0]
        notas.value = fila['notas']
        url = fila.get('enlace_vhr') or f"https://www.google.com/maps/@?api=1&map_action=map&center={fila['lat']},{fila['lon']}&zoom=19&basemap=satellite"
        enlace.value = f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">Abrir imagen satelital</a>'
        actual['s2_visible'] = False
        with salida:
            clear_output(wait=True)
            try:
                actual['s2_visible'] = False
                clave = (isla.value, fila['point_id'])
                futuro = actual['futuros'].pop(clave, None)
                imagen, z = futuro.result() if futuro else imagenes(fila)
                s2 = leer_cache(fila['point_id'], float(fila['lon']), float(fila['lat']), config_s2, cache_s2)
                cargando = False
                if s2 is None:
                    futuro_s2 = iniciar_s2(fila)
                    if futuro_s2.done():
                        try:
                            s2 = futuro_s2.result()
                        except Exception:
                            s2 = None
                    else:
                        cargando = True
                fig, ejes = plt.subplots(1, 5, figsize=(22, 5), constrained_layout=True)
                lat = float(fila['lat'])
                metros_pixel = 156543.033928 * math.cos(math.radians(lat)) / (2 ** z)
                mitad = imagen.width * metros_pixel / 2
                ejes[0].imshow(imagen, extent=(-mitad, mitad, -mitad, mitad))
                ejes[0].set_title(f'Esri — zoom {z}')
                lado = config_s2['lado_m']
                extent = (-lado / 2, lado / 2, -lado / 2, lado / 2)
                centro = None if s2 is None else tuple(d // 2 for d in s2[1].shape)
                n_obs = 0 if s2 is None else int(s2[1][centro])
                if n_obs:
                    ref, cuenta = s2
                    ndvi, ndwi = indices(ref)
                    for ax, bandas, titulo in zip(ejes[1:3], ((2, 1, 0), (3, 2, 1)), ('RGB natural', 'Infrarrojo')):
                        rgb = np.moveaxis(ref[list(bandas)], 0, -1)
                        ax.imshow(np.clip(np.nan_to_num(rgb) / 0.3, 0, 1) ** (1 / 2.2), extent=extent)
                        ax.set_title(titulo)
                    for ax, valores, titulo, limites in ((ejes[3], ndvi, 'NDVI', (-0.2, 0.8)), (ejes[4], ndwi, 'NDWI', (-0.5, 0.5))):
                        grafico = ax.imshow(valores, extent=extent, cmap='RdYlGn', vmin=limites[0], vmax=limites[1])
                        ax.set_title(titulo)
                        fig.colorbar(grafico, ax=ax, fraction=0.046)
                    y, x = centro
                    medias = [np.nanmean(v[y-1:y+2, x-1:x+2]) for v in (ndvi, ndwi)]
                    fig.supxlabel(f'n_obs en el punto: {n_obs} · NDVI 3×3: {medias[0]:.2f} · NDWI 3×3: {medias[1]:.2f} — índices como ayuda, no como regla')
                    actual['s2_visible'] = True
                else:
                    fig.supxlabel('Sentinel-2 cargando…' if cargando else 'n_obs en el punto: 0 — índices como ayuda, no como regla')
                    for ax, titulo in zip(ejes[1:], ('RGB natural', 'Infrarrojo', 'NDVI', 'NDWI')):
                        ax.set_title(titulo)
                        ax.text(0.5, 0.5, 'cargando…' if cargando else 'sin observación limpia 2024', ha='center', va='center', transform=ax.transAxes, wrap=True)
                        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
                for ax in ejes:
                    ax.add_patch(Rectangle((-15, -15), 30, 30, fill=False, edgecolor='yellow', linewidth=1))
                    ax.plot(0, 0, marker='+', color='yellow', markersize=7)
                    ax.set(xlabel='metros', ylabel='metros')
                fig.suptitle(ATRIBUCION, fontsize=8)
                plt.show()
                aviso.value = ''
            except Exception as error:
                aviso.value = f'<b>No se pudo cargar la imagen: {html.escape(str(error))}. Use Reintentar.</b>'
        precargar(s)

    def cambiar_isla(_=None):
        try:
            actual['sesion'] = SesionEtiquetado(directorio / f'puntos_ciegos_{isla.value}.csv')
            actual['futuros'] = {}
            mostrar()
        except Exception as error:
            actual['sesion'] = None
            aviso.value = f'<b>Error al abrir el archivo: {html.escape(str(error))}</b>'

    def navegar(paso):
        s = actual['sesion']
        if s is not None:
            s.indice = max(0, min(len(s.filas) - 1, s.indice + paso))
            mostrar()

    def siguiente_vacio(_):
        s = actual['sesion']
        if s is not None:
            indice = siguiente_sin_etiquetar(s.filas, s.indice)
            if indice is not None:
                s.indice = indice
            mostrar()

    def guardar(clase):
        try:
            if actual['sesion'] is not None:
                s = actual['sesion']
                s.guardar(clase, fuente.value, notas.value, actual['s2_visible'])
                indice = siguiente_sin_etiquetar(s.filas, s.indice) if clase is not None else None
                if indice is not None:
                    s.indice = indice
                mostrar()
                if clase is not None and indice is None:
                    aviso.value = '<b>Etiquetado completo</b>'
        except Exception as error:
            aviso.value = f'<b>No se pudo guardar: {html.escape(str(error))}</b>'

    botones[0].on_click(lambda _: navegar(-1))
    botones[1].on_click(lambda _: navegar(1))
    botones[2].on_click(siguiente_vacio)
    botones[3].on_click(lambda _: guardar(None))
    def reintentar(_):
        s = actual['sesion']
        if s is not None:
            clave = (isla.value, s.filas[s.indice]['point_id'])
            futuro = actual['futuros_s2'].get(clave)
            if futuro is not None and futuro.done() and futuro.exception() is not None:
                del actual['futuros_s2'][clave]
        mostrar()

    botones[4].on_click(reintentar)
    for numero, boton in enumerate(clases, 1):
        boton.on_click(lambda _, n=numero: guardar(n))
    isla.observe(cambiar_isla, names='value')
    display(w.VBox([isla, estado, barra, w.HTML(ATRIBUCION + '. Esri mezcla fechas: para puntos dudosos abra el enlace o consulte el historial de Google Earth.'), enlace, aviso, salida, w.HBox(clases), fuente, notas, w.HBox(botones)]))
    cambiar_isla()


def lanzar_etiquetador_19c(archivo_ciego, cache=None, cache_s2=None, zoom_max=18):
    """Inicia una lectura humana independiente con panel Wayback y dos ventanas S2."""
    import ipywidgets as w
    from IPython import get_ipython
    from IPython.display import display, clear_output
    from .validacion_sentinel2 import compuesto_temporada

    raiz = Path(__file__).resolve().parents[2]
    archivo_ciego = Path(archivo_ciego)
    sesion = SesionEtiquetado19C(archivo_ciego)
    cache = Path(cache) if cache is not None else raiz / 'data/interim/validacion_19c_piloto/wayback'
    cache_s2 = Path(cache_s2) if cache_s2 is not None else raiz / 'data/interim/validacion_19c_piloto/sentinel2'
    cache.mkdir(parents=True, exist_ok=True)
    cache_s2.mkdir(parents=True, exist_ok=True)
    with (raiz / 'configs/validacion_19c_piloto.yaml').open(encoding='utf-8') as archivo:
        cfg = yaml.safe_load(archivo)
    temporadas = cfg['sentinel2']['ventanas']
    config_s2 = {**cfg['sentinel2'], 'anio': cfg['anio']}
    ejecutor = ThreadPoolExecutor(max_workers=2)
    futuros = {}

    estado, aviso, enlace, metadatos = w.HTML(), w.HTML(), w.HTML(), w.HTML()
    salida = w.Output()
    progreso = w.IntProgress(description='Lecturas')
    clase = w.Dropdown(options=[('Seleccione una clase…', '')] + [(c, c) for c in CLASES_19C], description='Clase', value='')
    confianza = w.Dropdown(options=[('Seleccione…', ''), ('alta', 'alta'), ('media', 'media'), ('baja', 'baja')], description='Confianza', value='')
    macro = w.Dropdown(options=[('', ''), ('water', 'water'), ('vegetation', 'vegetation'), ('built_or_bare', 'built_or_bare')], description='Macroc.')
    componentes = w.Textarea(description='Componentes', placeholder='clase: fracción aproximada; ej. built:70, trees:30')
    segunda = w.Dropdown(options=[('', '')] + [(c, c) for c in CLASES_19C[:9]], description='2ª clase')
    fraccion = w.Text(description='Dominante %')
    segunda_fraccion = w.Text(description='2ª clase %')
    estado_temporal = w.Dropdown(options=[('Seleccione…', ''), ('concordante', 'concordante'),
                                           ('transicion', 'transicion'), ('no_evaluable', 'no_evaluable')],
                                  description='Temporal')
    fuente = w.Dropdown(options=[('Sin evidencia VHR', 'Sin evidencia VHR'),
                                 ('Esri World Imagery Wayback', 'Esri World Imagery Wayback'),
                                 ('Otra imagen VHR', 'Otra imagen VHR')], description='Fuente VHR')
    fecha = w.Text(description='Adquisición', placeholder='YYYY-MM-DD')
    proveedor = w.Text(description='Proveedor')
    resolucion = w.Text(description='Resolución m')
    release = w.Text(description='Release Wayback')
    vhr_identificador = w.Text(description='ID/escena Wayback')
    vhr_url_consultada = w.Text(description='URL escena Wayback')
    causas = ('mezcla', 'fecha_no_resuelta', 'nube_sombra', 'desalineacion',
              'clase_ambigua', 'cambio_temporal', 'sin_evidencia')
    causa = w.Dropdown(options=[('', '')] + [(c, c) for c in causas],
                       description='Abstención')
    notas = w.Textarea(description='Notas')
    boton_guardar = w.Button(description='Guardar y siguiente', button_style='primary')
    anterior = w.Button(description='Anterior')
    siguiente = w.Button(description='Siguiente')
    pendiente = w.Button(description='Siguiente sin etiquetar')
    reintentar = w.Button(description='Reintentar imágenes')
    actual = {'figura': None, 'vhr_visible': False}

    def _futuros_para(fila):
        for temporada, ventana in temporadas.items():
            clave = (fila['point_id'], temporada)
            if clave not in futuros:
                futuros[clave] = ejecutor.submit(compuesto_temporada, fila['point_id'],
                    float(fila['lon']), float(fila['lat']), int(cfg['anio']), temporada,
                    ventana, config_s2, cache_s2)
                futuro = futuros[clave]
                shell = get_ipython()
                kernel = getattr(shell, 'kernel', None) if shell else None
                if kernel is not None:
                    futuro.add_done_callback(lambda _, key=clave: kernel.io_loop.add_callback(mostrar))

    def _cargar_campos(fila):
        valores = {'clase': fila['clase_real'], 'confianza': fila['confianza'],
                   'macro': fila['macroclase'], 'componentes': fila['componentes'],
                   'segunda': fila['segunda_clase'], 'fraccion': fila['cobertura_dominante_pct'],
                   'segunda_fraccion': fila['segunda_fraccion_pct'], 'estado_temporal': fila['estado_temporal'],
                   'fuente': fila['fuente_vhr'], 'fecha': fila['fecha_adquisicion_vhr'],
                   'proveedor': fila['proveedor_vhr'], 'resolucion': fila['resolucion_vhr_m'],
                   'release': fila['vhr_release'], 'vhr_identificador': fila['vhr_identificador'],
                   'vhr_url_consultada': fila['vhr_url_consultada'],
                   'causa': fila['causa_abstencion'], 'notas': fila['notas']}
        for nombre, valor in valores.items():
            widget = locals_widget[nombre]
            opciones = [op[1] if isinstance(op, tuple) else op for op in widget.options] if isinstance(widget, w.Dropdown) else []
            if not isinstance(widget, w.Dropdown) or valor in opciones:
                widget.value = valor
            elif isinstance(widget, w.Dropdown):
                widget.value = opciones[0]
            else:
                widget.value = valor

    locals_widget = {'clase': clase, 'confianza': confianza, 'macro': macro, 'componentes': componentes,
                     'segunda': segunda, 'fraccion': fraccion, 'segunda_fraccion': segunda_fraccion,
                     'estado_temporal': estado_temporal, 'fuente': fuente, 'fecha': fecha,
                     'proveedor': proveedor, 'resolucion': resolucion, 'release': release,
                     'vhr_identificador': vhr_identificador, 'vhr_url_consultada': vhr_url_consultada,
                     'causa': causa, 'notas': notas}

    def mostrar(_=None):
        fila = sesion.filas[sesion.indice]
        hechas = sum(bool(f['clase_real']) for f in sesion.filas)
        progreso.max, progreso.value = len(sesion.filas), hechas
        estado.value = (f"<b>{html.escape(fila['point_id'])}</b> · {html.escape(fila['isla'])} · "
                        f"2024 · {sesion.indice + 1}/{len(sesion.filas)} · lector {sesion.lector}")
        _cargar_campos(fila)
        link = html.escape(fila['enlace_wayback'], quote=True)
        enlace.value = (f'<a href="{link}" target="_blank" rel="noopener noreferrer">Abrir Wayback centrado en el punto</a> '
                        '· compare la escena histórica elegida con el panel Esri actual, que es solo contexto; registre URL/ID y fecha de adquisición real.')
        _futuros_para(fila)
        with salida:
            clear_output(wait=True)
            try:
                imagen, zoom = imagen_centrada(float(fila['lon']), float(fila['lat']), zoom_max, cache)
                fig, ejes = plt.subplots(3, 3, figsize=(20, 13), constrained_layout=True)
                ejes = ejes.ravel()
                latitud = float(fila['lat'])
                metros_pixel = 156543.033928 * math.cos(math.radians(latitud)) / (2 ** zoom)
                mitad = imagen.width * metros_pixel / 2
                ejes[0].imshow(imagen, extent=(-mitad, mitad, -mitad, mitad))
                ejes[0].set_title(f'Esri World Imagery · solo contexto · zoom {zoom}')
                ejes[0].text(.02, .02, 'Fecha de adquisición no garantizada', color='white', transform=ejes[0].transAxes,
                             bbox={'facecolor': 'black', 'alpha': .7, 'pad': 3})
                resumen_escenas = []
                for indice, (temporada, ventana) in enumerate(temporadas.items()):
                    inicio = 1 + indice * 4
                    clave = (fila['point_id'], temporada)
                    futuro = futuros.get(clave)
                    resultado = None
                    if futuro and futuro.done():
                        try:
                            resultado = futuro.result()
                        except Exception as error:
                            resumen_escenas.append(f'{temporada}: error {html.escape(str(error))}')
                    if resultado:
                        ref, nobs, escenas = resultado['reflectancia'], resultado['n_obs'], resultado['escenas']
                        fecha_ids = '<br>'.join(f"{html.escape(s.get('datetime') or 'fecha desconocida')} · {html.escape(s['id'])}" for s in escenas)
                        resumen_escenas.append(f'<b>{html.escape(temporada)}</b>: {fecha_ids or "sin escenas"}')
                        ndvi, ndwi = indices(ref)
                        panels = ((np.moveaxis(ref[[2, 1, 0]], 0, -1), 'RGB natural', None),
                                  (np.moveaxis(ref[[3, 2, 1]], 0, -1), 'Infrarrojo', None),
                                  (ndvi, 'NDVI', ('RdYlGn', -0.2, 0.8)),
                                  (ndwi, 'NDWI', ('BrBG', -0.5, 0.5)))
                        for ax, (img, titulo, escala) in zip(ejes[inicio:inicio + 4], panels):
                            if escala:
                                grafico = ax.imshow(img, extent=(-320, 320, -320, 320), cmap=escala[0], vmin=escala[1], vmax=escala[2])
                                fig.colorbar(grafico, ax=ax, fraction=.045)
                            else:
                                ax.imshow(np.clip(np.nan_to_num(img) / .3, 0, 1) ** (1 / 2.2), extent=(-320, 320, -320, 320))
                            y, x = (d // 2 for d in nobs.shape)
                            ax.set_title(f'{temporada}: {titulo} · n_obs centro={int(nobs[y, x])}')
                    else:
                        futuro_activo = bool(futuro and not futuro.done())
                        resumen_escenas.append(f'<b>{html.escape(temporada)}</b>: ' + ('cargando' if futuro_activo else 'sin observaciones limpias'))
                        for ax, titulo in zip(ejes[inicio:inicio + 4], ('RGB natural', 'Infrarrojo', 'NDVI', 'NDWI')):
                            ax.text(.5, .5, 'cargando…' if futuro_activo else 'sin observaciones', ha='center', va='center', transform=ax.transAxes)
                            ax.set_title(f'{temporada}: {titulo}')
                    for ax in ejes[inicio:inicio + 4]:
                        ax.add_patch(Rectangle((-15, -15), 30, 30, fill=False, edgecolor='yellow', linewidth=1))
                        ax.plot(0, 0, marker='+', color='yellow', markersize=6)
                        ax.set(xlabel='metros', ylabel='metros')
                ejes[0].add_patch(Rectangle((-15, -15), 30, 30, fill=False, edgecolor='yellow', linewidth=1))
                ejes[0].plot(0, 0, marker='+', color='yellow', markersize=7)
                ejes[0].set(xlabel='metros', ylabel='metros')
                fig.suptitle('Fotointerpretación ciega · Dynamic World v3 y predicciones no se muestran')
                display(fig)
                plt.close(fig)
                metadatos.value = '<br>'.join(resumen_escenas)
                aviso.value = ''
            except Exception as error:
                aviso.value = f'<b>Falló una imagen; se puede anotar con evidencia disponible o abstenerse:</b> {html.escape(str(error))}'
                metadatos.value = ''

    def mover(indice):
        sesion.registrar_tiempo()
        sesion.indice = max(0, min(len(sesion.filas) - 1, indice))
        mostrar()

    def guardar(_):
        try:
            if not clase.value or not confianza.value:
                raise ValueError('Seleccione clase y confianza antes de guardar')
            sesion.guardar(clase.value, confianza.value, fecha.value.strip(), fuente.value,
                           proveedor.value.strip(), resolucion.value.strip(), release.value.strip(),
                           componentes.value.strip(), segunda.value, macro.value,
                           fraccion.value.strip(), causa.value, notas.value.strip(),
                           vhr_identificador.value.strip(), vhr_url_consultada.value.strip(),
                           segunda_fraccion.value.strip(), estado_temporal.value)
            siguiente_indice = siguiente_sin_etiquetar(sesion.filas, sesion.indice)
            if siguiente_indice is None:
                aviso.value = '<b>Lectura completa. El archivo de este lector queda separado.</b>'
                mostrar()
            else:
                sesion.indice = siguiente_indice
                mostrar()
        except Exception as error:
            aviso.value = f'<b>No se guardó:</b> {html.escape(str(error))}'

    def pendiente_click(_):
        indice = siguiente_sin_etiquetar(sesion.filas, sesion.indice)
        mover(sesion.indice if indice is None else indice)

    def reintentar_imagenes(_):
        fila = sesion.filas[sesion.indice]
        for temporada in temporadas:
            clave = (fila['point_id'], temporada)
            futuro = futuros.get(clave)
            if futuro is not None and futuro.done() and futuro.exception() is not None:
                del futuros[clave]
        mostrar()

    anterior.on_click(lambda _: mover(sesion.indice - 1))
    siguiente.on_click(lambda _: mover(sesion.indice + 1))
    pendiente.on_click(pendiente_click)
    boton_guardar.on_click(guardar)
    reintentar.on_click(reintentar_imagenes)
    instrucciones = w.HTML(
        '<b>Rúbrica 79:</b> clase dominante solo si cubre ≥60% de la huella; registre el componente secundario y marque mixto si ocupa ≥20%. '
        'Si no se resuelve el dominante, use mixto sin dominante o indeterminado según evidencia. Cambio real de dominante entre ventanas relevantes de 2024 = transición/indeterminado. '
        'El panel Esri World Imagery es solo contexto sin fecha garantizada. Abra Wayback y compare la escena seleccionada; registre ID/URL de escena, fecha real de adquisición, proveedor, resolución y release. '
        'La fecha de publicación no sustituye la adquisición. Sin evidencia VHR utilizable, elija Sin evidencia VHR y absténgase cuando corresponda. '
        'Sentinel-2 muestra ventanas calida y garua con fechas/IDs STAC, RGB, infrarrojo, NDVI y NDWI; son evidencia auxiliar y no reglas de umbral. '
        'Las predicciones del estudiante y Dynamic World permanecen ocultas. Registre mezcla, confianza, causa y componentes; absténgase ante evidencia insuficiente.')
    display(w.VBox([estado, progreso, enlace, instrucciones, salida, metadatos, aviso,
                    w.HBox([clase, confianza, macro, segunda, fraccion, segunda_fraccion, estado_temporal]),
                    w.HBox([fuente, fecha, proveedor, resolucion, release]),
                    w.HBox([vhr_identificador, vhr_url_consultada]),
                    componentes, causa, notas,
                    w.HBox([anterior, siguiente, pendiente, reintentar, boton_guardar])]))
    mostrar()
    return sesion
