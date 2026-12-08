# Etapa 1b — Registro del diseño

**Estado: REGISTRADO.** Fecha: 2026-12-02. Actualizado en FASE 0: DV1 y DV2 (§14). Los hashes (§12) se regeneran al actualizar el YAML.
Fuente de verdad de los valores numéricos: `configs/stage1b.yaml`. Si este texto y el YAML difieren, manda el YAML y se anota una desviación.
Borradores anteriores conservados: `16-etapa1b-registro-BORRADOR.md` (v1), `-v2.md`, `-v3.md`.

**Reglas de este registro**
1. Los valores de este documento se fijan antes de ejecutar la etapa 1b.
2. Cualquier cambio durante la ejecución se anota en **Desviaciones** con fecha y motivo. No se corrige en silencio.
3. Lo que no tiene fuente o no se pudo comprobar se declara en **Vacíos declarados**. Si se usa un valor por convención, se marca "elegido por convención".
4. La etapa 1 (`results/stage1_sc/`, `configs/base.yaml`, `src/run_stage1.py`) no se modifica.
5. El punto de control está en §10: no se toca la prueba de San Cristóbal 2024–2025 ni los bloques de evaluación de Isabela sin aprobación de Carlos Castro.

---

## 1. Pregunta y alcance

¿Un modelo entrenado con etiquetas de un teacher no supervisado (HDBSCAN) en San Cristóbal transfiere la cobertura de suelo/roca, vegetación y agua a Isabela, con pocas muestras etiquetadas?

Hipótesis:
- **H1 (teacher):** el teacher HDBSCAN tiene una estructura estable en San Cristóbal. Criterio en §4.5.
- **H2 (calibración):** el MLP sobre las etiquetas del teacher iguala o supera al piso (agua por regla, vegetación por Otsu sobre NDVI) en la prueba 2024 de San Cristóbal contra Esri.
- **H3 (transferencia):** la adaptación no supervisada (escenario C) supera al zero-shot (escenario A) en Isabela 2024.

Si H1 no se cumple, el pipeline continúa y el resultado se etiqueta como descriptivo (§4.6).

## 2. Datos

| Elemento | Valor registrado | Fuente |
|---|---|---|
| Sensor | Landsat 8 y 9, Collection 2 Level-2 (reflectancia de superficie) | `configs/stage1b.yaml` (`composicion`) |
| Bandas | SR_B2 a SR_B7 (6 bandas) | ídem |
| Escala | DN × 0,0000275 − 0,2 | ídem; igual que la etapa 1 |
| Máscara | QA como en `src/darwinet/exportar_gee.py` (`mascara_qa`) | ídem |
| Estadístico | Mediana por píxel, temporada y año; `n_obs` = conteo de observaciones válidas | ídem |
| Temporada cálida | **1 feb – 31 may**. Enero queda fuera de ambas temporadas | Decisión D2 de `docs/plans/decisiones-datos.md` (2026-12-01) |
| Temporada garúa | 1 jun – 31 dic | Propuesta original; sin cambio |
| Años exportados | 2014–2026 (52 compuestos: 13 años × 2 temporadas × 2 islas). Exportados 36 (2017–2025); pendientes 16 (2014–2016 y 2026) | §3; DV1 |
| Variables por píxel | 12 (6 bandas × 2 temporadas) | — |
| Mínimo de observaciones | ≥ 3 válidas por píxel, temporada y año. Por debajo, el píxel queda faltante ese año: sin imputación, fuera del entrenamiento y de la evaluación de ese año | Decisión v3 §2 |
| Tierra | DEM `COPERNICUS/DEM/GLO30_2024_1` > 0 m | Decisión final del plan de 2026-12-02 (migración del DEM). La etapa 1 usó `cop-dem-glo-30`: diferencia declarada |
| Agua | Regla MNDWI > 0, con MNDWI = (SR_B3 − SR_B6)/(SR_B3 + SR_B6). Píxeles de agua por regla fuera de la muestra y de HDBSCAN | Xu (2006); umbral 0 elegido por convención (Vacíos) |
| Vegetación / no vegetación | Otsu (1979) sobre NDVI de los píxeles de entrenamiento, sin etiquetas. Se elimina el umbral fijo de NDVI | Pendiente resuelto (Carlos, 2026-12-02) |
| Referencia de nombrado | ESA WorldCover 2021 (`esa-worldcover`, v200), solo en bloques de entrenamiento | §5 |
| Referencia de evaluación | Esri `io-lulc-annual-v02` vía Planetary Computer, 2017–2024 (2025 no tiene teselas: `results/stage1b_mediciones/G1_esri_planetary_computer.csv`) | §8 |
| Referencia complementaria | Dynamic World `GOOGLE/DYNAMICWORLD/V1` (Sentinel-2, 10 m). Regla (DV3): por píxel y año, clase más frecuente entre las etiquetas de las escenas válidas, sin umbral de probabilidad. La regla DV2 (media de probabilidades ≥ 0,5) dejaba solo 15–23 % de la tierra. Macroclases: water → agua; trees, grass, flooded_vegetation, crops, shrub_and_scrub → vegetación; bare → suelo/roca; built, snow_and_ice → sin dato. Las nubes no son clase: los píxeles enmascarados no cuentan. Reducción a 30 m por vecino más cercano en la medición; la mayoría 5/9 queda solo para Esri. Uso: San Cristóbal 2025, que no tiene Esri | §8; DV2 y DV3; V13 |

**Cobertura de observaciones.** Las mediciones previas de cobertura (G4, G6) usaron ene–may para la temporada cálida. **Este registro fija feb–may.** Esas tablas se volverán a medir con feb–may antes del punto de control (§10). Ver Correcciones previas.

## 3. Años y particiones

### 3.1 Años

| Uso | Años | Notas |
|---|---|---|
| Entrenamiento SC | **2014, 2015, 2016, 2017, 2018, 2019, 2020, 2022** | Estandarización, PCA, HDBSCAN, MLP, KNN, XGBoost, nombrado. Ampliado en DV1 (incluye El Niño 2015–16). El YAML se actualiza en el paso 3 |
| Excluido de entrenamiento y PCA | **2021** | Cifra previa de pérdida de tierra con ene–may, retirada; se remide con feb–may (§13.1). Solo reporte de cobertura (decisión final de 2026-12-02) |
| Validación SC | 2023 | Selección de rejillas y parada temprana. Año con El Niño (V7 en §11) |
| Prueba SC con Esri | **2024** | Evaluación final, una sola vez. El Niño terminó en mayo de 2024 (V7) |
| Aplicación 2026 | 2026 | Sin métricas (DV1). Garúa 2026 incompleta: fecha de última escena pendiente de exportar |
| Prueba SC descriptiva | 2025 | **Sin referencia Esri** (no hay teselas). Reporte descriptivo de cobertura y de concordancia con el teacher; no es validación |
| Isabela adaptación | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2022 | Mismo criterio que SC: 2021 excluido (DV1) |
| Isabela evaluación | 2024 | Única evaluación de transferencia |

### 3.2 Particiones espaciales de San Cristóbal

- Bloques cuadrados de **1.920 m** anclados al origen de EPSG:32716, como en la etapa 1.
- Asignación por bloque con `split.partition_map`, semilla **0**, fracciones **0,6 / 0,2 / 0,2** (entrenamiento, validación, prueba). Mismo resultado que la etapa 1: `results/stage1_sc/partition.tif`.
- **Franja primaria: 300 m.** Sensibilidad: **1.500 m**, reportada junto a la primaria.
- **Zona de muestreo:** tierra más una franja marina de **300 m** (`coastal_zone`) intersectada con la máscara válida (`valid_mask`), igual que la etapa 1 (decisión D5 de `docs/plans/decisiones-datos.md`, 2026-12-01). Son 616.929 píxeles.
- Bloques de SC congelados: **113 entrenamiento, 33 validación, 42 prueba**. Coinciden con `results/stage1b_mediciones/M5_bloques_sc.csv` y reproducen `results/stage1_sc/partition.tif` pixel a pixel (verificado en el congelado).
- Partición congelada en `results/stage1b_registro/particiones_sc.csv` (ver §12).

### 3.3 Particiones de Isabela

- Bloques de 1.920 m en EPSG:32715 (zona de Isabela), anclados al origen de esa zona.
- Un bloque cuenta si **≥ 50 %** de su área cae dentro del AOI (`data/reference/aoi_isabela.geojson`, área 4.708,0 km²).
- Asignación con semilla **0** y fracciones **0,6 / 0,4** → adaptación / evaluación.
- **Conteo geométrico congelado (2026-12-02):** 1.441 bloques tocan el AOI; 1.278 tienen ≥ 50 % de su área dentro del AOI; reparto **781 adaptación / 497 evaluación**.
- Conteo previo, medido con fracción de tierra por GEE: 1.445 / 1.285 / 771 / 514. **Difiere del congelado:** se usa el geométrico, que es el que define el registro. La diferencia se anota en Desviaciones (D1, §14).
- Franja de 300 m entre adaptación y evaluación.

**Límite declarado.** La autocorrelación de NIR, SWIR1 y SWIR2 supera 6 km y no la explica la altitud (`results/stage1b_mediciones/G8_variograma_residuos_altitud.json`). Una franja de 300 m no la cubre. La independencia espacial se apoya en Isabela; San Cristóbal se trata como evaluación de sensibilidad.

## 4. Teacher (HDBSCAN)

### 4.1 Muestra y reducción

- **Entrenamiento de píxeles:** 30.000 filas píxel-año por año de entrenamiento, muestreo aleatorio en bloques de entrenamiento con semilla fija (como la etapa 1). Solo filas con ≥ 3 observaciones en ambas temporadas.
- **Estandarización y PCA:** ajustados solo con las filas de entrenamiento. PCA con **95 %** de varianza (5 componentes medidos con feb–may en G6b, `results/stage1b_mediciones/G6b_pca_feb_may.json`. La medición anterior G6, con ene–may, queda superada).
- **Muestra de descubrimiento:** 4.000 filas estratificadas por bloque, semillas **0, 1, 2, 3, 4**.
- **Muestra común para ARI:** 4.000 filas con semilla **999**. Todas las corridas predicen sobre ella.

### 4.2 Búsqueda

- NSGA-II (pymoo), **población 24, generaciones 15** (igual que `run_stage1`). `configs/base.yaml` dice 40/30 y no se usó: ver Correcciones previas.
- Espacio: `min_cluster_size` ∈ [5, 60], `min_samples` ∈ [1, 30], `cluster_selection_epsilon` ∈ [0, 1], método ∈ {leaf, eom}.
- Objetivos: **maximizar DBCV canónica**, **minimizar fracción de ruido**. La DBCV de búsqueda es una **métrica ruidosa** y se declara como tal.
- Soluciones con menos de **3 clústeres** no son factibles (como en la etapa 1).
- **25 corridas:** 5 semillas NSGA × 5 muestras de descubrimiento.

### 4.3 Orden de filas

Antes de cualquier llamada a HDBSCAN o a `validity_index`, las filas se ordenan con `np.lexsort` (orden canónico). Motivo: `validity_index` depende del orden de filas por la tolerancia `isclose` (diagnóstico en `results/stage1b_diagnostico_dbcv/`; canónico da DBCV −0,03973 e idéntico en 10 permutaciones).

### 4.4 Estabilidad y elección por corrida

- **Estabilidad:** 100 remuestreos con reemplazo de la muestra de descubrimiento, reajuste, y similitud de Jaccard máxima con los clústeres originales. Un clúster se conserva si su media es **≥ 0,6** (Hennig, 2007). El umbral 0,6 es una convención (Vacíos).
- **Elección por corrida:** entre las soluciones del frente de Pareto, la de **mayor ARI mediano** frente a las soluciones de las demás corridas, calculado sobre la muestra común (§4.1).
- **Desempate:** menor fracción de ruido; después, orden lexicográfico de parámetros. Nunca por orden de filas.

### 4.5 Criterio de validez del teacher (fijado antes de ver resultados)

| Criterio | Métrica | Regla |
|---|---|---|
| **1 (decide)** | DBCV canónica de las 25 soluciones elegidas | **Mediana > 0** |
| 2 | ARI mediano entre las soluciones elegidas | ≥ 0,5 (convención) |
| Secundaria | `relative_validity_` | Se reporta; no decide |
| Sensibilidad | DBCV canónica media sobre 20 permutaciones (semillas 200–219), ruido incluido en n | Se reporta; no decide. Coste ≈ 15 min |

Referencia de la métrica: Moulavi et al. (2014). La implementación es `hdbscan.validity.validity_index` sobre orden canónico. **No es una reimplementación sin la tolerancia `isclose`** (vacío declarado).

**Aviso antes de ejecutar.** Con la solución oficial de la etapa 1 en orden canónico, la DBCV es **−0,0397**. Eso no prueba que el criterio vaya a fallar con las 25 soluciones de 1b, pero el valor de referencia está por debajo del umbral.

### 4.6 Continuidad

Si el teacher no cumple el criterio 1, el resultado se reporta como **negativo**, y el pipeline continúa igual (nombrado, MLP, comparaciones, evaluación e Isabela). Todo se etiqueta como **"teacher no validado; resultados descriptivos"**. El criterio decide qué se puede afirmar, no si se continúa.

## 5. Nombrado y macroclases

- Clúster nombrado con la clase WorldCover 2021 si **≥ 60 %** de sus píxeles de referencia pertenecen a esa clase. Referencia pura: pureza 0,9, como en la etapa 1.
- Nombrado solo con bloques de entrenamiento (SC) y con bloques de adaptación (Isabela).
- Clúster sin nombre: clase propia **"sin nombre k"** en el MLP; **"sin respuesta"** en evaluación.
- Macroclases: ver `configs/stage1b.yaml` (`macroclases`).
  - WorldCover: 10, 20, 30, 40, 95 → vegetación; 60 → suelo/roca; 80 → agua; 50, 70, 90, 100 → sin dato (sin cambio respecto de `base.yaml`).
  - Esri: 1 → agua; 2, 4, 5, 11 → vegetación; 8 → suelo/roca; 7, 9, 10 → sin dato.
  - **Cambio respecto de `base.yaml`:** Esri 4 (vegetación inundada) pasa de sin dato a vegetación. Coherente con WorldCover 95 (manglar) → vegetación.
- **Regla previa:** si después de la máscara de agua quedan **menos de 2 clases nombradas aprendidas** (sin contar "sin nombre k"), el MLP se entrena igual, pero el resultado se reporta como **limitado** y no se reinterpreta.

## 6. Modelos

### 6.1 MLP
- Entradas: 12 variables estandarizadas. Salidas: suelo/roca, vegetación, sin nombre k.
- Etiquetas blandas del teacher. Agua por regla, fuera del entrenamiento.
- Rejilla de **36** configuraciones: capas {(64,32), (128,64), (32,16)} × dropout {0; 0,1; 0,3} × tasa {1e-3; 3e-4} × decaimiento {1e-4; 1e-2}.
- Selección: pérdida blanda contra las etiquetas del teacher en **validación 2023**. Esri y WorldCover no intervienen.
- Épocas máximas 60, paciencia 8, pesos de clase inversos a la frecuencia con tope 10 (convención).
- Final: 5 semillas; media y desviación.

### 6.2 KNN y XGBoost (equidad de rejilla)
- **KNN:** k ∈ {3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 31, 37, 41, 51, 61, 71, 101} × pesos {uniform, distance} = 36.
- **XGBoost:** profundidad ∈ {3, 4, 5, 6} × tasa ∈ {0,03; 0,05; 0,1} × árboles ∈ {100, 200, 400} = 36.
- Mismas etiquetas del teacher y mismo criterio de validación 2023.
- La etapa 1 entrenó KNN y XGBoost sin rejilla (k=5; 300 árboles, profundidad 6, tasa 0,1). Se declara la diferencia.

### 6.3 Techo supervisado con Esri
- MLP con la misma rejilla de 36 y la misma arquitectura, entrenado con **Esri 2017–2020 y 2022** en los bloques de entrenamiento. Selección en validación 2023 con Esri.

## 7. Piso
- Agua: regla MNDWI > 0.
- Vegetación / no vegetación: Otsu (1979) sobre NDVI de los píxeles de entrenamiento, sin etiquetas.
- Suelo/roca: el resto.

## 8. Evaluación final (una sola vez, tras el punto de control)
- **San Cristóbal 2024:** bloques de prueba, contra Esri a nivel de macroclases. Clases no cubiertas y agua por regla se reportan aparte.
- **San Cristóbal 2025:** descriptivo. Sin referencia Esri. Referencia complementaria: Dynamic World (DV2), con su cobertura medida antes del punto de control.
- **Isabela 2024:** bloques de evaluación, contra Esri a nivel de macroclases.
- Métricas: recall y F1 por clase, matriz de confusión, balanced accuracy, cobertura (fracción de píxeles con respuesta), IC por bootstrap de bloques (1.000 remuestreos, semilla 0).
- WorldCover no se usa en la evaluación final.
- Reporte de cobertura por año y temporada (la cifra previa de pérdida de observaciones de San Cristóbal en 2024 se midió con ene–may y se retira hasta remedirla con feb–may).

## 9. Transferencia a Isabela (año 2024, mismos bloques de evaluación)
- **A — zero-shot:** MLP de San Cristóbal aplicado a Isabela.
- **B — desconocidos:** ruido o probabilidad máxima < 0,5, marcados "sin respuesta" (umbral 0,5: convención).
- **C — adaptación no supervisada (principal):** HDBSCAN sobre desconocidos de bloques de adaptación (2017–2020 y 2022), nombrado con WorldCover 2021 de Isabela en esos bloques, ajuste fino con 80 % Isabela y 20 % réplica de SC, 20 épocas, tasa 1e-4 (convención).
- **D — few-shot:** k ∈ {10, 20, 50, 100} muestras por clase de WorldCover 2021 de Isabela, solo en bloques de adaptación, 5 extracciones por k. Nunca de Esri. Si no hay píxeles suficientes, se reporta como no alcanzable.
- **Contrastes:** C − A; D − A por k; C frente a D por k.

## 10. Punto de control

**Antes de tocar la prueba de San Cristóbal 2024–2025 y los bloques de evaluación de Isabela, la ejecución se detiene.** El reporte incluye:
1. Resultado del criterio 1 del teacher y de los criterios secundarios.
2. Clústeres encontrados y sus nombres (WorldCover 2021, pureza por clúster).
3. Configuración elegida de cada rejilla (MLP, KNN, XGBoost, techo Esri).
4. Métricas de validación 2023.
5. Cobertura por año y temporada, con la nueva medición feb–may.

Con el visto bueno de Carlos Castro se ejecutan la evaluación final y la transferencia A, B, C y D, una sola vez.

## 11. Vacíos declarados

| # | Tema | Estado | Tratamiento |
|---|---|---|---|
| V1 | MNDWI > 0 como umbral de agua | Fuente Xu (2006) verificada en metadatos; **el umbral 0 no se verificó en el texto completo** | Elegido por convención |
| V2 | Umbral de Jaccard 0,6 | Fuente Hennig (2007) verificada en metadatos; **el valor sugerido por el artículo no se verificó** | Elegido por convención |
| V3 | Criterio 2 (ARI ≥ 0,5) | Sin fuente | Elegido por convención |
| V4 | Reimplementación de DBCV sin `isclose` | No hecha | **Vacío.** Se usa `hdbscan.validity.validity_index` |
| V5 | Páginas y autores de Moulavi et al. (2014) | DOI y título verificados; páginas 839–847 y lista de autores **no verificadas** | Citar con lo verificado; completar antes del paper |
| V6 | DOI de Otsu (1979) y de Hennig (2007) | **No verificados** | Usar identificadores de editor verificados |
| V7 | Fuentes de El Niño | NASA "El Niño Exits": **verificada por Carlos Castro (2026-12-02)**; inicio de señales en mayo de 2023, pico en nov–dic de 2023, fin en mayo de 2024. NOAA/Climate.gov: inicio en junio de 2023, coherente; ONI ≈ 2,0 en NDJ 2023–2024 **sigue como extracto** | Citada la NASA. Ver `docs/literatura/1b-referencias-metodos.md` |
| V8 | Efecto de El Niño sobre la nubosidad de Galápagos | Sin fuente primaria local | **Vacío declarado.** Solo se usa como riesgo de la prueba temporal |
| V9 | Pesos de clase en MLP (tope 10), épocas de ajuste fino de C | Sin fuente | Elegido por convención |
| V10 | Tamaño de la rejilla y umbral de agua 0 del piso | — | Ver V1 |
| V11 | Escala en paralelo y espacio en disco | Disco: 126 GB libres (medido). CPU: 16 núcleos, 14 GB RAM (medido) | Medido; no bloquea |
| V12 | Número exacto de píxeles de entrenamiento resultantes | Depende de NA por la regla ≥ 3 | Se reporta tras el muestreo |
| V13 | Dynamic World como referencia: sensor Sentinel-2 distinto de Landsat; empates de la moda resueltos por GEE (valor menor); reducción a 30 m por vecino más cercano | Sin fuente verificada en el texto completo | Elegido por convención (DV3) |

## 12. Hashes y congelado

Ubicación: `results/stage1b_registro/hashes.json`. Incluye SHA-256 de:
- `docs/plans/16-etapa1b-registro.md`
- `configs/stage1b.yaml`
- `results/stage1b_registro/particiones_sc.csv` y `particiones_isabela.csv`
- `data/reference/aoi_san_cristobal.geojson` y `aoi_isabela.geojson`
- `results/stage1_sc/partition.tif` (referencia de la etapa 1)
- `docs/literatura/1b-referencias-metodos.md`

Las particiones se congelan como lista de bloques con su grupo. Una vez congeladas, no cambian.

## 13. Correcciones previas al registro

Hallazgos de la preparación, antes de cualquier ejecución:

1. **Ventana cálida.** G4 y G6 usaron ene–may. La decisión D2 fija feb–may. Hay que volver a medir G4 y G6 con feb–may. El valor de la tabla de §2 de v3 queda superado.
2. **Área de Isabela.** Medida en EPSG:32716 daba 4.728,6 km²; en la zona correcta, EPSG:32715, da **4.708,0 km²**, igual que el registro de la delegación del 2026-12-01. `configs/base.yaml` dice 4.600 km²; no se usa.
3. **Conteo de bloques de Isabela.** Las cifras 1.445 / 1.285 / 771 / 514 se midieron con fracción de tierra por GEE y área de 4.728,6 km². Recalculadas geométricamente en EPSG:32715 dan 1.441 / 1.278 / 781 / 497. La diferencia está en D1 (§14).
4. **Población y generaciones de NSGA-II.** `configs/base.yaml` dice 40/30; la etapa 1 usó 24/15. Se registra 24/15.
5. **`decisiones-datos.md`.** Corregido el 2026-12-02: la etapa 1 no usa Esri; el año 2023 del compuesto local se verificó con GEE y no se eligió para coincidir con Esri; 2025 no tiene teselas Esri.
6. **Fuentes de El Niño.** Siguen como extracto (V7).

## 14. Desviaciones

Cada entrada: fecha, valor registrado, valor usado, motivo, quién lo aprobó.

**D1 — 2026-12-02 — Conteo de bloques de Isabela.**
- Registrado (referencia previa, medida con GEE): 1.445 tocan / 1.285 con ≥ 50 % / 771 adaptación / 514 evaluación.
- Usado (congelado): 1.441 / 1.278 / 781 / 497. Definición geométrica del §3.3.
- Motivo: el conteo previo usó la fracción de tierra de GEE y un área de AOI de 4.728,6 km² en la zona UTM equivocada. El conteo geométrico es el que define el registro. Los números de §3.3 de la versión anterior son referencia, no el registro.
- Aprobación: aprobada por Carlos Castro (plan de FASE 0, 2026-12-02). Se aplica el congelado tal como está.

**D2 — 2026-12-02 — Zona de muestreo de San Cristóbal.**
- Primera versión del congelado usó toda la escena como máscara válida (214 / 75 / 79 bloques). Se corrigió a la zona de la etapa 1 (`coastal_zone` & `valid_mask`), que reproduce 113 / 33 / 42. Es una corrección del código antes de congelar, no un cambio de valor registrado.

**Numeración.** D1 y D2 son las del congelado. Las desviaciones posteriores al congelado llevan prefijo DV. "Decisión D2" y "D5" sin más referencia apuntan a `docs/plans/decisiones-datos.md`, no a esta sección.

**DV1 — 2026-12-02 — Años de entrenamiento y exportación.**
- Registrado: entrenamiento SC y Isabela adaptación 2017–2020 y 2022; exportación 2017–2025.
- Usado: entrenamiento y adaptación 2014–2020 y 2022 (2021 sigue excluido); aplicación 2026 sin métricas; exportación adicional de 2014, 2015, 2016 y 2026 (16 compuestos).
- Motivo: más años de entrenamiento e inclusión del El Niño de 2015–2016. Antes de esta desviación no se ha visto ningún resultado del teacher.
- 2026: garúa incompleta. Fecha de la última escena: pendiente de la exportación.
- Aprobación: plan de FASE 0, aprobado por Carlos Castro (2026-12-02).
- Estado: el YAML se actualiza en el paso 3, con regeneración de hashes.

**DV2 — 2026-12-02 — Referencia Dynamic World.**
- Registrado: sin referencia de Dynamic World. San Cristóbal 2025 sin referencia.
- Usado: Dynamic World `GOOGLE/DYNAMICWORLD/V1` como referencia complementaria, con la regla de §2. Evaluable para San Cristóbal 2025.
- Motivo: Esri no tiene teselas en 2025.
- Pendiente: medir la cobertura de Dynamic World en 2024 y 2025 en ambas islas (paso 4).
- Aprobación: plan de FASE 0, aprobado por Carlos Castro (2026-12-02).

**DV3 — 2026-12-02 — Regla de Dynamic World (sustituye a DV2).**
- Registrado (DV2): media de probabilidades por clase ≥ 0,5.
- Medido con DV2 (`results/stage1b_mediciones/G9_dynamic_world_cobertura_DV2_media_probabilidad.csv`): se conserva 23 % de la tierra en San Cristóbal 2024, 17 % en 2025, 16 % en Isabela 2024 y 15 % en Isabela 2025. Entre lo conservado, 95 % es "trees" en San Cristóbal y 32 % "water" en Isabela. Una referencia con esa cobertura y ese sesgo no sirve.
- Usado (DV3): clase más frecuente entre las etiquetas de las escenas válidas, sin umbral de probabilidad. Reducción a 30 m por vecino más cercano en la medición.
- Motivo: DV2 no servía como referencia. La regla se cambió antes de ver cualquier resultado de prueba (San Cristóbal 2024–2025 o Isabela 2024).
- Aprobación: opción B, elegida por Carlos Castro (2026-12-02).
- Medido con DV3 (`results/stage1b_mediciones/G9_dynamic_world_cobertura.csv`): con etiqueta, 100 % (SC 2024), 97,9 % (SC 2025), 99,8 % (Isabela 2024) y 100 % (Isabela 2025) de la tierra. La clase más frecuente entre las etiquetas es "trees" (68 %, 55 %, 33 % y 35 %). Isabela tiene además "bare" (29 %) y "water" (16 % en 2024). La columna `fraccion_sin_escenas` se deriva como 1 − `fraccion_con_etiqueta`: GEE enmascara los píxeles sin escenas y no los cuenta en las sumas.

**DV4 — 2026-12-02 — Decisiones de implementación del teacher, fijadas antes de ejecutar.**
- Registrado: §4 no fija el teacher que usa la fase 2, ni el detalle de la elección por ARI, la estabilidad, la DBCV con ruido, el tope de `min_samples` ni la forma de la sensibilidad.
- Usado (lecturas fijadas): (1) teacher de la fase 2 = solución final con mayor mediana de ARI frente a las otras 24; las otras 24 quedan como sensibilidad. (2) ARI de elección frente a todas las soluciones del frente de las otras 24 corridas, mediana. (3) Estabilidad solo sobre la solución elegida de cada corrida; clúster con media Jaccard < 0,6 pasa a ruido; los criterios usan esas etiquetas. (4) DBCV = `hdbscan.validity.validity_index` sobre orden canónico con el ruido incluido, como la referencia −0,03973; no `exact_dbcv`. (5) Sin tope `min_samples ≤ min_cluster_size`; rango [1, 30]. (6) Sensibilidad por 20 permutaciones tal como está registrada. Con orden canónico el valor es idéntico por construcción (diagnóstico paso 4), así que se reporta como determinismo y no como sensibilidad real. (7) Criterio 2 = mediana de los 300 pares de soluciones finales.
- Motivo: son lecturas necesarias para ejecutar. Ninguna se decide con resultados del teacher.
- Aprobación: Carlos Castro, 2026-12-02, las siete confirmadas.
- Estado: aplicado antes de la ejecución del teacher (brief `docs/plans/16-etapa1b-brief-codex-teacher.md`).

**DV5 — 2026-12-02 — DBCV no finita y guardado por corrida.**
- Registrado: el criterio 1 toma la mediana de la DBCV canónica de las 25 soluciones. El registro no dice qué valor tomar cuando la DBCV no es finita.
- Motivo: en el primer intento (bloqueado, 2026-12-02), tras el filtro de estabilidad, una solución final quedó con un solo clúster y `hdbscan.validity.validity_index` devolvió un valor no finito. Ningún resultado se guardó, así que no hubo resultados afectados.
- Usado: una DBCV no finita cuenta como −1, el mínimo de la métrica, en el criterio 1 y en la búsqueda NSGA-II (objetivo F1 = −DBCV = 1). Una solución que colapsa a un clúster no es evidencia de validez. Otras faltas (p. ej., entradas inválidas) siguen siendo error.
- Guardado y reanudación (sin cambio de valores): cada corrida guarda sus evaluaciones tras cada generación y sus modelos al terminar, y valida su propio conteo. Una corrida completa se reutiliza; una incompleta se repite con la misma semilla usando las evaluaciones guardadas como caché. Esto no cambia el resultado porque la semilla fija la trayectoria.
- Aprobación: Carlos Castro, 2026-12-02 (opción 1: DBCV no finita = −1 y contar como fallo).
- Estado: aplicado antes de reejecutar el teacher.

**V-JAC — 2026-12-02 — Verificación de la estabilidad (sin cambio de valores).**
- Revisado: `filtrar_estabilidad` y el bucle de remuestreo de `src/galapagos_fewshot/teacher_1b.py`. El número de remuestreos sale de `teacher.estabilidad.remuestreos` (100). Una verificación informal mencionó 20; no es el valor de la ejecución.
- Comprobado contra `results/stage1b_teacher/elegidas.csv`: corrida 0 (3 clústeres, 1 conservado) y corrida 9 (3 clústeres, 2 conservados) coinciden con lo descrito.
- Conclusión: la implementación sigue el registro. La inestabilidad de 18 de 25 soluciones (un solo clúster tras el filtro) es resultado del procedimiento registrado, no error de código. El criterio 1 sigue en −1.
- Observación: 5 soluciones sin clústeres dan DBCV 0,0 (finita), no −1. DV5 cubre solo valores no finitos. El veredicto no cambia: la mediana sigue en −1.
- Estado: registrado como verificación. No es desviación.

**DV8 — 2026-12-02 — Diagnóstico exploratorio de la inestabilidad (no cambia valores).**
- Qué: cuatro hipótesis sobre las 25 corridas ya ejecutadas: nubosidad (n_obs), PCA frente a las 12 variables, umbral de Jaccard 0,4 y 0,5 frente a 0,6, y remuestreo sin reemplazo frente a con reemplazo.
- Alcance: solo San Cristóbal (acordado con Carlos Castro, 2026-12-02, para acortar el tiempo). Isabela no entra.
- Estatus: exploratorio. No cambia el teacher seleccionado, los criterios ni ningún valor del YAML. Sus resultados no se usan para elegir una configuración. Un cambio posterior requiere una versión nueva del registro.
- Modelos: los 2 000 modelos HDBSCAN de la ejecución (1,9 GB) se borraron el 2026-12-02 por petición de Carlos Castro. Se regeneran con los parámetros y semillas de `elegidas.csv`; cada ajuste tarda unos 0,07 s.
- Estado: diagnóstico lanzado con brief `docs/plans/16-etapa1b-brief-codex-diagnostico-dv8.md`.

**DV9 — 2026-12-02 — Comparación exploratoria de métodos alternativos (no cambia el teacher).**
- Qué: cuatro métodos (K-Means, Spectral, DBSCAN y Autoencoder+K-Means) sobre las mismas cinco muestras de 4.000 píxeles de San Cristóbal, con 100 remuestreos con reemplazo y control nulo (columnas de Z permutadas de forma independiente).
- Estatus: exploratorio y descriptivo. No se elige teacher ni se pasa a fase 2 con ninguno de estos métodos. Una regla de decisión fijada después de ver el fracaso del teacher registrado no es válida. Si un método resulta prometedor, se registra como versión nueva del registro con su regla fijada de antemano, antes de usarlo.
- Estado: lanzado con brief `docs/plans/16-etapa1b-brief-codex-ensemble-exploratorio.md`.

**DV9b — 2026-12-03 — Paso 1: diagnóstico descriptivo de los métodos de DV9 (no elige ganador, no cambia valores).**
- Qué: sobre las mismas cinco muestras de DV9 (San Cristóbal), Davies-Bouldin y Calinski-Harabasz sobre las 5 PCA (sin ruido), fracción de ruido, estabilidad y control nulo, más perfiles espectrales por clúster y temporada (NDVI, MNDWI y NDBI con las 12 bandas crudas, y diferencia feb–may frente a jun–dic). Se incluye como referencia HDBSCAN con los 25 parámetros de `elegidas.csv`, con su filtro de estabilidad.
- Motivo: DBCV por sí sola no compara bien métodos con distinta geometría (favorece la densidad; DB y CH favorecen particiones convexas). Se describen las métricas en paralelo antes de decidir nada.
- Estatus: exploratorio y descriptivo. No se elige método, teacher ni regla de decisión. Con este diagnóstico se preregistrará DV10 (muestreo de coordenadas fijas por año y criterios de decisión fijados de antemano), antes de calcular nada de DV10.
- Precondición: lanzar solo cuando Spectral de DV9 esté completo (cinco muestras).
- Estado: pendiente de lanzamiento; brief `docs/plans/16-etapa1b-brief-codex-paso1-descriptivo.md`.

**DV11 — 2026-12-03 — Teacher alternativo preregistrado: K-Means con k = 3 (el teacher HDBSCAN queda como resultado negativo reportado).**
- Motivo: el teacher HDBSCAN no cumple el criterio 1 (§4.5; `results/stage1b_teacher/criterios.json`, −1). Se reporta en paralelo (opción 1). DV11 define un teacher candidato con reglas fijadas antes de ejecutar. DV9 y DV9b son exploratorios sobre las semillas 0–4 y no cuentan como evidencia de validez.
- Datos: la matriz de entrenamiento congelada de §4.1 (5 componentes PCA, 240.000 filas de San Cristóbal, años de entrenamiento de `configs/stage1b.yaml`). Sin cambios de muestreo, estandarización ni PCA. Ni WorldCover, ni Esri, ni DVI, ni MSI entran en la agrupación.
- Muestras de descubrimiento: 5 muestras estratificadas por bloque de 4.000 filas, semillas **100–104**. Son las únicas semillas nuevas; 0–4 (descubrimiento HDBSCAN y DV9), 999 (muestra común), 200–219 (permutaciones) y 2000+ ya se usaron.
- Método: K-Means, `n_clusters = 3`, fijado por diseño (3 clases en `configs/base.yaml`, `clases`). **k no se elige por silueta ni por otro criterio de datos** (a diferencia de DV9). `n_init = 10`, `random_state` = semilla de la muestra.
- Estabilidad: 100 remuestreos con reemplazo por muestra (`default_rng(semilla + 1000)`). Cada remuestreo se reajusta con K-Means k = 3 y se predice la muestra original. La similitud por clúster es el Jaccard máximo con los clústeres de la partición original, como en §4.4 (función `filtrar_estabilidad`). Un clúster se conserva si su media es **≥ 0,6**.
- Nulo: por muestra, una copia con columnas permutadas de forma independiente (`default_rng(semilla + 2000)`), con el mismo procedimiento.
- Partición elegida (teacher de fase 2 si valida): la muestra cuyo K-Means tiene mayor ARI mediano frente a las otras cuatro, medido sobre la muestra común de 4.000 filas (semilla 999), con predicción del modelo de cada muestra. Desempate: menor semilla.
- Nombrado: §5 sin cambios. Un clúster se nombra con la clase WorldCover 2021 si ≥ 60 % de sus píxeles de referencia pertenecen a esa clase, usando solo bloques de entrenamiento de San Cristóbal. La asignación se hace sobre las 240.000 filas con el modelo elegido. Lo demás es "sin nombre k".
- **Criterios (deciden), fijados antes de ver resultados:**
  - **C1 (estabilidad):** en al menos **4 de las 5** muestras, los **3** clústeres se conservan (Jaccard medio ≥ 0,6).
  - **C2 (acuerdo):** ARI mediano entre las 10 parejas de particiones (5 muestras) sobre la muestra común ≥ **0,5**.
  - **C3 (frente al nulo):** la mediana del Jaccard medio de los clústeres conservados en las muestras reales es **mayor** que la del nulo.
  - **C4 (nombrado):** al menos **2** clases nombradas (regla de §5). Si no, el resultado se reporta como limitado.
  - **Veredicto:** "teacher DV11 validado" si C1, C2, C3 y C4 se cumplen; si no, "teacher DV11 no validado; resultados descriptivos".
- Secundarias (se reportan, no deciden): silueta, Davies-Bouldin, Calinski-Harabasz, pureza por clúster, y reparto de cada clúster por bloques geográficos (para detectar clústeres que sean solo una zona).
- No se usa DBCV como criterio: DV9b indica que favorece la densidad y K-Means produce particiones convexas.
- Continuidad: si el veredicto es negativo, la fase 2 continúa con etiqueta "no validada" (§4.6). Quedan reportados el teacher HDBSCAN y el DV11 negativos.
- Dependencia: DV10 espera revisión de Carlos. Si esa revisión cambia la matriz de entrenamiento (exclusión de píxeles, filtros de bandera), DV11 se reregistra antes de ejecutar.
- Fuera de alcance: evaluación final, transferencia a Isabela y el punto de control (§10). `configs/stage1b.yaml` solo recibe una sección `teacher_dv11` con los valores de este registro.
- Literatura: `docs/literatura/estabilidad-clustering-satelite.md` (Consensus, 2026-12-03). No hay método establecido para estabilidad interanual de clústeres de cobertura. El criterio es propio y se declara como tal.
- Aprobación: Carlos Castro, 2026-12-03, con los valores de este registro sin cambios.
- Resultado (2026-12-03): C1 cumple (5 de 5), C2 cumple (ARI 0,873), C3 falla (real 0,927; nulo 0,950), C4 falla (1 clase nombrada). Veredicto: teacher DV11 no validado; resultados descriptivos.
- Nota de hash (DV12): `configs/stage1b.yaml` cambió por la sección `teacher_dv11` de esta versión. El hash registrado (`7c5c14d5…`) corresponde a la versión del commit `6616c85`. El hash actual es `3b6eef8d…`, y se guarda como entrada `configs/stage1b.yaml#DV11` en `results/stage1b_registro/hashes.json`. No hay otros cambios en el archivo.
- Estado: ejecutado; teacher no validado. Brief: `docs/plans/19-dv11-brief-codex-kmeans.md`. Brief: `docs/plans/19-dv11-brief-codex-kmeans.md`.

**Preparación previa a la ejecución (no son desviaciones):** las correcciones del §13 se resolvieron antes del congelado.

---

## Referencias

- Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025–3033. https://doi.org/10.1080/01431160600589179
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
- Hennig, C. (2007). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis*, 52(1), 258–271.
- Moulavi, D., Jaskowiak, P. A., Campello, R. J. G. B., Zimek, A., & Sander, J. (2014). Density-based clustering validation. *Proceedings of the 2014 SIAM International Conference on Data Mining*, pp. 839–847. https://doi.org/10.1137/1.9781611973440.96

Detalle de verificación y pendientes: `docs/literatura/1b-referencias-metodos.md`.
