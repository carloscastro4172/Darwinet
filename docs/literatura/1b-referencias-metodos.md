# Referencias de métodos — etapa 1b

Fecha de consulta: 2026-12-02. Uso: `docs/plans/16-etapa1b-registro.md`, sección de criterios y de índices.

**Nivel de verificación.** Las fuentes se consultaron como extractos de búsqueda (Firecrawl), no como páginas completas. Un dato verificado con extracto de metadatos queda marcado **[verificado: metadatos]**. Lo que no se pudo confirmar queda **[SIN VERIFICAR]** y no se cita como verificado en el paper.

---

## 1. MNDWI > 0 (máscara de agua)

Xu, H. (2006). Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery. *International Journal of Remote Sensing*, 27(14), 3025–3033. https://doi.org/10.1080/01431160600589179

- **[verificado: metadatos]** Título, revista, volumen, número y páginas (extracto de academia.edu y ADS; DOI del sitio de Taylor & Francis).
- **Uso:** definición del índice MNDWI. **El umbral 0 no está verificado en el texto completo**: confirmar en la página antes de afirmar que es el umbral de Xu.

## 2. Vegetación / no vegetación (Otsu)

Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.

- **[verificado: metadatos]** Revista, volumen 9, número 1, páginas 62–66, enero de 1979 (IEEE Xplore, ADS y SciRP).
- **DOI:** **[SIN VERIFICAR]**; no apareció en los extractos. Usar el identificador IEEE 4310076 hasta confirmarlo.

## 3. Estabilidad de clústeres (Jaccard ≥ 0,6)

Hennig, C. (2007). Cluster-wise assessment of cluster stability. *Computational Statistics & Data Analysis*, 52(1), 258–271.

- **[verificado: metadatos]** Revista, volumen, número y páginas (ScienceDirect, RePEc y ResearchGate).
- **DOI:** **[SIN VERIFICAR]**. Identificador de Elsevier: S0167947306004622.

## 4. DBCV (criterio del teacher)

Moulavi, D., Jaskowiak, P. A., Campello, R. J. G. B., Zimek, A., & Sander, J. (2014). Density-based clustering validation. In *Proceedings of the 2014 SIAM International Conference on Data Mining (SDM)*, pp. 839–847. https://doi.org/10.1137/1.9781611973440.96

- **[verificado: metadatos]** Título, conferencia (SIAM SDM 2014) y DOI.
- **[SIN VERIFICAR]** Páginas 839–847 y lista completa de autores. El extracto solo confirmó a Moulavi, Campello y Sander; el resto de la lista viene de la memoria y debe confirmarse en el PDF (https://imada.sdu.dk/~zimek/publications/SDM2014/DBCV.pdf).
- **Declaración de implementación:** la DBCV del registro usa `hdbscan.validity.validity_index`, que tiene una tolerancia `isclose` en el desempate (`results/stage1b_diagnostico_dbcv/`). No es una reimplementación fiel de Moulavi et al. Esa reimplementación está declarada como vacío.

---

## 5. El Niño 2023–2024 (fechas del contexto)

Fuentes en `docs/literatura/el-nino-2023-2024.md`. **Estado: la NASA queda citada; Climate.gov sigue como [extracto].** La apertura automática de ambas páginas falló (tiempo de espera y error de esquema). Carlos Castro verificó la página de la NASA el 2026-12-02.

- NASA Earth Observatory, "El Niño Exits": https://science.nasa.gov/earth/earth-observatory/el-nino-exits-153058/ — **citada, verificada por Carlos Castro (2026-12-02)**. Fechas usadas: señales de inicio en mayo de 2023, pico en nov–dic de 2023, fin en mayo de 2024.
- NOAA Climate.gov, "April 2024 ENSO update: gone fishing": https://www.climate.gov/news-features/blogs/enso/april-2024-enso-update-gone-fishing — **[SIN VERIFICAR]**. Solo como extracto: inicio en junio de 2023 (coherente con la NASA) y ONI ≈ 2,0 en NDJ 2023–2024.

## 6. Pendientes de referencia

- Umbral MNDWI 0 en el texto de Xu (2006).
- DOI de Otsu (1979) y de Hennig (2007).
- Páginas y autores completos de Moulavi et al. (2014).
- Confirmación de la fuente de Climate.gov (ONI y fecha de inicio).
