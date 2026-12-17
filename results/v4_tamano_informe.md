# Etapa 19B.1 · Tamaño de entrenamiento y filtro de entropía

**Resultado.** La etapa se cierra como **inconclusa por falta de destinos confirmatorios elegibles**. El rango de tamaños era viable. La regla de parada del plan 76 impidió el entrenamiento ante el incumplimiento de la otra condición. v3 continúa como baseline.

## Disponibilidad de destinos

El inventario local cubrió 38 combinaciones isla-año. En 14 estaban presentes por nombre los archivos requeridos, y las 14 ya habían sido analizadas. Se verificaron 0 destinos confirmatorios elegibles frente a los 2 requeridos en islas distintas. La comprobación se hizo con el inventario de archivos y resultados publicados. La presencia por nombre no certifica contenido ni compatibilidad de rejilla y tampoco sustituye el punto de control de acceso.

- San Cristóbal 2025 tenía análisis previo de cobertura y composición en la medición de Dynamic World DV2. La aplicación de 2026 está registrada con la temporada de garúa incompleta. Ninguno tenía cubo anual y etiquetas limpias bajo este protocolo.
- Isabela y Fernandina 2022–2023 ya habían sido analizadas en la limpieza y en los embudos de los bloques de evaluación. Las evaluaciones de 2024 también son reutilizadas. Las alternativas históricas y posteriores carecían de algún insumo listo, de independencia comprobada o de ambos.
- El inventario de AOI, compuestos, DEM, referencias y particiones no mostró un conjunto utilizable de otra isla. Las ausencias describen los insumos locales examinados, con la fecha y el alcance de esta auditoría.

[Libro de accesos](metrics/v4_tamano/ledger_acceso.csv) · [Disponibilidad de insumos](figures/v4t_disponibilidad.pdf)

## Rango de entrenamiento

Se contaron 901 812 identidades píxel-año en el conjunto de ajuste y 508 572 con entradas Landsat/DEM y etiqueta limpia utilizables. El alcance fue exclusivamente los bloques y años de entrenamiento preregistrados de San Cristóbal, sin tope anual. El filtro alternativo usó `q0.50` y su desempate congelado. El filtro v3 mantuvo el cuantil archivado de entrenamiento.

| Filtro | Elegibles antes del cruce | Elegibles después del cruce |
| --- | ---: | ---: |
| v3 | 225 643 | 136 122 |
| alt | 450 907 | 274 489 |

El tamaño de referencia fue **24 176** y el máximo común fue **136 122**. La rejilla propuesta habría usado 24 176, 48 352, 96 704, 136 122 muestras por filtro. El extremo que usa todos los elegibles de alt no era alcanzable con v3 sin duplicación. El cálculo dio 45 corridas hipotéticas y se ejecutaron cero. Los conteos corresponden a elegibilidad previa al muestreo y no a soporte de un modelo entrenado.

[Viabilidad](metrics/v4_tamano/viabilidad.json) · [Conteos por año](metrics/v4_tamano/pool_por_anio.csv) · [Conteos por clase](metrics/v4_tamano/soporte_elegible.csv) · [Figura de elegibilidad](figures/v4t_elegibilidad.pdf)

## Inferencia científica y cierre

HF1–HF4 quedan sin un contraste experimental evaluable en 19B.1. La diferencia de elegibilidad informa cuántos datos ofrece cada filtro. La calidad de las etiquetas, la concordancia de un estudiante y su exactitud independiente siguen sin estimación para este diseño. El resultado negativo de v4 en 19B conserva su valor como evidencia sobre esa variante y no se reclasifica por el resultado de viabilidad de 19B.1.

Una sesión separada de Codex reconstruyó los conteos de elegibilidad de los filtros y revisó adversarialmente la disponibilidad de destinos y la decisión de parada. Una sesión distinta cerró la auditoría del suplemento de Fernandina de 19B. La revisión complementaria de Claude queda pendiente y Carlos autorizó que no bloquee el cierre. Se aplicó el plan 76 sin cambiar las condiciones ni publicar un sello de entrenamiento. Con esta decisión termina la ronda de optimización de pseudoetiquetas. La validación independiente y las CNN quedan sujetas a una aprobación posterior de Carlos.

[Decisión de precondiciones](metrics/v4_tamano/decision_precondiciones.json) · [Notebook ejecutado](../notebooks/19b1_filtro_vs_tamano.ipynb) · [Cierre y auditoría de 19B](../docs/plans/19b-cierre-y-auditoria-superficies.md)
