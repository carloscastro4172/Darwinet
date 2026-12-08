# DV10-A/B: informe científico

## Alcance y método

San Cristóbal, años de entrenamiento autorizados y bloques de entrenamiento congelados. 2021 se usa exclusivamente para el inventario de observaciones; no se utilizan Isabela ni años posteriores a 2022. Los compuestos originales de escenas no están disponibles; la tabla de sensores por píxel figura como no disponible. El contexto de sensores agregado se encuentra en el addendum DV10-DV1 y no permite adjudicar un sensor a cada píxel.

La muestra congelada contiene 240000 observaciones y 1200 en las colas. La PCA conserva 0.9682 de varianza y usa el umbral |PC1| > 10.437445. Los IC emplean 1000 remuestreos de bloques con semilla 0. F1 y F2 solo describen calidad; no se excluyen píxeles adicionales.

## Hipótesis

| Hipótesis | Estado | Evidencia | Limitación |
|---|---|---|---|
| H-A1 | rechazada | fracción con bandera 0.4683; cociente 1.0397; IC95% [0.8465069657642632, 1.2830513191197772] | Banderas informativas; no identifican todos los artefactos. |
| H-A2 | inconclusa | fracción sin bandera 0.5317; IC95% [0.42774547525432194, 0.6240017056779774] | Ausencia de bandera no demuestra validez física. |
| H-B | respaldada | exactitud equilibrada 0.3764; IC95% [0.3538355528829427, 0.39979517297548955] | Asociación con el año no identifica causa. |
| H-C | inconclusa | Los compuestos no contienen sensor por píxel; el año y el sensor están confundidos. | Sin sensor por píxel; sensor y año confundidos. |

La exactitud del clasificador de ocho años utiliza cinco pliegues espaciales; su matriz de confusión y el IC figuran en `H_B.json` y `clasificador_anios.csv`. La mediana del cociente W1 entre años/dentro de año es 16.6856 (respaldada); es evidencia complementaria y requiere revisión de su implementación. No atribuye causalidad.

## Descriptivos y cobertura

De 323055 coordenadas válidas al menos un año, 53094 son comunes a todos (16.43%); la pérdida respecto a la unión es 83.57%. Los desplazamientos corresponden a diferencias emparejadas año B menos año A por variable sobre esas coordenadas; los IC por bloques están en `desplazamientos.csv`. Las observaciones de 2021 se limitan al recuento de la banda n_obs por temporada; no existe n_obs por banda espectral.

Las matrices representan W1 medio entre las 12 variables físicas y MMD² de kernel gaussiano sobre cinco componentes. Para MMD se toman 500 píxeles por año, semilla 0, y el ancho del kernel es la mediana de distancias euclidianas de la muestra conjunta. Son descriptivas, dependen de la muestra y no tienen umbrales de decisión. Los pairplots utilizan 500 observaciones por año; histogramas usan la muestra completa. Las colas del mapa pertenecen a la muestra, no a todos los píxeles del territorio.

## Limitaciones e interpretación

La PCA y la selección de coordenadas siguen el protocolo registrado; las diferencias de cobertura pueden sesgar la comparación de coordenadas comunes. El bootstrap refleja variación entre bloques y condiciona la selección de coordenadas. Una ausencia de bandera no prueba que una superficie sea válida y la clasificación de año no separa clima, adquisición y sensor. La información de sensor por píxel y de escenas es necesaria para evaluar H-C; no se aplican correcciones ni se inicia DV10-C/D. Cualquier piloto de recuperación requiere decisión posterior de Carlos.

## Archivos

Resultados y tablas: `results/dv10_diagnostico/`; referencia: `results/dv10_referencia_pca/`; figuras: `results/figures/dv10_*.png`; notebook: `notebooks/10_diagnostico_dv10.ipynb`.
