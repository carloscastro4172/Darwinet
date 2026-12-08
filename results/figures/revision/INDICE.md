# Preliminary figures

PRELIMINARY 2016–2019

- F1: Class distribution — suplemento. [PNG](f1_distribucion_clases.png), [PDF](f1_distribucion_clases.pdf), [CSV](f1_distribucion_clases.csv). Class distribution by split; 2024 is shown as counts only.
- F2: Spectral signatures — suplemento. [PNG](f2_firmas_espectrales.png), [PDF](f2_firmas_espectrales.pdf), [CSV](f2_firmas_espectrales.csv). Median and interquartile range before cloud-mask correction; see plan 46.
- F3: Reflectance histograms — suplemento. [PNG](f3_histogramas.png), [PDF](f3_histogramas.pdf), [CSV](f3_histogramas.csv). Class densities; axes clipped at the 99.5th percentile.
- F4: Training blocks — suplemento. [PNG](f4_ejemplos.png), [PDF](f4_ejemplos.pdf), [CSV](f4_ejemplos.csv). Warm RGB and reference labels; white = no label (discarded) or no Landsat data.
- F5: Radiometric perturbation (example, not adopted) — fuera del paper. [PNG](f5_perturbacion.png), [PDF](f5_perturbacion.pdf), [CSV](f5_perturbacion.csv). Example, not adopted.
- F6: Learning curves — paper. [PNG](f6_curvas_aprendizaje.png), [PDF](f6_curvas_aprendizaje.pdf), [CSV](f6_curvas_aprendizaje.csv). MLP reaches epoch 60 without early stopping; validation loss is lower than training loss with dropout.
- F7: Confusion matrices — paper. [PNG](f7_matrices_confusion.png), [PDF](f7_matrices_confusion.pdf), [CSV](f7_matrices_confusion.csv). Row-normalized confusion matrices and reference pixel counts.
- F8: Precision-recall curves — suplemento. [PNG](f8_precision_recall.png), [PDF](f8_precision_recall.pdf), [CSV](f8_precision_recall.csv). Precision-recall curves and average precision.
- F9: Macro F1 — paper. [PNG](f9_macro_f1.png), [PDF](f9_macro_f1.pdf), [CSV](f9_macro_f1.csv). Block-bootstrap confidence intervals; validation blocks per class: Bare soil and rock: 3 of 31, Vegetation: 28 of 31, Water: 12 of 31.
- F10: Validation block maps — pendiente. [PNG](f10_mapas_validacion.png), [PDF](f10_mapas_validacion.pdf), [CSV](f10_mapas_validacion.csv). Pending: xgboost model artifact unavailable for complete-block predictions.
- F11: Season permutation importance — paper. [PNG](f11_importancia.png), [PDF](f11_importancia.pdf), [CSV](f11_importancia.csv). Decrease in macro-F1 after individual-band permutations.
- F12: t-SNE validation — suplemento. [PNG](f12_tsne.png), [PDF](f12_tsne.pdf), [CSV](f12_tsne.csv). Validation t-SNE; water mixes with soil (see plan 46).

- Pending: F10: complete-block predictions unavailable; xgboost model artifact was not saved
