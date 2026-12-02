# Darwinet

Código del estudio *Adapting Like Darwin's Finches: Few-Shot Land Cover Transfer Across the Galápagos Islands*.

Se descubren clusters de cobertura terrestre con HDBSCAN (hiperparámetros optimizados con NSGA-II)
sobre Landsat en San Cristóbal, y se destila un MLP compacto que se transfiere a otras islas
ajustando solo una capa con pocas muestras. Se compara con KNN, XGBoost, U-Net y Prithvi.

## Estructura

```
configs/       parámetros compartidos
data/          raw (solo lectura, no versionado), interim, processed, reference
notebooks/     un notebook por etapa: importa desde src/ y muestra resultados
src/darwinet/  lógica del proyecto
tests/         pruebas (pytest)
results/       figuras y métricas
scripts/       utilidades (bootstrap de Git)
```

## Inicio

Entorno probado: Python 3.11, con las versiones exactas en `environment.lock.txt`
(torch 2.15.0 con CUDA 13.2 en una RTX 4060). `environment.yml` es la especificación de conda de referencia.

```bash
python -m pip install -e ".[dev,deep]"
earthengine authenticate          # una vez; abre el navegador
# En .env: EE_PROJECT=<proyecto de Google Cloud registrado en Earth Engine>
pytest
```

Las credenciales (`.env`, `client_secret*.json`) no se versionan.

Autor: Carlos Castro.
