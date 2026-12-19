# Servidor 24/7: experimento de resolución temporal


Qué corre: descarga de compuestos Landsat 8/9 por ventana (mes, trimestre, año y ventana móvil de 12 meses; Earth Engine) y entrenamiento + concordancia con Dynamic World de las cinco configuraciones (`anual14`, `anual8`, `mensual8`, `trimestral8`, `movil12`) × 5 semillas. Los documentos de diseño y de planificación son privados y no están en el clon.

El guion es **reanudable**: si el servidor se reinicia o se corta la red, se vuelve a lanzar igual y solo hace lo que falta.

## 1. Código
```bash
git clone git@github.com:carloscastro4172/Darwinet.git && cd Darwinet
git checkout dw-entrenamiento-preliminar
git config user.name "Carlos Castro" && git config user.email "davidcastro417@gmail.com"
git config core.hooksPath .githooks
```

## 2. Entorno
```bash
conda env create -f environment.yml && conda activate darwinet
pip install -e ".[dev,deep]"        # torch con CUDA si hay GPU; el MLP entrena bien en CPU
python -c "import ee, rasterio, torch, yaml; print('ok')"
```
`torch` y `lightgbm` están en el extra `deep`. Verifica con `python -m pytest tests/test_resolucion_*.py -q` (esperado: todas aprobadas, sin datos ni red).

## 3. Earth Engine (credenciales: las pones tú, nunca en el repositorio)
```bash
earthengine authenticate                 # o una cuenta de servicio vía GOOGLE_APPLICATION_CREDENTIALS
export EE_PROJECT=<proyecto de Google Cloud registrado en Earth Engine>
```
El proyecto está en modo restringido por cuota: puede devolver errores 429. El código reintenta con espera creciente; no lances dos servidores contra el mismo proyecto a la vez.

## 4. Datos (no están en git; ~12 GB)
Desde la máquina local, en la raíz del repositorio (`SERVIDOR` es tu host):
```bash
R=SERVIDOR:~/Darwinet
rsync -avh --partial --progress --exclude '*.parte' DARWINET_DATASET/      $R/DARWINET_DATASET/    # votos mensuales de DW (6,3 GB) + compuestos ya descargados
rsync -avh --partial --progress data/interim/1b data/interim/dem30          $R/data/interim/        # compuestos anuales y DEM (2,0 GB)
rsync -avh --partial --progress data/processed/dw_cubo data/processed/dw_limpio $R/data/processed/ # 0,2 GB
rsync -avh --partial --progress data/reference/                              $R/data/reference/      # AOI, referencias a 30 m (0,3 GB)
```
Para que la copia sea consistente, **detén antes la descarga local** (`pkill -f resolucion_compuestos`). Lo ya descargado se reutiliza: el guion solo baja las ventanas que falten.

Qué necesita cada configuración: `anual14` solo los datos anuales existentes; las otras cuatro, además, `DARWINET_DATASET/landsat_ventanas/` (rejilla de 30 m, un GeoTIFF de 7 bandas por ventana).

## 5. Lanzar
```bash
export EE_PROJECT=...
tmux new -s darwinet          # o: nohup scripts/servidor/correr_resolucion_temporal.sh &
scripts/servidor/correr_resolucion_temporal.sh
```
Opciones por variable de entorno: `PY` (intérprete), `WORKERS` (trozos descargados en paralelo, 4), `SEMILLAS` (`"0 1 2 3 4"`).

El guion: (1) descarga las tres islas en paralelo; (2) **aborta si falta alguna ventana** en vez de entrenar con datos incompletos; (3) entrena y evalúa cada configuración y semilla, saltando las que ya tienen resultado.

## 6. Seguimiento
```bash
tail -f data/interim/servidor/resolucion_temporal.log      # hitos y fallos
tail data/interim/servidor/descarga_*.log                  # descarga por isla
ls results/metrics/resolucion_temporal/piloto_capa1_*.json # resultados terminados
python -m galapagos_fewshot.resolucion_compuestos plan --isla san_cristobal --anios 2018 2019 2020 2022 2023 2024   # ventanas que faltan
```

## 7. Traer los resultados
```bash
rsync -avh SERVIDOR:~/Darwinet/results/metrics/resolucion_temporal/ results/metrics/resolucion_temporal/
```
Los modelos (`results/models/`) y los datos no se versionan. Los JSON `piloto_capa1_*` son pequeños y sí se pueden commitear.

## Qué NO hace todavía
- Capas 2 y 3 de evaluación (agregado anual frente al consenso y puntos fotointerpretados), píxeles comunes de las cinco configuraciones, figuras y notebook 24: son la entrega B2, pendiente.
- La capa 1 mide **concordancia con Dynamic World**, no exactitud (Dynamic World es el docente).
- `piloto_capa1_*.json` guarda por configuración y semilla: macro-F1, kappa, exactitud balanceada, intervalos por bloques, cobertura y frecuencia de actualización.

## Si algo falla
- `FileNotFoundError ... Falta año del protocolo`: faltan datos de la sección 4.
- `El trozo recibido incumple el contrato`: la descarga de Earth Engine devolvió valores que rompen el contrato de nodata; se detiene a propósito. Revisar `descarga_<isla>.log`.
- Errores 429 repetidos: baja `WORKERS` a 2.
