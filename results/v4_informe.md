# Stage 19B: preregistered v4 evaluation

Selection: Q* = sqrt; q* = q0.50.

**E2, E2b and E3_seedmuestra: control / exploratory (post hoc; not a preregistered decision candidate).**

## Training support by class (sample seed from the frozen configuration)

| class | E0 | E1 | E2 | E2b | E3 | E3_seedmuestra |
| --- | --- | --- | --- | --- | --- | --- |
| water | 429 | 1361 | 756 | 379 | 1298 | 1298 |
| trees | 12320 | 7254 | 23319 | 11886 | 7018 | 7018 |
| grass | 194 | 945 | 402 | 200 | 945 | 945 |
| flooded_vegetation | 597 | 1552 | 1068 | 544 | 1502 | 1502 |
| crops | 3383 | 4155 | 7118 | 3606 | 4406 | 4406 |
| shrub_and_scrub | 4329 | 4673 | 9207 | 4735 | 4857 | 4857 |
| built | 192 | 854 | 317 | 173 | 801 | 801 |
| bare | 2732 | 3382 | 5189 | 2653 | 3349 | 3349 |
| snow_and_ice | 0 | 0 | 0 | 0 | 0 | 0 |

## Ablation and interaction: P_todos agreement with Dynamic World

### San Cristóbal test 2024

| contraste | delta | ic95_inferior | ic95_superior |
| --- | --- | --- | --- |
| E1-E0 | 0.006 | -0.009 | 0.026 |
| E2-E0 | 0.028 | 0.006 | 0.041 |
| E3-E0 | -0.019 | -0.031 | 0.004 |
| interaction (E3−E2)−(E1−E0) | -0.053 | -0.063 | -0.022 |
| E2b-E2 | -0.024 | -0.033 | -0.009 |

### Isabela evaluation 2024

| contraste | delta | ic95_inferior | ic95_superior |
| --- | --- | --- | --- |
| E1-E0 | -0.002 | -0.005 | 0.001 |
| E2-E0 | 0.025 | 0.020 | 0.030 |
| E3-E0 | -0.003 | -0.008 | 0.002 |
| interaction (E3−E2)−(E1−E0) | -0.026 | -0.032 | -0.019 |
| E2b-E2 | -0.002 | -0.006 | 0.002 |

### Fernandina evaluation 2024

| contraste | delta | ic95_inferior | ic95_superior |
| --- | --- | --- | --- |
| E1-E0 | -0.019 | -0.027 | -0.011 |
| E2-E0 | 0.007 | -0.007 | 0.019 |
| E3-E0 | -0.032 | -0.043 | -0.021 |
| interaction (E3−E2)−(E1−E0) | -0.020 | -0.036 | -0.001 |
| E2b-E2 | 0.017 | 0.004 | 0.029 |

## Independent and semi-independent references

### San Cristóbal test 2024

| fuente | experimento | f1_mean | f1_std |
| --- | --- | --- | --- |
| WorldCover intersection Esri | E0 | 0.694 | 0.040 |
| WorldCover intersection Esri | E2 | 0.703 | 0.024 |
| WorldCover intersection Esri | E2b | 0.665 | 0.044 |
| WorldCover intersection Esri | E3 | 0.638 | 0.033 |

### Isabela evaluation 2024

| fuente | experimento | f1_mean | f1_std |
| --- | --- | --- | --- |
| WorldCover intersection Esri | E0 | 0.568 | 0.026 |
| manual photointerpretation | E0 | 0.451 | 0.023 |
| WorldCover intersection Esri | E2 | 0.576 | 0.014 |
| manual photointerpretation | E2 | 0.464 | 0.018 |
| WorldCover intersection Esri | E2b | 0.549 | 0.042 |
| manual photointerpretation | E2b | 0.436 | 0.033 |
| WorldCover intersection Esri | E3 | 0.536 | 0.044 |
| manual photointerpretation | E3 | 0.428 | 0.046 |

### Fernandina evaluation 2024

| fuente | experimento | f1_mean | f1_std |
| --- | --- | --- | --- |
| WorldCover intersection Esri | E0 | 0.480 | 0.044 |
| manual photointerpretation | E0 | 0.383 | 0.032 |
| WorldCover intersection Esri | E2 | 0.507 | 0.016 |
| manual photointerpretation | E2 | 0.404 | 0.019 |
| WorldCover intersection Esri | E2b | 0.469 | 0.041 |
| manual photointerpretation | E2b | 0.382 | 0.029 |
| WorldCover intersection Esri | E3 | 0.398 | 0.100 |
| manual photointerpretation | E3 | 0.333 | 0.078 |

Manual estimates use stratified weights; Wilson intervals are descriptive because points have a minimum spatial separation.

The previous Isabela audit uses P_ret_v3; P_todos uses all valid pixels with clean Dynamic World labels.

## Preregistered decision: values and intervals

### Compared with E0

| criterion | destination | class/source | value | CI lower | CI upper | passes |
| --- | --- | --- | --- | --- | --- | --- |
| D1 | San Cristóbal test 2024 | macro | -0.019 | -0.031 | 0.004 | False |
| D1 | Isabela evaluation 2024 | macro | -0.003 | -0.008 | 0.002 | False |
| D1 | Fernandina evaluation 2024 | macro | -0.032 | -0.043 | -0.021 | False |
| D2 | San Cristóbal test 2024 | trees | 0.005 | -0.016 | 0.031 | True |
| D2 | San Cristóbal test 2024 | crops | -0.006 | -0.028 | 0.012 | True |
| D2 | San Cristóbal test 2024 | shrub_and_scrub | -0.158 | -0.264 | -0.058 | False |
| D2 | Isabela evaluation 2024 | water | 0.053 | 0.035 | 0.071 | True |
| D2 | Isabela evaluation 2024 | trees | -0.009 | -0.021 | 0.005 | True |
| D2 | Isabela evaluation 2024 | flooded_vegetation | -0.005 | -0.014 | 0.003 | True |
| D2 | Isabela evaluation 2024 | shrub_and_scrub | -0.080 | -0.099 | -0.062 | False |
| D2 | Isabela evaluation 2024 | bare | 0.011 | -0.002 | 0.023 | True |
| D2 | Fernandina evaluation 2024 | water | 0.025 | 0.009 | 0.043 | True |
| D2 | Fernandina evaluation 2024 | trees | -0.030 | -0.052 | -0.001 | False |
| D2 | Fernandina evaluation 2024 | shrub_and_scrub | -0.070 | -0.107 | -0.030 | False |
| D2 | Fernandina evaluation 2024 | bare | -0.036 | -0.058 | -0.017 | False |
| D3 | San Cristóbal test 2024 | WorldCover intersection Esri | -0.056 | not available | not available | False |
| D3 | Isabela evaluation 2024 | WorldCover intersection Esri | -0.032 | not available | not available | False |
| D3 | Isabela evaluation 2024 | manual photointerpretation | -0.023 | not available | not available | False |
| D3 | Fernandina evaluation 2024 | WorldCover intersection Esri | -0.082 | not available | not available | False |
| D3 | Fernandina evaluation 2024 | manual photointerpretation | -0.051 | not available | not available | False |
| D4 | training | water | 429 → 1298 (available 4245) | not available | not available | True |
| D4 | training | grass | 194 → 945 (available 2248) | not available | not available | True |
| D4 | training | flooded_vegetation | 597 → 1502 (available 5688) | not available | not available | True |
| D4 | training | built | 192 → 801 (available 1616) | not available | not available | True |
| D4 | training | snow_and_ice | 0 → 0 (available 0) | not available | not available | True |
| D4 | training | built years | 2016, 2018, 2019, 2020, 2022 | not available | not available | True |
| D5 | Fernandina evaluation 2024 | crops + built | 48580.400 → 72072.000 | not available | not available | False |

D5 seed ranges refer to crops + built counts on the same predicted pixels.

| experiment | min | max |
| --- | --- | --- |
| E0 | 34511 | 66085 |
| E3 | 48561 | 101407 |

Seed ranges overlap: True.

| criterion | passes |
| --- | --- |
| D1 | False |
| D2 | False |
| D3 | False |
| D4 | True |
| D5 | False |

Verdict: **no sufficient evidence / negative result**.
