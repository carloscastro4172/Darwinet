# Piloto OlmoEarth

Cobertura y viabilidad, sin precisión. Las cinco bandas Landsat no disponibles se indican al normalizador como ausentes; los parches se amplían por vecino más cercano y no recuperan detalle espacial.

```
 bloque_x  bloque_y temporada        mes  escenas  cobertura  sin_futuro  parche_px  resolucion_m  factor_remuestreo  salida_alto  salida_ancho embedding  tiempo_bloque_s  memoria_gpu_pico_bytes dispositivo
      122      5159    calida 2019-02-01        2   1.000000        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159    calida 2019-03-01        4   1.000000        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159    calida 2019-04-01        4   1.000000        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159    calida 2019-05-01        4   0.472900        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159     garua 2019-06-01        4   0.359375        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159     garua 2019-07-01        4   0.068848        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159     garua 2019-08-01        4   0.000000        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159     garua 2019-09-01        4   0.246338        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159     garua 2019-10-01        4   0.362793        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159     garua 2019-11-01        4   0.000000        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      122      5159     garua 2019-12-01        2   0.000000        True          8           240                  8            8             8 calculado       507.082633               129831424        cuda
      120      5157    calida 2019-02-01        2   0.658936        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157    calida 2019-03-01        4   1.000000        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157    calida 2019-04-01        4   1.000000        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157    calida 2019-05-01        4   0.303223        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157     garua 2019-06-01        4   0.002686        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157     garua 2019-07-01        4   0.000000        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157     garua 2019-08-01        4   0.000000        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157     garua 2019-09-01        4   0.006104        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157     garua 2019-10-01        4   0.119629        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157     garua 2019-11-01        4   0.000000        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      120      5157     garua 2019-12-01        2   0.000000        True          8           240                  8            8             8 calculado       535.072996               129831424        cuda
      116      5161    calida 2019-02-01        2   0.402344        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161    calida 2019-03-01        4   0.431885        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161    calida 2019-04-01        4   0.929932        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161    calida 2019-05-01        4   0.868896        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161     garua 2019-06-01        4   0.878174        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161     garua 2019-07-01        4   0.549805        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161     garua 2019-08-01        4   0.000000        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161     garua 2019-09-01        4   1.000000        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161     garua 2019-10-01        4   0.999023        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161     garua 2019-11-01        4   0.000000        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      116      5161     garua 2019-12-01        2   0.000000        True          8           240                  8            8             8 calculado       631.711849               129831424        cuda
      117      5158    calida 2019-02-01        2   0.788574        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158    calida 2019-03-01        4   0.397217        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158    calida 2019-04-01        4   1.000000        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158    calida 2019-05-01        4   0.891113        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158     garua 2019-06-01        4   0.635254        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158     garua 2019-07-01        4   0.043457        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158     garua 2019-08-01        4   0.000000        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158     garua 2019-09-01        4   1.000000        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158     garua 2019-10-01        4   0.908691        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158     garua 2019-11-01        4   0.000000        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      117      5158     garua 2019-12-01        2   0.000000        True          8           240                  8            8             8 calculado       450.287578               129831424        cuda
      125      5167    calida 2019-02-01        2   0.926025        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167    calida 2019-03-01        4   0.053711        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167    calida 2019-04-01        4   1.000000        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167    calida 2019-05-01        4   0.880371        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167     garua 2019-06-01        4   0.883301        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167     garua 2019-07-01        4   0.820557        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167     garua 2019-08-01        4   0.000000        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167     garua 2019-09-01        4   0.022461        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167     garua 2019-10-01        4   0.989502        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167     garua 2019-11-01        4   0.000000        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
      125      5167     garua 2019-12-01        2   0.000000        True          8           240                  8            8             8 calculado       361.436151               129831424        cuda
```
