# Bitácora de experimentos: regresión lineal y MLP

Datos: `nuscenes-mini-v1`, tarea de regresión: predecir `num_lidar_pts` de cada objeto a partir de su distancia, tamaño,
categoría y visibilidad. Partición oficial por escena (5 de entrenamiento, 3 de validación y 2 de prueba).

Todos los trabajos se enviaron al coordinador y se ejecutaron en 4 contenedores worker (2 CPU, 3 GB) en una sola Mac.
Los `job_id` completos, las métricas y las configuraciones están en [experiments/resultados/](../experiments/resultados/).
Las hipótesis se escribieron antes de abrir los resultados.
El experimento 1 (ponderar las clases en la CNN) está en [bitacora_cnn.md](bitacora_cnn.md).

Para repetir:

```bash
docker compose -f docker/docker-compose.yml up -d --build --scale worker=4 coordinator worker
python -m experiments.enviar experiments/mlp_vs_lineal.json
python -m experiments.enviar experiments/lineal_normalizacion.json
```

## Conjunto de referencia (34 trabajos)

- **Definición:** 8 LINEAR, 18 MLP y 8 CNN, definidos en [reference_set.py](../client/reference_set.py) (el grid de CNN es el de [bitacora_cnn.md](bitacora_cnn.md)). Es el conjunto sobre el que se mide la reducción de tiempo en [reporte_medicion.md](reporte_medicion.md). Semilla 42 en todos.
- **LINEAR:** Ridge y Lasso con alpha en {0.01, 0.1, 1, 10} y variables normalizadas.
- **MLP:** capas ocultas {(32), (64, 32), (128, 64)} x tasa {0.01, 0.001, 0.0001} x épocas {20, 50}.
- **Resultados** (primera corrida del baseline, ejecutada con la misma imagen que los workers; las corridas distribuidas dieron las mismas métricas dentro de la tolerancia de 1e-3):

| Modelo | Trabajos | val RMSE (mín. a máx.) | val R² (mín. a máx.) | Tiempo por trabajo en el baseline |
|---|---|---|---|---|
| LINEAR | 8 | 671.9 a 681.9 | 0.044 a 0.072 | menos de 1 s |
| MLP | 18 | 338.3 a 659.9 | 0.105 a 0.765 | 0.6 a 2.3 s |
| CNN | 8 | exactitud balanceada de validación 0.685 a 0.751 | | 71 a 377 s |

- **Mejor LINEAR en validación:** Lasso con alpha 0.1 (RMSE 671.9), pero la diferencia con Ridge (672.0 a 672.1) es de décimas: la regresión lineal casi no explica el número de puntos de lidar (R² cercano a 0.07) sin importar el alpha. Lasso con alpha 10 es el peor (681.9).
- **Mejor MLP en validación:** capas (64, 32), tasa 0.001 y 50 épocas (RMSE 338.3, R² 0.765). Con tasa 0.01, la red (128, 64) llegó a un RMSE de validación de 373.3 pero a un RMSE de prueba de 1361.6 (R² de -11.5): una configuración inestable, que no se debe elegir por su resultado en validación.
- **Patrón de la tasa de aprendizaje:** con 20 épocas y tasa 0.0001 las redes quedan sin entrenar (R² de validación entre 0.10 y 0.25); más épocas y tasa 0.001 son las mejores. En esta tarea la capacidad del modelo y el tiempo de entrenamiento importan más que el ajuste fino de la tasa.
- **Peso en el tiempo total:** las 8 CNN son el 98.4 % del tiempo del baseline (1622 s de 1648 s en promedio), así que el reparto de las CNN entre nodos manda la reducción de tiempo.

## Experimento 2: MLP contra regresión lineal

- **ID:** grids `f05dfd84`, `0afc6110`, `a04b9e13` (Ridge, semillas 42, 43 y 44) y `fb5679d2`, `84ee0f85`, `ae6c5847` (MLP, mismas semillas)
- **Configuración:** Ridge con alpha 1 y variables normalizadas. MLP con tasa 0.001, 50 épocas, lote 64 y capas ocultas (32) o (64, 32).
- **Hipótesis:** la relación entre la distancia, el tamaño del objeto y el número de puntos de lidar no es lineal
  (la densidad de puntos cae con la distancia), así que el MLP debe lograr un RMSE de validación menor y un R² mayor
  que Ridge. Entre las dos redes, la de dos capas (64, 32) debe igualar o superar a la de una capa (32).
  Además, Ridge es determinista: sus métricas no deben cambiar con la semilla, mientras que las del MLP sí.

| job_id | modelo | semilla | val RMSE | val R² | prueba RMSE | prueba R² | tiempo (s) | nodo |
|---|---|---|---|---|---|---|---|---|
| `0d55eda8a2b5` | Ridge | 42 | 672.1 | 0.071 | 362.6 | 0.111 | 0.0 | `4c56b84382d4` |
| `13a7141eabf2` | Ridge | 43 | 672.1 | 0.071 | 362.6 | 0.111 | 0.0 | `7532bdb8e820` |
| `50ee381f37fa` | Ridge | 44 | 672.1 | 0.071 | 362.6 | 0.111 | 0.0 | `defef369c7ea` |
| `13939b2c1e77` | MLP 32 | 42 | 539.4 | 0.402 | 285.4 | 0.449 | 18.7 | `7532bdb8e820` |
| `e30e7f088cd4` | MLP 32 | 43 | 554.9 | 0.367 | 263.4 | 0.531 | 19.0 | `defef369c7ea` |
| `4cb087ef9eae` | MLP 32 | 44 | 568.3 | 0.336 | 298.5 | 0.398 | 18.6 | `7532bdb8e820` |
| `f540789d684c` | MLP 64, 32 | 42 | 338.3 | 0.765 | 250.9 | 0.574 | 34.3 | `4c56b84382d4` |
| `ace243de95da` | MLP 64, 32 | 43 | 434.9 | 0.611 | 152.6 | 0.842 | 34.1 | `4c56b84382d4` |
| `cd906ffb2070` | MLP 64, 32 | 44 | 361.2 | 0.732 | 252.3 | 0.570 | 26.0 | `defef369c7ea` |

| Promedio de 3 semillas | val RMSE | val R² | prueba RMSE | prueba R² | rango val RMSE |
|---|---|---|---|---|---|
| Ridge | 672.1 | 0.071 | 362.6 | 0.111 | 672.1 a 672.1 |
| MLP 32 | 554.2 | 0.368 | 282.4 | 0.459 | 539.4 a 568.3 |
| MLP 64, 32 | 378.1 | 0.703 | 218.6 | 0.662 | 338.3 a 434.9 |

- **Resultados:** la hipótesis se cumplió. El MLP de dos capas (64, 32) bajó el RMSE de validación de 672.1 (Ridge) a 378.1 en promedio
  y subió el R² de 0.07 a 0.70. Incluso el MLP de una capa mejoró a Ridge (RMSE 554.2, R² 0.37). La red de dos capas fue mejor que la de una
  en las 3 semillas, en validación y en prueba, y sus rangos de RMSE de validación no se traslapan (338 a 435 contra 539 a 568).
  Ridge dio exactamente las mismas métricas con las tres semillas, aunque cada trabajo lo ejecutó un nodo distinto,
  así que el resultado es determinista y reproducible entre nodos. El MLP sí varía con la semilla: el R² de validación de la red (64, 32) va de 0.61 a 0.76.
- **Conclusión:** la relación es claramente no lineal y la capacidad del modelo importa más que cualquier ajuste fino. El costo es el tiempo:
  Ridge tarda menos de un segundo y el MLP entre 19 y 34 s por trabajo en estos contenedores. Con 3 semillas y solo 3 escenas de validación y 2 de prueba,
  los valores absolutos son inestables (por ejemplo, el RMSE de prueba es mucho menor que el de validación en la semilla 43), pero el orden entre modelos se mantiene
  en todas las semillas.

## Experimento 3: normalizar las variables en la regresión lineal

- **ID:** grid `4588fc1c` (semilla 42)
- **Configuración:** Ridge y Lasso, alpha en {1, 10}, `normalize` en {sí, no}. 8 trabajos.
- **Hipótesis:** las variables tienen escalas muy distintas (tamaños en metros, distancias en decenas de metros,
  visibilidad por niveles). Sin normalizar, la penalización de Ridge y Lasso castiga más a las variables de escala
  pequeña, así que normalizar mejora a Lasso de forma clara. En Ridge con alpha de 1 a 10 la penalización es suave
  y la diferencia debe ser pequeña.

| job_id | modelo | alpha | normalizar | val RMSE | val R² | prueba RMSE | prueba R² | tiempo (s) | nodo |
|---|---|---|---|---|---|---|---|---|---|
| `47f56995c550` | lasso | 1 | sí | 673.2 | 0.068 | 359.8 | 0.125 | 8.7 | `7532bdb8e820` |
| `e8f86ab2e87b` | lasso | 1 | no | 674.7 | 0.064 | 361.0 | 0.119 | 7.9 | `5f524d0815ec` |
| `0d3d795c4f2d` | lasso | 10 | sí | 681.9 | 0.044 | 366.0 | 0.094 | 6.4 | `5f524d0815ec` |
| `c822bb814728` | lasso | 10 | no | 681.8 | 0.044 | 363.4 | 0.107 | 8.5 | `7532bdb8e820` |
| `0d55eda8a2b5` | ridge | 1 | sí | 672.1 | 0.071 | 362.6 | 0.111 | 0.0 | `4c56b84382d4` |
| `8e23561acf6a` | ridge | 1 | no | 672.0 | 0.072 | 362.3 | 0.112 | 0.0 | `5f524d0815ec` |
| `2dc1a5f6ee9f` | ridge | 10 | sí | 672.0 | 0.072 | 362.1 | 0.113 | 0.0 | `7532bdb8e820` |
| `f9be7d9a31ad` | ridge | 10 | no | 671.9 | 0.072 | 360.9 | 0.119 | 0.0 | `7532bdb8e820` |

| modelo | alpha | val RMSE sin normalizar | val RMSE normalizando | diferencia | prueba RMSE sin normalizar | prueba RMSE normalizando |
|---|---|---|---|---|---|---|
| ridge | 1 | 671.99 | 672.05 | +0.06 | 362.33 | 362.57 |
| ridge | 10 | 671.92 | 672.01 | +0.09 | 360.92 | 362.14 |
| lasso | 1 | 674.72 | 673.23 | -1.49 | 360.97 | 359.83 |
| lasso | 10 | 681.77 | 681.91 | +0.14 | 363.43 | 365.99 |

- **Resultados:** la hipótesis se cumplió en Ridge y no se cumplió en Lasso. En Ridge, normalizar cambia el RMSE de validación en 0.1 o menos.
  En Lasso se esperaba una mejora clara al normalizar y no la hubo: con alpha 1 normalizar baja el RMSE de validación solo 1.5 (0.2 %),
  y con alpha 10 no hay ventaja (en prueba, el modelo sin normalizar fue incluso un poco mejor: 363.4 contra 366.0).
  Subir alpha empeoró a Lasso (R² de validación de 0.068 a 0.044), y Lasso tardó entre 6 y 9 s mientras que Ridge tardó menos de 0.1 s.
- **Conclusión:** normalizar no importa aquí porque los cuatro modelos lineales explican apenas entre el 4 % y el 7 % de la varianza (R² de 0.04 a 0.07):
  hay poca señal lineal que la escala pueda distorsionar. Esto es coherente con el experimento 2: el límite lo pone la linealidad del modelo, no el preprocesamiento.
  Es una sola ejecución determinista, así que las diferencias de décimas de RMSE no permiten afirmar un efecto.
- **Observación sobre idempotencia:** el trabajo `0d55eda8a2b5` (Ridge, alpha 1, normalizado, semilla 42) es el mismo en los experimentos 2 y 3.
  En el segundo envío el resultado trae el mismo nodo (`4c56b84382d4`) y las mismas métricas, lo que indica que el coordinador devolvió el resultado guardado
  y no volvió a ejecutar el trabajo. Es una observación, no una prueba: la prueba controlada de idempotencia se hace en la demostración.
