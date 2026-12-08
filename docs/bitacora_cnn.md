# Bitácora de experimentos: CNN

Datos: `nuscenes-mini-v1` (nuScenes v1.0-mini), recortes de objetos clasificados en vehículo, peatón y otros.
Partición oficial por escena: 5 de entrenamiento (12215 recortes), 3 de validación (3600) y 2 de prueba (2707).

Todos los trabajos se enviaron al coordinador y se ejecutaron en 4 contenedores worker (2 CPU, 3 GB, 1 hilo de PyTorch)
en una sola Mac con Apple M4. Los `job_id` completos, las métricas y las matrices de confusión están en
[experiments/resultados/](../experiments/resultados/).

Para repetir:

```bash
docker compose -f docker/docker-compose.yml up -d --build --scale worker=4 coordinator worker
python -m experiments.enviar experiments/cnn_referencia.json
python -m experiments.enviar experiments/cnn_pesos_de_clase.json
```

## Referencia: grid de CNN

- **ID:** grid `6597c61f5354`
- **Configuración:** filtros {8, 16} x tasa {0.0003, 0.001} x tamaño de imagen {32, 64}; 25 épocas, lote 64, semilla 42.
  Definido en [cnn_referencia.json](../experiments/cnn_referencia.json).

| job_id | filtros | tasa | imagen | val exact. | val exact. bal. | prueba exact. | prueba exact. bal. | tiempo (s) | nodo |
|---|---|---|---|---|---|---|---|---|---|
| `0f99690da45e` | 8 | 0.0003 | 32 | 0.8778 | 0.6911 | 0.6997 | 0.6818 | 99.4 | `2397b8493177` |
| `6943fd69127e` | 8 | 0.001 | 32 | 0.8672 | 0.7185 | 0.7403 | 0.7511 | 99.4 | `2fdc3d17d665` |
| `bf9867c93523` | 8 | 0.0003 | 64 | 0.8706 | 0.6851 | 0.7658 | 0.7467 | 339.3 | `049532bece2a` |
| `ab55fb03ddd8` | 8 | 0.001 | 64 | 0.8622 | 0.7209 | 0.7447 | 0.7497 | 340.7 | `c38bbe163e09` |
| `e7b4c184aa21` | 16 | 0.0003 | 32 | 0.8817 | 0.7259 | 0.7196 | 0.7164 | 118.8 | `2397b8493177` |
| `97cbc680d836` | 16 | 0.001 | 32 | 0.8767 | 0.7514 | 0.7495 | 0.7447 | 119.3 | `2fdc3d17d665` |
| `7ecfc3514bfb` | 16 | 0.0003 | 64 | 0.8819 | 0.7185 | 0.7743 | 0.7620 | 467.4 | `2397b8493177` |
| `ebd21b749907` | 16 | 0.001 | 64 | 0.8844 | 0.7481 | 0.7658 | 0.7416 | 419.5 | `2fdc3d17d665` |

- **Duración:** de 99.4 s a 467.4 s por trabajo, 33.4 min sumando los 8. Todos superan el mínimo de 1 minuto y quedan bajo el timeout de 900 s.
- **Mejor en validación:** 16 filtros, tasa 0.001, imagen 32 (exactitud balanceada 0.7514). La misma configuración con imagen 64 da 0.7481
  y tarda unas 3.5 veces más. Es una sola semilla, y en el experimento siguiente cambiar solo la semilla movió esta métrica unos 3 puntos,
  así que el orden entre las mejores configuraciones no es concluyente.

## Experimento propio: ponderar las clases en la pérdida

- **ID:** grids `15af59611f13` (semilla 42), `2da984d0a6ae` (semilla 43), `a86c174aefc4` (semilla 44)
- **Hipótesis:** ponderar la entropía cruzada por el inverso de la frecuencia de cada clase sube la exactitud balanceada,
  sobre todo por la clase minoritaria (otros), a cambio de algo de exactitud global.
- **Modelo y datos:** CNN de 3 bloques; datos y partición descritos arriba. Los pesos se calculan solo con entrenamiento.
- **Configuración:** 16 filtros, tasa 0.001, imagen 64, 25 épocas, lote 64; `class_weights` en {true, false}, semillas 42, 43 y 44.

| job_id | semilla | pesos | val exact. | val exact. bal. | prueba exact. | prueba exact. bal. | tiempo (s) | nodo |
|---|---|---|---|---|---|---|---|---|
| `8a873024f0ae` | 42 | sí | 0.8844 | 0.7481 | 0.7658 | 0.7416 | 466.9 | `2397b8493177` |
| `75bff6337d52` | 42 | no | 0.8886 | 0.7118 | 0.7591 | 0.7215 | 467.0 | `c38bbe163e09` |
| `bdd12afecc7c` | 43 | sí | 0.8794 | 0.7189 | 0.7662 | 0.7408 | 472.9 | `2fdc3d17d665` |
| `5c99e0859ae9` | 43 | no | 0.8742 | 0.7148 | 0.7499 | 0.7149 | 473.3 | `049532bece2a` |
| `9a1339f7c55f` | 44 | sí | 0.8964 | 0.7457 | 0.7403 | 0.7055 | 401.1 | `2397b8493177` |
| `8533a525b5c8` | 44 | no | 0.8986 | 0.7314 | 0.7458 | 0.6984 | 408.5 | `c38bbe163e09` |

| Promedio de 3 semillas | con pesos | sin pesos |
|---|---|---|
| val exactitud | 0.8868 | 0.8871 |
| val exactitud balanceada | 0.7376 | 0.7193 |
| prueba exactitud | 0.7574 | 0.7516 |
| prueba exactitud balanceada | 0.7293 | 0.7116 |
| val recall vehículo | 93.3 % | 94.5 % |
| val recall peatón | 98.2 % | 97.8 % |
| val recall otros | 29.7 % | 23.5 % |
| prueba recall vehículo | 85.3 % | 88.1 % |
| prueba recall peatón | 98.7 % | 98.5 % |
| prueba recall otros | 34.8 % | 26.9 % |

- **Conclusión:** la hipótesis se cumplió en parte. Con pesos, la exactitud balanceada subió unos 1.8 puntos en validación y en prueba,
  y fue mayor en las 3 semillas en ambas particiones. La mejora viene de la clase otros. La exactitud global no bajó de forma apreciable.
  La ganancia es modesta y del mismo orden que la variación entre semillas, y "otros" sigue siendo la clase difícil
  (recall por debajo del 40 %). Con 3 semillas y pocas escenas no se puede afirmar mucho más.
