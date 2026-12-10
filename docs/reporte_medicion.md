# Reporte de medición: reducción de tiempo del sistema distribuido

Este reporte mide cuánto se reduce el tiempo de entrenamiento al repartir el conjunto de referencia (34 trabajos) entre 1, 2 y 4 nodos, frente a ejecutarlo de forma secuencial en un solo equipo. Las tablas se generan con `python -m client.reporte` a partir de los JSON que producen `client.cli baseline` y `client.cli benchmark`.

Los datos crudos de cada medición están en `docs/resultados_medicion/` (`baseline_v2.json`, `benchmark_1nodo.json`, `benchmark_2nodos.json` y `benchmark_4nodos.json`).

## 1. Entorno y condiciones

- **Datos:** nuScenes mini (`nuscenes-mini-v1`), semilla 42 y la misma partición por escena en todas las mediciones. Los datos están copiados localmente en cada nodo, por lo que no hay transferencia durante el entrenamiento.
- **Conjunto de referencia:** 34 trabajos (8 LINEAR, 18 MLP, 8 CNN).
- **Nodos:** cada worker es un contenedor Docker con 2 CPUs y 3 GB de memoria, con los hilos de BLAS y OpenMP limitados a 2 para no sobresuscribir el contenedor.
- **Equipos:** coordinador, dashboard y cliente en una MacBook Pro M4 (10 núcleos, 16 GB); workers en Macs con chip M5 (10 núcleos, 16 GB). Las mediciones de 1 y 2 nodos usan solo Macs M5; la de 4 nodos añade el worker de la M4. Red local Wi-Fi.
- **Bulkhead y timeouts:** LINEAR 2, MLP 2 y CNN 1 trabajos simultáneos por worker; plazos de 180 s, 300 s y 900 s respectivamente.

## 2. Metodología

- **Baseline ($T_{base}$):** los 34 trabajos se ejecutan uno tras otro dentro del mismo contenedor y con la misma imagen que usan los workers, sin pasar por el coordinador. Se midieron varias corridas, cada una en un equipo M5 distinto.
- **Distribuido ($T_{dist}$):** el cronómetro arranca justo antes de enviar el primer grid y se detiene cuando termina el último. Los workers ya están encendidos; el arranque de los contenedores se mide aparte (sección 7).
- **Repeticiones:** antes de cada repetición se reinicia el coordinador con el estado vacío. Sin esto, la idempotencia devolvería los resultados guardados y no se volvería a entrenar. Cada repetición se compara con una corrida distinta del baseline.
- **Reducción:** `(T_base − T_dist) / T_base × 100`. La hoja del proyecto escribe el `× 100` dentro del denominador; lo interpretamos como el factor que convierte la fracción en porcentaje. También se reporta el *speedup* (`T_base / T_dist`) y la eficiencia (`speedup / nodos`).
- **Métricas:** cada trabajo distribuido se compara por `job_id` con su resultado del baseline, con tolerancia relativa de 1e-3.

## 3. Baseline secuencial

| Corrida | Tiempo (s) | Trabajos completados |
|---|---|---|
| 1 | 1655.3 | 34/34 |
| 2 | 1627.1 | 34/34 |
| 3 | 1662.7 | 34/34 |
| **Promedio ± desv.** | 1648.4 ± 18.7 |  |

Tiempo del baseline por modelo (promedio de las corridas):

| Modelo | Trabajos | Tiempo (s) | % del total |
|---|---|---|---|
| LINEAR | 8 | 1.3 | 0.1 % |
| MLP | 18 | 24.5 | 1.5 % |
| CNN | 8 | 1622.0 | 98.4 % |

## 4. Resultados: tiempo y reducción

| Nodos | Repeticiones | T_base (s) | T_dist (s) | Reducción (%) | Speedup | Eficiencia |
|---|---|---|---|---|---|---|
| 1 | 2 | 1641.2 ± 19.9 | 1677.4 ± 9.3 | -2.21 ± 1.81 | 0.98× | 98 % |
| 2 | 2 | 1641.2 ± 19.9 | 848.5 ± 12.2 | 48.30 ± 0.11 | 1.93× | 97 % |
| 4 | 2 | 1641.2 ± 19.9 | 575.4 ± 3.8 | 64.94 ± 0.20 | 2.85× | 71 % |

Detalle por repetición:

| Nodos | Rep. | T_base (s) | T_dist (s) | Reducción (%) | Workers |
|---|---|---|---|---|---|
| 1 | 1 | 1655.3 | 1670.8 | -0.94 | m5-2 |
| 1 | 2 | 1627.1 | 1683.9 | -3.49 | m5-2 |
| 2 | 1 | 1655.3 | 857.1 | 48.22 | m5-1, m5-2 |
| 2 | 2 | 1627.1 | 839.9 | 48.38 | m5-1, m5-2 |
| 4 | 1 | 1655.3 | 578.1 | 65.07 | 535f8d28c19a, m5-1, m5-2, m5-3 |
| 4 | 2 | 1627.1 | 572.8 | 64.80 | 535f8d28c19a, m5-1, m5-2, m5-3 |

## 5. Reparto de trabajos entre workers (repetición 1)

**1 nodo(s)**

| Worker | LINEAR | MLP | CNN | Total |
|---|---|---|---|---|
| m5-2 | 8 | 18 | 8 | 34 |

**2 nodo(s)**

| Worker | LINEAR | MLP | CNN | Total |
|---|---|---|---|---|
| m5-1 | 4 | 9 | 4 | 17 |
| m5-2 | 4 | 9 | 4 | 17 |

**4 nodo(s)**

| Worker | LINEAR | MLP | CNN | Total |
|---|---|---|---|---|
| 535f8d28c19a | 2 | 4 | 3 | 9 |
| m5-1 | 2 | 6 | 3 | 11 |
| m5-2 | 2 | 4 | 1 | 7 |
| m5-3 | 2 | 4 | 1 | 7 |

## 6. Comparación de métricas contra el baseline

| Nodos | Modelo | Trabajos comparados | Coinciden | Error relativo máx. |
|---|---|---|---|---|
| 1 | LINEAR | 16 | 16 | 0 |
| 1 | MLP | 36 | 36 | 0 |
| 1 | CNN | 16 | 16 | 0 |
| 2 | LINEAR | 16 | 16 | 0 |
| 2 | MLP | 36 | 36 | 0 |
| 2 | CNN | 16 | 16 | 0 |
| 4 | LINEAR | 16 | 16 | 0 |
| 4 | MLP | 36 | 36 | 0 |
| 4 | CNN | 16 | 16 | 0 |

Las métricas de todos los trabajos distribuidos coinciden con las del baseline dentro de la tolerancia relativa de 1e-3, en todas las repeticiones.

## 7. Arranque de contenedores

El tiempo de arranque no está incluido en $T_{dist}$ porque los workers ya estaban encendidos. Se midió aparte, en el worker `m5-1` (MacBook Air M5), como el tiempo desde `docker compose up -d` hasta que el log del worker indica que validó el paquete de datos y quedó conectado al coordinador. La imagen ya estaba cargada localmente, por lo que no incluye descarga ni construcción de la imagen.

| Medición | Tiempo (s) |
|---|---|
| 1 | 1 |
| 2 | 1 |
| 3 | 1 |

Un worker queda listo en aproximadamente 1 s (resolución de 1 s) con la imagen ya presente. Una medición previa, hecha justo después de terminar el benchmark de 4 nodos con un procedimiento menos estricto, dio 32 s en el primer arranque; la atribuimos a un arranque con caché fría y no la usamos como valor representativo. Incluso en ese caso, el arranque es despreciable frente a los 575 s del escenario más rápido, y cada nodo se inicia de forma independiente, por lo que añadir nodos no suma tiempos de arranque en serie.

## 8. Análisis

- En el baseline, los trabajos CNN ocupan el 98.4 % del tiempo total. Como cada worker corre una sola CNN a la vez (bulkhead), la reducción depende sobre todo de cuántos nodos pueden repartirse esas 8 CNN.
- Con 1 nodo(s) el conjunto tardó 1677.4 s frente a 1641.2 s del baseline: reducción de -2.21 % (± 1.81), speedup de 0.98× y eficiencia de 98 %.
- Con 2 nodo(s) el conjunto tardó 848.5 s frente a 1641.2 s del baseline: reducción de 48.30 % (± 0.11), speedup de 1.93× y eficiencia de 97 %.
- Con 4 nodo(s) el conjunto tardó 575.4 s frente a 1641.2 s del baseline: reducción de 64.94 % (± 0.20), speedup de 2.85× y eficiencia de 71 %.

### Por qué 4 nodos no alcanza la reducción teórica

Las 8 CNN no duran lo mismo en el baseline: las cuatro con imagen de 32 px tardan entre 71 y 93 s, y las cuatro con imagen de 64 px entre 277 y 377 s. Con 4 workers y reparto dinámico (cada worker pide el siguiente trabajo cuando queda libre), el tiempo total lo fija el worker que acumula más trabajo. Una cota inferior es el promedio, 1629 s / 4 ≈ 407 s (reducción máxima ≈ 75 %), y el trabajo más largo solo ya tarda unos 377 s, por lo que cualquier reparto queda por encima de esa cota. En la repetición 1 el reparto de CNN fue 3, 3, 1 y 1 (sección 5); el worker con más carga fija los 575 s observados. Con 2 nodos el reparto fue 4 y 4 y por eso la eficiencia se mantiene en 97 %. Con 8 trabajos grandes de duración desigual, el límite de la paralelización es el desbalance de los trabajos, no el sistema de coordinación. El nodo `535f8d28c19a` de la sección 5 es el worker de la MacBook Pro M4.

**Limitaciones a tener en cuenta:** la medición de 4 nodos incluye un equipo con otro chip (M4) que además aloja al coordinador; la red es Wi-Fi; el tiempo distribuido no incluye el arranque de los contenedores (sección 7); con un solo nodo no hay ganancia posible, por lo que esa fila sirve de control del costo del sistema.
