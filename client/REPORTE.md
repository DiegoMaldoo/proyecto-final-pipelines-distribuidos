# Reporte de implementación y revisión — Módulo `client/`

**Responsable:** Enrique  
**Rama:** `feature/client-benchmark`  
**Proyecto:** Sistema distribuido de entrenamiento de modelos  
**Estado:** Implementación inicial completada; auditoría contractual en progreso e integración pendiente.

---

## 1. Objetivo del módulo

El módulo `client/` proporciona la interfaz de usuario del sistema distribuido de entrenamiento. Sus responsabilidades son:

- Enviar trabajos individuales al coordinador.
- Enviar búsquedas de hiperparámetros mediante Grid Search.
- Consultar el estado y los resultados de los trabajos.
- Listar los trabajos registrados.
- Ejecutar un baseline secuencial.
- Comparar el tiempo de ejecución secuencial contra el distribuido.
- Calcular el porcentaje de reducción de tiempo.
- Verificar que los resultados distribuidos coincidan con los del baseline.

El desarrollo se realizó exclusivamente dentro de `client/`, incluyendo sus pruebas.

## 2. Archivos implementados

| Archivo | Responsabilidad |
|---|---|
| `api.py` | Wrappers de comunicación gRPC con el coordinador. |
| `baseline.py` | Ejecución secuencial de los trabajos de referencia. |
| `benchmark.py` | Medición, comparación y cálculo de reducción de tiempo. |
| `cli.py` | Interfaz de línea de comandos. |
| `reference_set.py` | Definición del conjunto de 34 trabajos de referencia. |
| `test_api.py` | Pruebas de las funciones de comunicación. |
| `test_baseline.py` | Pruebas del baseline. |
| `test_benchmark.py` | Pruebas de medición y comparación. |
| `test_cli.py` | Pruebas de los comandos CLI. |
| `test_reference_set.py` | Pruebas del conjunto de referencia. |

## 3. Funcionalidades implementadas

### 3.1. API gRPC

Se implementaron las funciones para enviar trabajos y grids, consultar estados y resultados, y listar trabajos.

Funciones principales:

- `submit_job()`
- `submit_grid()`
- `wait_for_grid()`
- `get_job_status()`
- `get_result()`
- `get_grid_result()`
- `list_jobs()`

La dirección predeterminada del coordinador es `localhost:50051`.

La implementación utiliza las constantes compartidas del proyecto para valores como la semilla predeterminada y la versión del dataset.

Se utiliza `CoordinatorStub` y las seis RPC acordadas:

- `SubmitJob`
- `SubmitGridSearch`
- `GetJobStatus`
- `GetResult`
- `GetGridResult`
- `ListJobs`

La serialización de las configuraciones se realiza mediante `canonical_json()`.

### 3.2. CLI

Se implementaron los siguientes comandos:

| Comando | Función |
|---|---|
| `submit` | Enviar un trabajo individual. |
| `grid` | Enviar una búsqueda de hiperparámetros. |
| `status` | Consultar el estado de un trabajo. |
| `result` | Consultar el resultado de un trabajo. |
| `list` | Listar los trabajos registrados. |

La ayuda general fue comprobada mediante:

`python -m client.cli --help`

Los cinco comandos aparecen correctamente y se realizaron pruebas unitarias para cada uno.

### 3.3. Conjunto de referencia

Se implementó un conjunto de 34 trabajos:

| Modelo | Cantidad |
|---|---:|
| LINEAR | 8 |
| MLP | 18 |
| CNN | 8 |
| **Total** | **34** |

El conjunto se organiza en tres grids, uno por modelo.

Las configuraciones propuestas son:

- LINEAR: ridge y lasso, con cuatro valores de alpha.
- MLP: tres arquitecturas, tres tasas de aprendizaje y dos cantidades de épocas.
- CNN: dos cantidades de filtros, dos tasas de aprendizaje y dos tamaños de imagen.

Los valores están definidos como constantes al inicio de `reference_set.py`, para poder modificarlos desde un solo lugar.

**Pendiente de confirmación:** Diego L debe confirmar las configuraciones de MLP e Isaac las de CNN. También debe comprobarse que cada trabajo CNN cumpla la duración mínima de 60 segundos indicada para el proyecto.

### 3.4. Baseline

Se implementó el módulo para ejecutar los trabajos de referencia de forma secuencial y registrar información temporal.

El baseline:

- Utiliza `pipelines.base.get_pipeline()` para obtener el pipeline correspondiente.
- Ejecuta los trabajos en un solo proceso, sin comunicación gRPC.
- Calcula el `job_id` mediante `shared.utils.compute_job_id()`.
- Utiliza el modelo, la configuración limpia, la versión del dataset y la semilla para calcular el identificador.
- Agrega las rutas de resultados y checkpoints después de calcular el identificador.
- Separa los archivos generados por ejecución mediante un `run_id`.
- Registra los tiempos individuales y el tiempo total.

La interfaz de `BasePipeline` fue revisada y coincide con la forma en que se instancia y ejecuta cada pipeline desde el baseline.

### 3.5. Benchmark

Se implementó la función:

`run_benchmark(addr, nodes, repeats=3)`

El benchmark contempla:

- Ejecución del conjunto de referencia.
- Envío de tres grids al coordinador.
- Medición del tiempo distribuido desde el primer envío hasta la finalización del último grid.
- Comparación de resultados contra el baseline.
- Verificación de los 34 resultados recibidos.
- Seguimiento de los identificadores de worker.
- Repeticiones de la medición.
- Cálculo del promedio y la desviación estándar.
- Cálculo del porcentaje de reducción.

La tolerancia relativa implementada para comparar métricas es `1e-3`, propuesta que debe confirmarse con el equipo.

La fórmula de reducción utilizada es:

`(T_base - T_distribuido) / T_base * 100`

La limpieza del estado distribuido entre repeticiones se deja a cargo del operador, de acuerdo con la regla de idempotencia del proyecto. El cliente no modifica Docker ni elimina automáticamente directorios del sistema.

## 4. Pruebas realizadas

Se ejecutó la suite completa:

`pytest -v client/`

Resultado:

| Archivo de pruebas | Pruebas aprobadas |
|---|---:|
| `test_api.py` | 10 |
| `test_baseline.py` | 2 |
| `test_benchmark.py` | 12 |
| `test_cli.py` | 10 |
| `test_reference_set.py` | 7 |
| **Total** | **41** |

**Resultado: 41 pruebas aprobadas, 0 fallidas.**

También se verificó que el CLI muestra correctamente su ayuda general.

Estas pruebas validan el comportamiento cubierto por los tests unitarios. No representan todavía una validación completa del sistema distribuido en una red real.

## 5. Archivos que se subirán al repositorio

Se propone subir exclusivamente los siguientes archivos:

```text
client/
├── api.py
├── baseline.py
├── benchmark.py
├── cli.py
├── reference_set.py
├── test_api.py
├── test_baseline.py
├── test_benchmark.py
├── test_cli.py
└── test_reference_set.py
```

Estos archivos corresponden al alcance asignado al responsable del módulo `client/`.

## 6. Archivos que no se subirán como parte de este cambio

No se deben modificar ni incluir cambios de otros módulos:

- `proto/`
- `shared/`
- `coordinator/`
- `worker/`
- `pipelines/`
- `docker/`
- `data_prep/`

Tampoco se deben agregar al commit:

- Dataset de nuScenes.
- Imágenes y archivos de entrenamiento.
- Resultados generados.
- Checkpoints.
- Estado temporal del coordinador.
- Entornos virtuales.
- Cachés de Python o pytest.
- Archivos temporales de ejecución.

Los archivos compartidos del proyecto deben mantenerse bajo la responsabilidad de sus respectivos integrantes.

## 7. Pendientes antes de considerar el módulo terminado

1. Revisar el contrato de retry y los errores transitorios.
2. Confirmar las claves y valores de las configuraciones de los modelos.
3. Verificar el cálculo de `job_id` en el baseline.
4. Confirmar que baseline y distribución usan los mismos datos, particiones y semillas.
5. Confirmar la tolerancia `1e-3` con el equipo.
6. Ejecutar pruebas de integración con coordinador y workers.
7. Realizar las mediciones reales con 1, 2 y 4 workers.
8. Verificar que cada repetición comienza con un estado limpio.
9. Revisar que la rama de trabajo esté actualizada respecto a `main`.

## 8. Estado de entrega

El módulo `client/` cuenta con sus cinco archivos funcionales y cinco archivos de pruebas. La suite unitaria completa tiene 41 pruebas aprobadas.

La implementación está lista para una revisión contractual antes de preparar el commit y solicitar la integración mediante Pull Request.

No se considera validado el rendimiento distribuido hasta ejecutar el benchmark con coordinador y workers reales.

## 9. Auditoría técnica: cumplimiento y validaciones con el equipo

Durante la revisión del código se contrastaron los archivos del cliente con las instrucciones del módulo, los contratos compartidos y los criterios acordados con los integrantes responsables de los demás componentes.

Este apartado distingue los puntos comprobados directamente en el código de aquellos que requieren coordinación, confirmación o pruebas en el entorno real.

### 9.1. Aspectos comprobados que cumplen

**API y comunicación gRPC**

- Se utiliza `CoordinatorStub`.
- Están implementadas las seis RPC requeridas.
- Se importa `DATASET_VERSION` y `DEFAULT_SEED` desde `shared/constants.py`.
- Se utiliza `canonical_json()` para serializar las configuraciones.
- Se utiliza el mecanismo compartido `retry_with_backoff()` de `worker/retry.py`.
- El mecanismo compartido reintenta exclusivamente `UNAVAILABLE` y `DEADLINE_EXCEEDED`.
- Se utiliza backoff exponencial con jitter y los valores configurados en `shared/constants.py`.

**Baseline**

- Se ejecutan los trabajos secuencialmente en un solo proceso.
- Se utiliza `pipelines.base.get_pipeline()`.
- La firma del constructor del pipeline coincide con la utilizada por el baseline.
- Se calcula el `job_id` con `shared.utils.compute_job_id()`.
- El identificador se calcula antes de agregar las rutas de resultados y checkpoints.
- Se separan los directorios de resultados y checkpoints del baseline respecto a los del sistema distribuido.
- Se registran los tiempos individuales y totales.

**Conjunto de referencia**

- Se generan 34 trabajos.
- Se distribuyen en 8 LINEAR, 18 MLP y 8 CNN.
- Se definen tres grids.
- Los parámetros están centralizados en constantes al inicio de `reference_set.py`.
- Se utiliza la semilla predeterminada compartida.

**Benchmark**

- Se envían los tres grids.
- Se espera a que los tres terminen.
- El cronómetro comienza antes del primer envío y termina después de esperar al último grid.
- Se comprueba que se reciban 34 resultados.
- Se comparan los resultados mediante `job_id`.
- Se comparan métricas numéricas y estructuras de listas, incluyendo matrices de confusión.
- Se calcula el porcentaje de reducción.
- Se calculan promedios y desviaciones estándar de las repeticiones.
- Se registran los identificadores de los workers que ejecutaron trabajos.

### 9.2. Aspectos que requieren revisión o mejora antes de la validación oficial

Los siguientes puntos no deben confundirse con fallos confirmados del sistema completo. Son verificaciones adicionales identificadas durante la auditoría del código:

1. **Estado exitoso de los trabajos:** el benchmark comprueba que los grids hayan terminado y que existan 34 resultados, pero debe verificarse que todos los trabajos hayan finalizado correctamente y no solamente que el grid esté marcado como terminado.

2. **Cantidad de workers:** actualmente se comprueba que el número de workers distintos sea al menos el solicitado. Durante las pruebas reales se debe confirmar que el entorno tenga exactamente la cantidad esperada para cada escenario y que no existan workers adicionales de ejecuciones anteriores.

3. **Consistencia de resultados:** debe verificarse que las métricas del baseline y las distribuidas se obtengan con los mismos datos, particiones y semillas, y que los pipelines implementados respeten el formato de métricas acordado.

4. **Tolerancia numérica:** `1e-3` está implementada como tolerancia relativa propuesta. El equipo debe confirmar si es apropiada para todas las métricas, especialmente cuando una métrica de referencia está cerca de cero.

5. **Limpieza entre repeticiones:** debido a la idempotencia, el operador debe limpiar el estado distribuido antes de cada repetición. El procedimiento acordado contempla detener Docker Compose, eliminar `state/`, `results/` y `checkpoints/`, y volver a levantar el entorno. Debe probarse que este procedimiento funcione correctamente.

6. **Valores definitivos del conjunto de referencia:** los parámetros de MLP y CNN siguen siendo propuestas provisionales hasta recibir la confirmación de Diego L e Isaac.

7. **Duración de CNN:** debe medirse la duración individual de los trabajos CNN y ajustar las épocas si no se cumple el mínimo de 60 segundos.

8. **Prueba de integración:** las 41 pruebas unitarias aprobadas no sustituyen la prueba con un coordinador y workers reales. Debe verificarse la comunicación, la ejecución, la recuperación y la consulta de resultados en el entorno acordado.

### 9.3. Validaciones que requieren coordinación con los demás integrantes

| Responsable o participantes | Validación requerida |
|---|---|
| Diego L | Confirmar arquitecturas, tasas de aprendizaje y épocas definitivas de MLP. |
| Isaac | Confirmar filtros, tasas de aprendizaje, tamaños de imagen y épocas definitivas de CNN. |
| Responsable de pipelines | Confirmar que las configuraciones y métricas devueltas coinciden con el contrato del cliente. |
| Responsable del coordinador | Confirmar el comportamiento de `SubmitGridSearch`, `GetGridResult`, los estados finales y la idempotencia. |
| Responsable de infraestructura | Confirmar el procedimiento de limpieza y el escalado de workers a 1, 2 y 4. |
| Equipo del proyecto | Confirmar la tolerancia `1e-3` y los criterios de comparación de métricas. |
| Equipo completo | Ejecutar el benchmark oficial y revisar los resultados de rendimiento. |

### 9.4. Criterio para considerar finalizado el módulo

El módulo podrá considerarse terminado para su entrega cuando:

- Los valores definitivos de los modelos hayan sido confirmados.
- Los contratos de configuración y resultados estén alineados con los pipelines.
- Se hayan atendido las verificaciones identificadas en el benchmark.
- El benchmark se haya ejecutado correctamente con 1, 2 y 4 workers.
- Se haya comprobado que las mediciones usan ejecuciones independientes y estado limpio.
- El equipo haya validado la comparación de métricas y la tolerancia.
- Los resultados de rendimiento estén documentados.

**Conclusión de la auditoría:** la implementación del cliente cumple estructuralmente con los contratos revisados y cuenta con 41 pruebas unitarias aprobadas. Los pendientes restantes corresponden principalmente a confirmaciones de configuración, validaciones de integración y mediciones en el entorno distribuido real. No se debe presentar el rendimiento como validado hasta completar esas actividades.