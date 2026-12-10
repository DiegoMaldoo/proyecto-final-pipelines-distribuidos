# Proyecto Final: Servidor Distribuido de Pipelines de Entrenamiento

Sistema distribuido que recibe peticiones de entrenamiento (Regresión Lineal, MLP y CNN) sobre **nuScenes mini**, las reparte en paralelo entre varios nodos con **gRPC + Docker**, tolera fallos y reduce el tiempo frente a una ejecución no distribuida.

- Especificación completa: [`docs/especificacion_proyecto.md`](docs/especificacion_proyecto.md)
- Red LAN con varias computadoras: [`docker/LAN.md`](docker/LAN.md)
- Bitácoras de experimentos: [`docs/bitacora_cnn.md`](docs/bitacora_cnn.md) y [`docs/bitacora_experimentos.md`](docs/bitacora_experimentos.md)
- Reporte de medición (1, 2 y 4 nodos): [`docs/reporte_medicion.md`](docs/reporte_medicion.md); datos crudos en [`docs/resultados_medicion/`](docs/resultados_medicion/)

## Arquitectura

```
                          ┌───────────────────────────┐
  Cliente (CLI) ──gRPC──▶ │        COORDINADOR        │ ◀──gRPC── Dashboard (web, :8080)
  submit / grid / status  │  cola de trabajos         │   WatchEvents (stream)
  benchmark / baseline    │  heartbeat · timeout      │
                          │  reintentos · idempotencia│──▶ state/coordinator_state.json
                          └───▲──────────▲──────────▲─┘
              RegisterWorker  │          │          │  ReportProgress / ReportResult
              Heartbeat       │          │          │
                       PullJob│          │          │
                        ┌─────┴───┐ ┌────┴────┐ ┌───┴─────┐
                        │ Worker 1│ │ Worker 2│ │ Worker N│   (Docker, solo CPU)
                        └─────────┘ └─────────┘ └─────────┘
                    cada worker lee su copia local de data/ y escribe results/ y checkpoints/
```

Contrato único entre componentes: [`proto/training_service.proto`](proto/training_service.proto).

Los trabajos son **independientes**: el paralelismo es entre trabajos, no dentro de un entrenamiento. Un grid search se convierte en un trabajo por combinación de hiperparámetros.

## Patrones de diseño

| Patrón | Dónde | Razón |
|---|---|---|
| Coordinador + cola de trabajos | `coordinator/job_queue.py`, `coordinator/server.py` | Un solo lugar con el estado de cada trabajo (pendiente, corriendo, terminado, fallido, reasignado) |
| Health check + heartbeat | `coordinator/health.py`, `worker/agent.py` | Cada worker avisa cada 2 s. Con 3 avisos perdidos se le marca caído y sus trabajos vuelven a la cola. Un worker no listo no recibe trabajos |
| Timeout por modelo | `shared/constants.py`, `worker/executor.py` | LINEAR 180 s, MLP 300 s, CNN 900 s. El worker ejecuta cada trabajo en un proceso hijo y lo termina de verdad al vencer el plazo; el coordinador reasigna |
| Retry con backoff y jitter | `worker/retry.py`, `client/api.py` | Reintenta llamadas gRPC que fallan por causas pasajeras, esperando más cada vez (máximo 5 intentos). Es seguro porque los trabajos son idempotentes |
| Idempotencia (`job_id`) | `shared/utils.py` | `job_id` = SHA-256 de (modelo, configuración, versión de datos, semilla). Enviar o reasignar el mismo trabajo no lo ejecuta dos veces ni duplica su resultado |
| Bulkhead | `worker/executor.py` | Cada worker corre como máximo 2 LINEAR, 2 MLP y 1 CNN a la vez, y cada contenedor tiene límite de CPU y memoria. El dashboard corre en su propio contenedor |
| Consumidores competidores | `PullJob` | Los workers piden trabajo cuando están libres: los rápidos toman más y el reparto se equilibra solo |
| Circuit breaker | `worker/breaker.py` | Si el coordinador falla 3 veces seguidas, el worker deja de llamarlo y vuelve a probar a los 30 s |

## Puesta en marcha desde cero

### 1. Requisitos

Git, Python 3.11 y Docker Desktop (o Docker Engine con Compose). Todo corre solo con CPU.

### 2. Clonar e instalar el entorno de desarrollo

```bash
git clone https://github.com/DiegoMaldoo/proyecto-final-pipelines-distribuidos.git
cd proyecto-final-pipelines-distribuidos
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

### 3. Datos

Los datos **no están en el repositorio**. El paquete oficial se publica en `data/nuscenes-mini-v1/` y contiene `objetos.csv`, `recortes.npy`, `recortes_metadata.csv`, `particion_escenas.json`, `folds.json` y `manifest.json`.

**Opción A: usar el paquete ya preparado.** Descomprímelo dentro de `data/`, de modo que exista `data/nuscenes-mini-v1/manifest.json`. Cada computadora que ejecute workers necesita su propia copia.

**Opción B: regenerarlo desde nuScenes mini** (se hace una sola vez, antes de medir):

```bash
pip install -r requirements-dataprep.txt
python -m data_prep.bootstrap maintenance --nuscenes-root /ruta/a/nuscenes
```

En ambos casos, comprueba la integridad por hashes:

```bash
python -m data_prep.validate_package --data-dir data/nuscenes-mini-v1
```

La partición es **por escena** (5 de entrenamiento, 3 de validación y 2 de prueba) y es la misma para todos los modelos. El worker valida el paquete antes de registrarse y no arranca si no es válido.

### 4. Pruebas

```bash
python -m pytest -q
```

### 5. Levantar el sistema con Docker

```bash
docker compose -f docker/docker-compose.yml up -d --build --scale worker=4
docker compose -f docker/docker-compose.yml ps
```

Se levantan el coordinador (puerto 50051), el dashboard (http://localhost:8080) y 4 workers con 2 CPU y 3 GB cada uno. Para detener todo:

```bash
docker compose -f docker/docker-compose.yml down
```

### 6. Enviar trabajos

Desde la raíz del repositorio, con el entorno activado:

```bash
# Un trabajo
python -m client.cli submit --model LINEAR --config '{"model": "ridge", "alpha": 1.0}'

# Una búsqueda en malla
python -m client.cli grid --model MLP --base-config '{"epochs": 50}' \
  --param-grid '{"hidden_layers": [[32], [64, 32]], "learning_rate": [0.001, 0.01]}'

# Consultar
python -m client.cli list
python -m client.cli status <job_id>
python -m client.cli result <job_id>
```

Los experimentos de las bitácoras se envían con `python -m experiments.enviar experiments/<archivo>.json`.

### 7. Medir la reducción de tiempo

La reducción se mide contra un baseline secuencial (los 34 trabajos del conjunto de referencia, uno tras otro, sin el sistema). El baseline **debe correr dentro del mismo contenedor que usan los workers**: PyTorch da resultados numéricos ligeramente distintos en macOS y en Linux, y compararlos entre sí marcaría un fallo de métricas que no es un error.

```bash
# Baseline: 3 mediciones, guardadas en un archivo
docker compose -f docker/docker-compose.yml run --rm --no-deps worker \
  python -m client.cli baseline --repeats 3 --output results/baseline_medido.json

# Reducción con 1, 2 y 4 workers (levanta cada vez el número de workers que corresponda)
RESET="docker compose -f docker/docker-compose.yml stop coordinator && rm -f state/coordinator_state.json && docker compose -f docker/docker-compose.yml start coordinator"
python -m client.cli benchmark --nodes 4 --repeats 3 --reset-cmd "$RESET" \
  --baseline-file results/baseline_medido.json --output results/bench_4_nodos.json
```

`--reset-cmd` deja el coordinador sin estado antes de cada repetición. Sin eso, la idempotencia devolvería los resultados guardados y el tiempo medido no sería real. El benchmark comprueba además que los 34 trabajos terminen en `DONE`, que los resultados vengan de al menos `--nodes` workers distintos y que las métricas coincidan con las del baseline (tolerancia relativa de 0.1 %).

Resultados medidos (34 trabajos, 2 repeticiones por escenario, 4 equipos en LAN; detalle en [`docs/reporte_medicion.md`](docs/reporte_medicion.md)):

| Nodos | T_base (s) | T_dist (s) | Reducción | Speedup |
|---|---|---|---|---|
| 1 | 1641.2 | 1677.4 | -2.21 % | 0.98× |
| 2 | 1641.2 | 848.5 | 48.30 % | 1.93× |
| 4 | 1641.2 | 575.4 | 64.94 % | 2.85× |

Con 1 nodo no hay ganancia posible (el costo del sistema es de 1 a 3 %). Con 4 nodos la reducción queda por debajo del 75 % teórico porque las 8 CNN duran entre 71 y 377 s y el worker más cargado fija el tiempo total. Las métricas coinciden con el baseline en todos los trabajos.

Cada worker limita los hilos de BLAS y OpenMP a 2 (`ENV` en `docker/Dockerfile.worker`), el número de CPUs de su contenedor. Sin ese límite, con dos trabajos a la vez algunos LINEAR (Lasso) superaban el timeout.

### 8. Varias computadoras (LAN)

Sigue [`docker/LAN.md`](docker/LAN.md): el coordinador corre en una computadora y cada worker externo se levanta con `docker/docker-compose.worker.yml`, indicando `COORDINATOR_ADDR` y un `WORKER_ID` distinto.

Los workers de arquitectura distinta (por ejemplo x86 junto a ARM) pueden dar métricas ligeramente distintas para el mismo trabajo, por la misma razón numérica. Para las mediciones se usan solo equipos de la misma arquitectura.

## Tolerancia a fallos e idempotencia

| Situación | Qué hace el sistema |
|---|---|
| Un worker cae durante un trabajo | El coordinador lo detecta con el heartbeat (unos 7 s), marca el trabajo como reasignado y otro worker lo toma, reanudando desde el último checkpoint |
| Un worker es lento | Al vencer el plazo del modelo, el worker termina el proceso y el coordinador reasigna el trabajo |
| Un trabajo falla repetidamente | Tras 3 intentos queda en `FAILED` |
| Se envía dos veces el mismo trabajo | Devuelve el resultado ya guardado; no se vuelve a entrenar |
| Llega un resultado duplicado (por ejemplo de un worker lento ya reemplazado) | Se descarta: hay un solo resultado por `job_id` |
| Un worker lee un resultado a medias | No puede: modelos, métricas y checkpoints se guardan en un archivo temporal que se renombra al terminar |
| Se repite un trabajo con la misma semilla | Da las mismas métricas. Un trabajo interrumpido y reanudado en otro worker dio exactamente las mismas métricas que uno ejecutado sin interrupción |
| El coordinador se reinicia | Ver abajo |

### Checkpoints

Los pipelines de MLP y CNN guardan un checkpoint por época en `checkpoints/<job_id>/ckpt.pt`. Un trabajo reasignado reanuda desde la última época guardada.

- Si el worker nuevo comparte la carpeta `checkpoints/` con el anterior (todo en una computadora), reanuda con la ruta que le manda el coordinador.
- Si el contenedor se reinicia en una computadora de la LAN, el worker usa su propio checkpoint local.
- **Límite:** si el trabajo pasa a un worker de **otra computadora**, empieza de cero, porque los checkpoints no se sincronizan entre máquinas. Resolverlo requeriría almacenamiento compartido.

### Si el coordinador se cae

El coordinador guarda el estado de la cola en `state/coordinator_state.json` con escritura atómica. Docker lo vuelve a levantar si su proceso termina con error (`restart: unless-stopped`); si alguien lo detiene a mano, se arranca con `docker compose -f docker/docker-compose.yml start coordinator`. Al volver a arrancar:

- Carga la cola desde disco: los trabajos pendientes, terminados y sus resultados no se pierden.
- Los workers se dan cuenta de que ya no están registrados (el latido no es aceptado) y se registran de nuevo en el siguiente latido, unos 2 s. Los trabajos que figuraban como corriendo en un worker que se vuelve a registrar se reintentan, reanudando desde su checkpoint cuando existe.
- Mientras está caído no se aceptan envíos ni se reparten trabajos. Los clientes reintentan con backoff.

El coordinador sigue siendo un punto único de falla: no hay una réplica. Es una decisión deliberada para mantener el sistema simple; se mitiga con el estado en disco y el reinicio.

## Estructura y responsables

| Carpeta | Responsable | Contenido |
|---|---|---|
| `proto/`, `shared/` | Diego M | Contrato gRPC, constantes, `compute_job_id`, escritura atómica |
| `coordinator/` | Diego M | Servidor, cola, grid search, estado en disco, eventos |
| `worker/` | Santiago | Nodo: heartbeat, pull, ejecución en proceso hijo, retry, circuit breaker, bulkhead |
| `pipelines/` (`base`, `linear`, `mlp`) | Diego L | Pipelines Linear y MLP |
| `pipelines/cnn.py`, `experiments/` | Isaac | Pipeline CNN (PyTorch CPU) y experimentos |
| `data_prep/`, `client/` | Enrique | Preparación de nuScenes, cliente, baseline y benchmark |
| `docker/`, `dashboard/` | Jesús | Imágenes, compose, red LAN, dashboard en tiempo real |
| `docs/`, `tests/` | Todos | Documentación y pruebas |
