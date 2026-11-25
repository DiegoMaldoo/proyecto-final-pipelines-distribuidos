# Módulo `coordinator/` — Responsable: **Diego M (Líder)**

## ¿Qué hace?
Es el cerebro del sistema. Recibe peticiones del cliente, las convierte en trabajos (jobs), los guarda en una cola y los entrega a los workers que los piden. Detecta workers caídos y reasigna sus trabajos.

## Qué patrones implementas aquí
Cola de trabajos, heartbeat/health check, timeout por trabajo, idempotencia por `job_id`, consumidores competidores (los workers piden con `PullJob`) y circuit breaker.

## Archivos que debes crear (solo dentro de `coordinator/`)
| Archivo | Contenido |
|---|---|
| `server.py` | Clase `CoordinatorServicer` (hereda de `proto.training_service_pb2_grpc.CoordinatorServicer`) y la función `serve(port)` |
| `job_queue.py` | Cola de trabajos + máquina de estados (PENDING→RUNNING→DONE/FAILED/REASSIGNED) |
| `grid.py` | Generación de combinaciones del grid search |
| `health.py` | Monitor de heartbeats (marca caído tras `HEARTBEAT_MISSED_LIMIT` avisos perdidos) |
| `state_store.py` | Guarda/recupera el estado de la cola en disco (usa `atomic_write_json`) |
| `events.py` | Bus de eventos para el stream `WatchEvents` del dashboard |
| `Dockerfile` lo hace Jesús en `docker/`, no aquí |

## Funciones exactas que debes exponer
- `serve(port: int = COORDINATOR_PORT) -> None` — arranca el servidor gRPC.
- `generate_grid(base_config: dict, param_grid: dict) -> list[dict]` — producto cartesiano de hiperparámetros.
- `JobQueue.submit(spec) -> (job_id, already_existed)` — usa `compute_job_id`; si ya existe, NO lo duplica.
- `JobQueue.pull(worker_id, accepted_models) -> JobAssignment | None`
- `JobQueue.report_result(job_id, worker_id, ...) -> Ack` — guarda UN solo resultado por `job_id`; el segundo se descarta (`duplicate=True`).
- `JobQueue.requeue_worker_jobs(worker_id)` — devuelve a la cola los trabajos de un worker caído o con plazo vencido.
- Implementa los 12 RPC de `proto/training_service.proto`. Tipo de modelo inválido → `grpc.StatusCode.INVALID_ARGUMENT`.

## Reglas
- No edites `proto/` ni `shared/` sin avisar (eres el dueño, pero cualquier cambio va por Pull Request y se avisa a todos).
- Rama de trabajo: `feature/coordinator`.
