# Módulo `worker/` — Responsable: **Santiago**

## ¿Qué hace?
Es el nodo que ejecuta trabajos. Se registra con el coordinador, manda heartbeats, **pide** trabajo cuando tiene cupo (consumidores competidores), ejecuta el pipeline correcto y reporta progreso y resultado.

## Archivos que debes crear (solo dentro de `worker/`)
| Archivo | Contenido |
|---|---|
| `main.py` | Punto de entrada: lee variables de entorno (`COORDINATOR_ADDR`, `WORKER_ID`) y arranca el bucle |
| `agent.py` | Bucle principal: registrar → heartbeat en hilo aparte → `PullJob` → ejecutar → `ReportResult` |
| `executor.py` | Ejecuta un trabajo con timeout, bulkhead por modelo y checkpoints |
| `retry.py` | Reintento con backoff exponencial + jitter (constantes en `shared/constants.py`) |
| `breaker.py` | Circuit breaker hacia el coordinador (opcional pero recomendado) |

## Funciones exactas que debes exponer
- `run_worker(coordinator_addr: str, worker_id: str) -> None` — bucle completo del nodo.
- `retry_with_backoff(fn, max_attempts=RETRY_MAX_ATTEMPTS, ...) -> Any` — solo reintenta errores pasajeros (`UNAVAILABLE`, `DEADLINE_EXCEEDED`).
- `execute_job(assignment) -> dict` — llama `pipelines.base.get_pipeline(model_type)`, pasa `on_progress` y devuelve métricas.
- `BulkheadPool(capacity: dict)` — límite de trabajos simultáneos por modelo (`WORKER_CAPACITY`).
- Guarda modelo y métricas con `shared.utils.atomic_write_*` en `results/<job_id>/`.
- El heartbeat debe enviar `ready=False` hasta que el nodo esté listo (health check).

## Reglas
- Tú NO escribes los pipelines (son de Diego L e Isaac); solo los llamas por la interfaz de `pipelines/base.py`.
- Rama de trabajo: `feature/worker`.
