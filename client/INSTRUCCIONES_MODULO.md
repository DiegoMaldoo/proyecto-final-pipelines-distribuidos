# Módulo `client/` — Responsable: **Enrique**

## ¿Qué hace?
Es la herramienta del usuario: envía trabajos y grid searches al coordinador, consulta estado y resultados, y corre el **benchmark** de reducción de tiempo (1, 2 y 4 nodos).

## Archivos que debes crear (solo en `client/`)
| Archivo | Contenido |
|---|---|
| `cli.py` | CLI: `submit`, `grid`, `status`, `result`, `list` |
| `api.py` | Funciones que envuelven las llamadas gRPC (con retry/backoff) |
| `reference_set.py` | Define los 34 trabajos del conjunto de referencia (8 Linear + 18 MLP + 8 CNN) |
| `benchmark.py` | Corre T_base (sin distribuir) y T_distribuido, repite N veces, calcula % de reducción |
| `baseline.py` | Ejecución no distribuida de referencia (llama a los pipelines en un solo proceso) |

## Funciones exactas
- `submit_job(addr, model_type, config, seed=DEFAULT_SEED) -> (job_id, already_existed)`
- `submit_grid(addr, model_type, base_config, param_grid, seed=DEFAULT_SEED) -> grid_id`
- `wait_for_grid(addr, grid_id, poll_s=2) -> GridResult`
- `reference_jobs() -> list[dict]` — los 34 trabajos del enunciado.
- `reduction_percent(t_base, t_dist) -> float` — `(t_base - t_dist) / t_base * 100`.
- `run_benchmark(addr, nodes: int, repeats: int = 3) -> dict` — promedio y desviación.

## Reglas
- Misma partición, mismos datos y mismas semillas en todas las mediciones.
- Rama: `feature/client-benchmark`.
