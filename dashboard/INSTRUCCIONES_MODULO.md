# Módulo `dashboard/` — Responsable: **Jesús**  (punto extra)

## ¿Qué hace?
Página web en tiempo real que muestra nodos vivos/caídos, cola y trabajos (pendiente, corriendo, terminado, fallido, reasignado), avance por trabajo (época y pérdida) y métricas finales. Corre en **su propio contenedor**: si se cae, el sistema sigue entrenando.

## Archivos que debes crear (solo en `dashboard/`)
| Archivo | Contenido |
|---|---|
| `app.py` | Servidor web (Flask o FastAPI) que consume `WatchEvents` y empuja a la página |
| `event_client.py` | Cliente gRPC con reconexión (retry/backoff) al stream `WatchEvents` |
| `state.py` | Estado en memoria reconstruido a partir de los eventos |
| `static/` y `templates/` | HTML/JS de la página (se actualiza sola con SSE o WebSocket, sin recargar) |

## Funciones exactas
- `run_dashboard(coordinator_addr: str, port: int = DASHBOARD_PORT) -> None`
- `apply_event(state: dict, event: ClusterEvent) -> dict` — actualiza nodos/trabajos.
- Endpoint `GET /api/state` (foto actual) y `GET /stream` (eventos en vivo).

## Debe verse
Al detener un worker en la demo: sale como caído y sus trabajos aparecen como reasignados.

## Reglas
- Solo lee del coordinador; nunca lo bloquea.
- Rama: `feature/docker-lan` (compartida con docker, ambos son tuyos) o `feature/dashboard`.
