# Proyecto Final: Servidor Distribuido de Pipelines de Entrenamiento

Sistema distribuido que recibe peticiones de entrenamiento (Regresión Lineal, MLP y CNN) sobre **nuScenes mini**, las reparte en paralelo entre varios nodos con **gRPC + Docker**, tolera fallos y reduce el tiempo frente a una ejecución no distribuida.
Especificación completa: [`docs/especificacion_proyecto.md`](docs/especificacion_proyecto.md).
**¿Primera vez con Git/GitHub? Empieza por [`docs/GUIA_EQUIPO.md`](docs/GUIA_EQUIPO.md).**

## Arquitectura general

```
                        ┌──────────────────────────┐
  Cliente (CLI) ──gRPC─▶│      COORDINADOR         │◀──gRPC── Dashboard (web)
  submit/grid/status    │ cola de jobs · heartbeat │   WatchEvents (stream)
                        │ timeout · idempotencia   │
                        └───▲──────────▲─────────▲─┘
                  PullJob / │          │         │ Heartbeat / ReportResult
                            │          │         │
                      ┌─────┴───┐ ┌────┴────┐ ┌──┴──────┐
                      │ Worker 1│ │ Worker 2│ │ Worker N│   (Docker, solo CPU)
                      │ linear  │ │  mlp    │ │  cnn    │
                      └─────────┘ └─────────┘ └─────────┘
                        data/ (objetos.csv, recortes.npy, partición por escena)
```

Contrato único entre componentes: [`proto/training_service.proto`](proto/training_service.proto).

## Patrones de diseño

| Patrón | Dónde | Razón |
|---|---|---|
| Coordinador + cola de trabajos | `coordinator/` | Un solo lugar con el estado de cada job |
| Health check + heartbeat | worker → coordinador | Detectar nodos caídos y reasignar |
| Timeout por modelo | `shared/constants.py` | Una CNN necesita más plazo que una regresión |
| Retry con backoff + jitter | `worker/`, `client/` | Reintentar fallos pasajeros sin saturar |
| Idempotencia (`job_id` SHA-256) | `shared/utils.py` | Reintentos y reasignaciones no duplican resultados |
| Bulkhead | worker | Limitar CNN simultáneas por nodo |
| Consumidores competidores | `PullJob` | Los nodos rápidos toman más trabajo |

## Estructura y responsables

| Carpeta | Responsable | Contenido |
|---|---|---|
| `proto/`, `shared/` | **Diego M** | Contrato gRPC, constantes, `compute_job_id`, escritura atómica |
| `coordinator/` | **Diego M** | Servidor, cola, grid search, estado en disco |
| `worker/` | **Santiago** | Nodo: heartbeat, pull, ejecución, retry, bulkhead |
| `pipelines/` (`base`, `linear`, `mlp`) | **Diego L** | Pipelines Linear y MLP |
| `pipelines/cnn.py` | **Isaac** | Pipeline CNN (PyTorch CPU) |
| `data_prep/`, `client/` | **Enrique** | Preparación de nuScenes y cliente/benchmark |
| `docker/`, `dashboard/` | **Jesús** | Imágenes, compose, red LAN, dashboard en tiempo real |
| `docs/`, `tests/` | Todos (cada quien sus pruebas) | Documentación y pruebas |

Cada carpeta asignada tiene un `INSTRUCCIONES_MODULO.md` con lo que debes crear. **No edites carpetas de otros.**

## Plan de 4 fases

1. **Fase 0 – Base (hecha):** estructura, contrato gRPC compilado, `shared/`, instrucciones por módulo.
2. **Fase 1 – Módulos por separado:** cada quien implementa su carpeta con datos/pruebas locales (coordinador, worker, 3 pipelines, `data_prep`, cliente, Dockerfiles).
3. **Fase 2 – Integración:** todo junto en Docker en una máquina; grid search completo; tolerancia a fallos e idempotencia; checkpoints.
4. **Fase 3 – LAN, medición y entrega:** nodos en varias computadoras, benchmark con 1/2/4 nodos, bitácora (referencia + 3 experimentos propios), dashboard, demo con falla inyectada.

## Puesta en marcha (desarrollo)

```bash
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m pytest                     # deben pasar los tests de shared/ y del contrato
```

Recompilar el contrato (solo Diego M, tras cambiar el `.proto`):

```bash
python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. proto/training_service.proto
```

Los datos (`data/`) **no están en el repo**: Enrique los genera y los comparte por Drive/USB.
