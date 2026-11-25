# Módulo `docker/` — Responsable: **Jesús**

## ¿Qué hace?
Empaqueta todo en contenedores y deja la red LAN lista para correr coordinador y workers en varias computadoras (Macs ARM y PC Windows).

## Archivos que debes crear (solo en `docker/`)
| Archivo | Contenido |
|---|---|
| `Dockerfile.coordinator` | Imagen del coordinador |
| `Dockerfile.worker` | **Imagen de nodo**: Python y librerías con versión exacta (`requirements.txt`), PyTorch CPU, las 3 plantillas de pipeline |
| `Dockerfile.dashboard` | Imagen del dashboard (contenedor aislado) |
| `docker-compose.yml` | Coordinador + N workers + dashboard; límites `cpus` y `mem_limit`; volúmenes `data/`, `results/`, `checkpoints/`, `state/` |
| `docker-compose.worker.yml` | Solo un worker, para levantarlo en otra computadora apuntando al coordinador por IP |
| `LAN.md` | Guía de red: IP del coordinador, puertos (50051, 8080), firewall de Windows, prueba de conectividad |

## Requisitos de la especificación
- **Solo CPU**, versiones fijas (nada de `latest`).
- **Healthcheck** en el contenedor del worker (listo para recibir trabajos).
- **Límites de recursos** por contenedor (que una CNN no tire al nodo).
- Compatibilidad **arm64** (Macs) y **amd64** (Windows): probar construcción en ambas.
- Variables de entorno: `COORDINATOR_ADDR`, `WORKER_ID`.

## Funciones/comandos que debe soportar
- `docker compose -f docker/docker-compose.yml up --build --scale worker=4`
- `docker compose -f docker/docker-compose.worker.yml up` con `COORDINATOR_ADDR=<ip>:50051`

## Reglas
- Rama: `feature/docker-lan`.
