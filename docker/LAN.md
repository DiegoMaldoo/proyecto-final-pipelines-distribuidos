# Configuración de la red LAN

Guía para correr el coordinador en una computadora y workers en otras de la misma red.

## Requisitos

- Docker Desktop (Mac o Windows) o Docker Engine (Linux), con Docker Compose.
- Todas las computadoras en la **misma red local de confianza**.
- Una copia actualizada del proyecto en cada computadora (`git pull origin main`).
- El paquete de datos de nuScenes en la carpeta `data/` de **cada** computadora que ejecute workers
  (Enrique lo comparte por Drive; debe quedar en `data/nuscenes-mini-v1/`).

## 1. Obtener la IP del coordinador

En la computadora que ejecutará el coordinador.

**Windows (PowerShell):**

```powershell
ipconfig
```

Busca la dirección IPv4 del adaptador activo.

**Mac:**

```bash
ipconfig getifaddr en0
```

Si no devuelve nada, prueba con `en1`.

## 2. Permitir las conexiones entrantes

**Windows:** abre PowerShell como administrador.

```powershell
New-NetFirewallRule -DisplayName "Pipelines Coordinator" -Direction Inbound -Protocol TCP -LocalPort 50051 -Action Allow -Profile Private -RemoteAddress LocalSubnet

New-NetFirewallRule -DisplayName "Pipelines Dashboard" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -Profile Private -RemoteAddress LocalSubnet
```

Estas reglas solo aplican a redes privadas de confianza.

**Mac:** la primera vez que Docker reciba una conexión externa, macOS preguntará si
permite conexiones entrantes. Pulsa **Permitir**.

## 3. Iniciar el sistema principal

Desde la raíz del proyecto (Windows y Mac):

```bash
docker compose -f docker/docker-compose.yml up --build --scale worker=4
```

## 4. Conectar un worker externo

En **otra** computadora de la misma red. Cada worker externo necesita un
`WORKER_ID` **distinto**; si falta, Docker se detiene con un mensaje.

**Windows (PowerShell):**

```powershell
$env:COORDINATOR_ADDR="192.168.1.100:50051"
$env:WORKER_ID="worker-externo-01"

docker compose -f docker/docker-compose.worker.yml up --build
```

**Mac:**

```bash
COORDINATOR_ADDR=192.168.1.100:50051 WORKER_ID=worker-mac-01 \
  docker compose -f docker/docker-compose.worker.yml up --build
```

Reemplaza la IP de ejemplo por la IP real del coordinador.

## 5. Comprobar la conexión

**Windows:**

```powershell
Test-NetConnection 192.168.1.100 -Port 50051
```

Con el coordinador en ejecución, debe decir `TcpTestSucceeded : True`.

**Mac:**

```bash
nc -vz 192.168.1.100 50051
```

Debe decir que la conexión fue exitosa (`succeeded`).

## 6. Acceder al dashboard

Desde un navegador de cualquier computadora de la red:

```
http://192.168.1.100:8080
```

## 7. Detener los servicios

Sistema principal:

```bash
docker compose -f docker/docker-compose.yml down
```

Worker externo:

```bash
docker compose -f docker/docker-compose.worker.yml down
```

## Consideraciones

- Las imágenes se construyeron para AMD64 y ARM64 (Windows y Mac).
- PyTorch utiliza exclusivamente CPU.
- Los resultados y checkpoints **no se sincronizan** entre computadoras: los de un worker
  externo quedan en su propia carpeta.
- Las pruebas de integración están pendientes hasta completar los módulos del proyecto.