\# Configuración de la red LAN



\## Requisitos



\- Docker Desktop o Docker Engine.

\- Docker Compose.

\- Computadoras conectadas a la misma red local de confianza.

\- Una copia actualizada del proyecto en cada computadora.

\- Dataset disponible en la carpeta data de cada worker.



\## 1. Obtener la IP del coordinador



En la computadora que ejecutará el coordinador:



```powershell

ipconfig

```



Identificar la dirección IPv4 del adaptador de red activo.



\## 2. Configurar el firewall



En Windows, abrir PowerShell como administrador.



```powershell

New-NetFirewallRule -DisplayName "Pipelines Coordinator" -Direction Inbound -Protocol TCP -LocalPort 50051 -Action Allow -Profile Private -RemoteAddress LocalSubnet



New-NetFirewallRule -DisplayName "Pipelines Dashboard" -Direction Inbound -Protocol TCP -LocalPort 8080 -Action Allow -Profile Private -RemoteAddress LocalSubnet

```



Estas reglas aplican a redes privadas de confianza.



\## 3. Iniciar el sistema principal



Desde la raíz del proyecto:



```powershell

docker compose -f docker/docker-compose.yml up --build --scale worker=4

```



\## 4. Conectar un worker externo



En otra computadora de la misma red:



```powershell

$env:COORDINATOR\\\_ADDR="192.168.1.100:50051"

$env:WORKER\\\_ID="worker-externo-01"



docker compose -f docker/docker-compose.worker.yml up --build

```



Reemplazar la IP de ejemplo por la IP real del coordinador.



Cada worker externo debe tener un identificador diferente.



\## 5. Comprobar la conexión



```powershell

Test-NetConnection 192.168.1.100 -Port 50051

```



El resultado esperado, con el coordinador en ejecución, es:



TcpTestSucceeded : True



\## 6. Acceder al dashboard



Desde un navegador:



http://192.168.1.100:8080



\## 7. Detener los servicios



Sistema principal:



```powershell

docker compose -f docker/docker-compose.yml down

```



Worker externo:



```powershell

docker compose -f docker/docker-compose.worker.yml down

```



\## Consideraciones



\- Las imágenes son compatibles con AMD64 y ARM64 en las pruebas de construcción.

\- PyTorch utiliza exclusivamente CPU.

\- Los archivos de resultados y checkpoints no se sincronizan automáticamente entre computadoras.

\- Las pruebas de integración están pendientes hasta completar los módulos del proyecto.

