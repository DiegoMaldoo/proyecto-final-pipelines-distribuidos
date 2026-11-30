# Integración del paquete de datos con `worker/`

**Responsable de preparación de datos:** Enrique  
**Responsable de integración en workers:** Santiago  
**Proyecto:** Servidor de entrenamiento distribuido

## 1. Contexto

El módulo `data_prep/` ya genera, valida y publica el paquete oficial de nuScenes mini.

El paquete se encuentra en:

```text
data/nuscenes-mini-v1/
```

Contiene:

```text
nuscenes-mini-v1/
├── objetos.csv
├── recortes.npy
├── recortes_metadata.csv
├── particion_escenas.json
├── folds.json
└── manifest.json
```

El paquete contiene:

- 18,538 objetos en `objetos.csv`.
- 18,522 recortes RGB de 64 × 64.
- 18,522 registros de metadatos.
- 10 escenas.
- Partición oficial 5/3/2.
- Cuatro folds de validación cruzada.

El paquete ya superó la auditoría estructural y la validación de tamaños y hashes SHA-256.

## 2. Objetivo de la integración

El worker debe comprobar la integridad del paquete antes de declararse disponible para recibir trabajos.

La preparación de datos se realiza una sola vez mediante `data_prep/`. Los workers únicamente consumen el paquete procesado.

**El worker no debe leer nuScenes crudo ni volver a generar recortes, particiones, folds o manifiestos.**

## 3. Comportamiento esperado

El flujo esperado es:

1. El worker inicia.
2. Obtiene la ruta del paquete de datos.
3. Ejecuta la validación de integridad.
4. Si la validación pasa, puede continuar con su inicialización normal.
5. Si la validación falla, no debe declararse disponible ni solicitar trabajos.

La validación debe realizarse antes de que el worker entre en su ciclo de consumo de trabajos.

## 4. Variable de entorno

Propongo utilizar:

```text
WORKER_DATA_DIR
```

Esta variable representa la ruta del directorio que contiene los seis archivos del paquete.

Ejemplo local:

```bash
WORKER_DATA_DIR=./data/nuscenes-mini-v1
```

Ejemplo dentro del contenedor:

```bash
WORKER_DATA_DIR=/app/data
```

La ruta debe poder configurarse sin modificar el código fuente del worker.

## 5. Validación antes de estar listo

La integración debe utilizar el módulo:

```python
data_prep.validate_package
```

Este módulo ya contiene las comprobaciones de identidad del dataset, archivos registrados, tamaños y hashes SHA-256.

La función concreta que invoque el worker debe acordarse con la interfaz pública actual de `validate_package.py`; no se debe duplicar la lógica de validación dentro de `worker/`.

El comportamiento esperado es:

| Resultado | Comportamiento del worker |
|---|---|
| Paquete válido | Puede continuar su inicialización y declararse listo. |
| Archivo faltante | No debe declararse listo. |
| Archivo modificado | No debe declararse listo. |
| Hash incorrecto | No debe declararse listo. |
| Manifiesto inválido | No debe declararse listo. |
| Ruta inexistente | No debe declararse listo. |

Si la validación falla, se debe mostrar un error claro que permita identificar el problema.

## 6. Estado de disponibilidad

La validación debe ocurrir antes del registro o anuncio de disponibilidad del worker.

Si la validación falla:

- El worker no debe anunciarse como disponible.
- No debe solicitar trabajos.
- Debe registrar el motivo del fallo.
- Debe terminar de forma controlada o permanecer en un estado no disponible, según el diseño acordado del worker.

No basta con imprimir un mensaje de advertencia y continuar ejecutando trabajos.

## 7. Docker y permisos

Los datos no deben copiarse dentro de las imágenes Docker.

Se recomienda montar el paquete como volumen de solo lectura:

```yaml
volumes:
  - ./data/nuscenes-mini-v1:/app/data:ro
```

La variable de entorno debe apuntar al directorio montado:

```yaml
environment:
  WORKER_DATA_DIR: /app/data
```

El montaje de solo lectura evita que los workers modifiquen accidentalmente el paquete compartido.

## 8. Responsabilidades

| Enrique — Data Preparation | Santiago — Worker |
|---|---|
| Preparar el dataset | Leer la ruta configurada |
| Generar los seis archivos | Ejecutar la validación al iniciar |
| Aprobar la partición oficial | Bloquear disponibilidad si falla |
| Generar el manifiesto | No modificar los archivos |
| Validar hashes e integridad | Consumir los datos procesados |

## 9. Criterios de aceptación

La integración se considera correcta cuando:

1. Un worker con un paquete válido puede iniciar normalmente.
2. Un paquete con un archivo faltante es rechazado.
3. Un paquete con un archivo modificado es rechazado.
4. Un manifiesto inválido impide que el worker se declare listo.
5. El worker no solicita trabajos cuando la validación falla.
6. El worker no descarga nuScenes ni ejecuta el proceso de preparación.
7. Los datos se pueden montar como volumen de solo lectura.
8. La ruta se configura mediante `WORKER_DATA_DIR`.

## 10. Consideración final

La intención es mantener una separación clara entre preparación y ejecución:

- `data_prep/` prepara y publica el paquete.
- `worker/` valida el paquete al iniciar y consume sus datos.
- `pipelines/` implementa y ejecuta los modelos.

De esta manera, todos los workers utilizan el mismo conjunto de datos y la misma partición oficial, evitando diferencias entre computadoras y ejecuciones.