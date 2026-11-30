# Módulo de Preparación y Validación de Datos (`data_prep/`)

**Proyecto:** Servidor de entrenamiento distribuido  
**Responsable:** Enrique — Data Preparation  
**Dataset:** nuScenes mini (`v1.0-mini`)  
**Versión de documentación:** 2.0  
**Estado:** Preparación, automatización y auditoría completadas

---

## 1. Objetivo del módulo

El módulo `data_prep/` transforma el dataset original nuScenes mini en un paquete de datos estructurado, reproducible y compartido por los modelos del proyecto.

El proyecto contempla tres modelos:

- Regresión lineal.
- Perceptrón multicapa (MLP).
- Red neuronal convolucional (CNN).

Cada modelo consume una representación diferente. Los modelos tabulares utilizan características de los objetos anotados, mientras que la CNN utiliza recortes de imágenes asociados a dichos objetos.

La responsabilidad de este módulo es preparar los datos una sola vez, establecer una partición común por escenas y verificar la integridad del paquete antes de distribuirlo.

**Ningún worker debe leer ni procesar directamente el dataset original de nuScenes.**

## 2. Dataset de origen

Se utiliza nuScenes mini, versión `v1.0-mini`, que contiene 10 escenas.

El dataset original proporciona:

- Anotaciones de objetos.
- Categorías.
- Dimensiones y posiciones.
- Información de visibilidad.
- Puntos LiDAR y radar.
- Datos de cámaras y calibración.
- Relaciones entre escenas, muestras y anotaciones.

Los archivos originales no se modifican. El proceso extrae la información necesaria y construye archivos independientes para los modelos.

La ruta del dataset original se proporciona durante la ejecución. En el equipo de desarrollo se utilizó:

```text
/Users/enrique/datasets/nuscenes
```

**Importante:** se debe proporcionar la carpeta raíz que contiene `v1.0-mini`, no la carpeta `v1.0-mini` directamente, porque el SDK utiliza el nombre de versión para localizar los metadatos.

## 3. Arquitectura del módulo

La estructura actual de `data_prep/` es:

```text
data_prep/
├── __init__.py
├── config.py
├── prepare_data.py
├── split.py
├── verify_data.py
├── bootstrap.py
├── create_manifest.py
├── validate_package.py
├── analyze_split_candidates.py
├── generate_splits.py
├── check_outputs.py
├── visualizar_recorte.py
├── approvals/
│   └── approved_partition.json
└── REPORTE.md
```

### Responsabilidad de los archivos

| Archivo | Responsabilidad |
|---|---|
| `config.py` | Centraliza rutas, nombres, dimensiones, clases y parámetros del dataset. |
| `prepare_data.py` | Extrae los objetos y genera los recortes de imágenes. |
| `split.py` | Contiene la lógica de particionamiento, evaluación de candidatos y generación de folds. |
| `verify_data.py` | Realiza la auditoría estructural de los archivos generados. |
| `bootstrap.py` | Orquesta el proceso completo de mantenimiento y publicación del paquete. |
| `create_manifest.py` | Genera el manifiesto con estadísticas, tamaños y hashes de los archivos. |
| `validate_package.py` | Comprueba la identidad del dataset y la integridad de los archivos registrados en el manifiesto. |
| `analyze_split_candidates.py` | Analiza alternativas de particionamiento. |
| `generate_splits.py` | Herramienta auxiliar para generar particiones. |
| `check_outputs.py` | Comprueba los archivos de salida. |
| `visualizar_recorte.py` | Herramienta auxiliar para inspeccionar recortes. |
| `approvals/approved_partition.json` | Conserva la partición oficial aprobada. |

Los scripts auxiliares no sustituyen al flujo principal de mantenimiento.

## 4. Archivos de salida

El paquete oficial se publica en:

```text
data/
└── nuscenes-mini-v1/
    ├── objetos.csv
    ├── recortes.npy
    ├── recortes_metadata.csv
    ├── particion_escenas.json
    ├── folds.json
    └── manifest.json
```

### 4.1 `objetos.csv`

Contiene una fila por anotación de objeto.

Incluye información como:

- Categoría.
- Dimensiones.
- Distancia al vehículo.
- Visibilidad: texto descriptivo (`visibility`) y nivel numérico `visibility_level`, entero de 1 a 4 (de menos a más visible).
- Número de puntos LiDAR.
- Número de puntos radar.
- Velocidad y componentes disponibles.
- Identificadores de anotación, muestra y escena.

Su consumidor principal son los modelos tabulares.

La variable `num_lidar_pts` puede utilizarse como variable objetivo de regresión. No debe incluirse simultáneamente como característica de entrada cuando se predice esa misma variable, porque produciría fuga directa de información.

### 4.2 `recortes.npy`

Contiene los recortes RGB utilizados por la CNN.

| Propiedad | Valor |
|---|---|
| Formato | NumPy |
| Dimensiones | `(18522, 64, 64, 3)` |
| Resolución | 64 × 64 píxeles |
| Canales | RGB |
| Tipo de dato | `uint8` |

Los recortes se obtienen mediante la proyección de las anotaciones sobre las imágenes de las cámaras.

Las anotaciones sin una proyección válida no generan un recorte. No se inventan imágenes para sustituirlas.

### 4.3 `recortes_metadata.csv`

Conserva la correspondencia entre cada recorte y su información de origen.

Incluye la trazabilidad necesaria para relacionar el índice del arreglo NumPy con la anotación, la escena, la etiqueta y los datos de la proyección.

La correspondencia debe mantenerse:

```python
image = recortes[crop_index]
metadata = recortes_metadata.iloc[crop_index]
```

No se debe ordenar o filtrar el CSV independientemente del arreglo NumPy.

### 4.4 `particion_escenas.json`

Contiene la partición oficial del dataset.

La asignación se realiza por escena, no por imagen individual. El archivo incluye la información de la partición y sus metadatos de generación.

Todos los modelos deben respetar la misma asignación.

### 4.5 `folds.json`

Contiene cuatro folds de validación cruzada agrupados por escena.

Se utilizan las ocho escenas de desarrollo:

- Cada fold tiene seis escenas de entrenamiento.
- Cada fold tiene dos escenas de validación.
- Cada escena de desarrollo aparece una vez como validación.
- Las dos escenas reservadas para test no participan en los folds.

La validación cruzada es un mecanismo experimental adicional y no sustituye la partición oficial.

### 4.6 `manifest.json`

Registra la identidad del dataset, estadísticas, tamaños y hashes SHA-256 de los cinco archivos de datos.

El manifiesto permite comprobar que los archivos recibidos corresponden al paquete generado y que no fueron modificados accidentalmente.

El manifiesto no registra su propio hash.

## 5. Etiquetas de la CNN

La CNN utiliza tres clases:

| Etiqueta | Regla |
|---|---|
| `vehiculo` | Categorías que comienzan con `vehicle.` |
| `peaton` | Categorías que comienzan con `human.pedestrian.` |
| `otros` | Categorías restantes |

La categoría original se conserva en los metadatos y se agrega una etiqueta agrupada para clasificación.

### Distribución global obtenida

| Clase | Recortes | Porcentaje aproximado |
|---|---:|---:|
| Vehículo | 9,642 | 52.06% |
| Peatón | 5,040 | 27.21% |
| Otros | 3,840 | 20.73% |
| **Total** | **18,522** | **100%** |

## 6. Particionamiento por escenas

### 6.1 Justificación

Una división aleatoria de recortes podría colocar imágenes de una misma escena en entrenamiento y validación o test.

Esto produciría riesgo de fuga de información, ya que los recortes de una escena comparten condiciones visuales, entorno y secuencias temporales.

Por ello, la unidad de particionamiento es `scene_token`.

**Una escena debe pertenecer a un solo conjunto.**

### 6.2 Evaluación de candidatos

El proceso considera tres tamaños:

| Estrategia | Train | Validación | Test |
|---|---:|---:|---:|
| Candidato A | 5 | 3 | 2 |
| Candidato B | 7 | 1 | 2 |
| Candidato C | 6 | 2 | 2 |

La búsqueda evalúa las asignaciones posibles, calcula las distribuciones de clase y utiliza los parámetros definidos en `config.py`.

La evaluación considera:

- Pesos de distribución por clase.
- Un mínimo de 300 ejemplos por clase y partición.
- Diferencias entre las proporciones de clase y la distribución global.
- Una puntuación para comparar candidatos válidos.

El mínimo se estableció en 300 porque la escena
`cc8c0bf57f984915a77078b10eb33198` concentra 2,568 de los
3,840 ejemplos de la clase `otros`. Al exigir 500 ejemplos
por clase y partición, las alternativas válidas dejaban esta
escena fuera del conjunto de entrenamiento.

La partición oficial aprobada asigna esta escena a train para
mejorar la representación de la clase `otros` durante el
entrenamiento.

El score es un criterio interno para comparar particiones. No es una métrica de rendimiento de los modelos.

La búsqueda es informativa: **no modifica automáticamente la partición oficial aprobada**.

### 6.3 Partición oficial

La partición oficial aprobada es 5/3/2:

| Conjunto | Escenas | Recortes | Vehículos | Peatones | Otros |
|---|---:|---:|---:|---:|---:|
| Train | 5 | 12,215 | 5,958 | 3,435 | 2,822 |
| Validación | 3 | 3,600 | 2,285 | 976 | 339 |
| Test | 2 | 2,707 | 1,399 | 629 | 679 |
| **Total** | **10** | **18,522** | **9,642** | **5,040** | **3,840** |

La escena `cc8c0bf57f984915a77078b10eb33198`, que concentra
2,568 ejemplos de la clase `otros`, se encuentra en train.

**Consideraciones experimentales:**

- La clase `otros` tiene 339 ejemplos en validación, por lo que
  sus métricas pueden presentar mayor variabilidad.
- El conjunto de test contiene únicamente dos escenas.
- Se recomienda complementar accuracy con balanced accuracy
  y matriz de confusión, prestando atención al rendimiento
  individual de cada clase.
- La partición se realiza por escena para evitar que imágenes
  de una misma escena aparezcan en diferentes conjuntos.

## 7. Validación cruzada

Se generan cuatro folds sobre las ocho escenas de desarrollo.

Cada fold utiliza seis escenas para entrenamiento y dos para validación. Las dos escenas de test permanecen excluidas.

Esta estrategia permite estudiar la estabilidad de los modelos ante diferentes subconjuntos de escenas.

No se deben utilizar los resultados de test para seleccionar modelos ni ajustar hiperparámetros.

## 8. Automatización del proceso: `bootstrap.py`

Inicialmente, la preparación y las verificaciones se ejecutaban mediante pasos separados.

Posteriormente se implementó `bootstrap.py` para automatizar el flujo completo de mantenimiento.

El proceso contempla las siguientes etapas:

1. Crear un directorio temporal de preparación.
2. Extraer la información tabular.
3. Generar los recortes y sus metadatos.
4. Analizar candidatos de partición.
5. Aplicar la partición oficial aprobada.
6. Generar y validar los cuatro folds.
7. Generar el manifiesto.
8. Ejecutar la auditoría estructural.
9. Validar los tamaños y hashes del paquete.
10. Publicar el paquete oficial solamente si todas las validaciones pasan.

Los archivos se preparan en un directorio temporal (`data/.staging/`). Si el proceso falla, no se publica un paquete incompleto.

Cuando la publicación termina correctamente, los archivos se encuentran en `data/nuscenes-mini-v1/`.

Si ya existe un paquete de destino, el reemplazo requiere la opción explícita correspondiente. No se debe sobrescribir un paquete existente accidentalmente.

### Ejecución

Primero se debe consultar la ayuda del comando:

```bash
python -m data_prep.bootstrap --help
```

La ruta raíz utilizada en la ejecución validada fue:

```text
/Users/enrique/datasets/nuscenes
```

La ejecución de mantenimiento se realiza pasando esa ruta mediante `--nuscenes-root`.

**Este proceso se ejecuta cuando se prepara o actualiza el paquete oficial, no cada vez que se entrena un modelo.**

## 9. Auditoría estructural: `verify_data.py`

La auditoría comprueba:

- Existencia de los archivos requeridos.
- Carga de CSV, NPY y JSON.
- Dimensiones y tipos de datos.
- Columnas obligatorias.
- Valores nulos y numéricos.
- Correspondencia entre anotaciones y metadatos.
- Identificadores e índices.
- Etiquetas.
- Bounding boxes.
- Contenido de los recortes.
- Partición oficial.
- Validación cruzada.
- Cálculo de hashes.

El arreglo NumPy se inspecciona mediante mecanismos que evitan cargar innecesariamente todo su contenido en memoria.

La auditoría estructural y la validación del manifiesto son comprobaciones complementarias.

## 10. Validación del paquete: `validate_package.py`

Este módulo comprueba que el paquete recibido corresponda al dataset esperado.

Entre sus responsabilidades están:

- Comprobar la identidad del dataset.
- Comprobar los archivos registrados.
- Comparar tamaños.
- Calcular y comparar hashes SHA-256.
- Rechazar archivos faltantes o modificados.

La validación es especialmente importante para la distribución del paquete entre distintas computadoras.

El worker deberá utilizar esta validación antes de declararse disponible para recibir trabajos. La integración concreta en `worker/` corresponde al responsable de ese módulo.

## 11. Resultados de la última ejecución validada

| Elemento | Resultado |
|---|---:|
| Anotaciones extraídas | 18,538 |
| Recortes generados | 18,522 |
| Anotaciones sin recorte válido | 16 |
| Escenas | 10 |
| Bounding boxes inválidos | 0 |
| Recortes completamente negros | 0 |
| Partición oficial | 5/3/2 |
| Folds | 4 |
| Archivos registrados en manifiesto | 5 |

Dimensiones del arreglo:

```text
(18522, 64, 64, 3)
```

Tipo de dato:

```text
uint8
```

### Resultado de auditoría

La última ejecución completó satisfactoriamente:

- Auditoría estructural.
- Validación de partición.
- Validación cruzada.
- Cálculo de hashes.
- Validación de identidad del dataset.
- Validación de tamaños y hashes del manifiesto.
- Publicación del paquete oficial.

**Resultado: AUDITORÍA SUPERADA. MANTENIMIENTO COMPLETADO.**

La auditoría confirma la integridad estructural del paquete, pero no garantiza un rendimiento predictivo específico de los modelos.

## 12. Instalación y distribución

### Dependencias

El módulo utiliza Python 3.11 y las dependencias de preparación definidas en:

```text
requirements-dataprep.txt
```

Para instalarlas:

```bash
pip install -r requirements-dataprep.txt
```

### Distribución

Los datos no se suben a GitHub debido a su tamaño.

El `.gitignore` excluye el contenido de `data/`, mientras que el código, las configuraciones y la documentación de `data_prep/` sí se versionan.

El paquete oficial se comparte mediante Google Drive, USB u otro medio acordado por el equipo.

Cada integrante debe colocar el paquete en la ubicación esperada por el proyecto.

No es necesario descargar nuScenes mini ni ejecutar `bootstrap.py` para entrenar si el integrante ya recibió el paquete procesado oficial.

### Archivos que deben compartirse

```text
nuscenes-mini-v1/
├── objetos.csv
├── recortes.npy
├── recortes_metadata.csv
├── particion_escenas.json
├── folds.json
└── manifest.json
```

## 13. Integración con los demás módulos

La preparación de datos no implementa la comunicación entre coordinador y workers.

Las responsabilidades se mantienen separadas:

| Componente | Responsabilidad |
|---|---|
| Data Preparation | Preparar, particionar y validar datos |
| Client | Solicitar trabajos |
| Coordinator | Gestionar y asignar trabajos |
| Worker | Ejecutar trabajos recibidos |
| Pipelines | Implementar los modelos |
| Docker | Empaquetar y ejecutar servicios |

Los datos deben montarse como volumen de solo lectura en los contenedores. No deben incorporarse a las imágenes Docker.

La integración definitiva del acceso a los datos corresponde a los responsables de workers y Docker.

## 14. Responsabilidades del equipo

| Responsable | Actividad |
|---|---|
| Enrique | Preparación, particionamiento, auditoría y publicación del paquete |
| Isaac | Implementación y entrenamiento de la CNN |
| Diego L | Modelos tabulares: regresión lineal y MLP |
| Santiago | Integración del acceso y validación de datos desde los workers |
| Jesús | Integración y configuración de Docker |

## 15. Estado de entrega

### Funcionalidades completadas

- Extracción tabular.
- Generación de recortes RGB.
- Generación de metadatos.
- Particionamiento por escena.
- Aprobación de partición oficial.
- Generación de folds.
- Auditoría estructural.
- Generación de manifiesto.
- Validación de integridad.
- Automatización mediante `bootstrap.py`.
- Publicación controlada del paquete.

### Fuera del alcance de este módulo

- Implementación de los modelos.
- Entrenamiento de la CNN, MLP o regresión.
- Ejecución de trabajos en workers.
- Comunicación gRPC.
- Coordinación y asignación de trabajos.
- Configuración final de Docker.

**Estado final: el módulo `data_prep/` ha completado la preparación, automatización y auditoría del paquete oficial. Está listo para su distribución y consumo por los módulos de entrenamiento.**

---

## 16. Conclusión

El módulo `data_prep/` establece una fuente común y reproducible de datos para los modelos del proyecto.

Su función no se limita a extraer características y recortar imágenes: también conserva la trazabilidad, formaliza una partición por escenas, genera validación cruzada y comprueba la integridad de los archivos antes de publicarlos.

La automatización mediante `bootstrap.py` permite repetir el proceso de mantenimiento sin depender de una secuencia manual de scripts. El manifiesto y los hashes SHA-256 proporcionan un mecanismo adicional para verificar que los integrantes reciban el mismo paquete.

Con la auditoría y publicación completadas, la responsabilidad de preparación de datos queda lista para dar paso a la integración y ejecución de los modelos.