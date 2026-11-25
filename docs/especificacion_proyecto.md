# **Proyecto final: servidor distribuido de pipelines de entrenamiento**

## **Objetivo**

Construir un sistema distribuido que reciba peticiones de entrenamiento de tres modelos de inteligencia artificial (regresión lineal, MLP y CNN) sobre la base de datos de conducción autónoma nuScenes, y las ejecute en paralelo en varios nodos. El sistema debe ser tolerante a fallos, comunicarse con gRPC, correr en contenedores Docker y reducir el tiempo de entrenamiento frente a una ejecución no distribuida. Para lograrlo deben aplicar los patrones que este problema pide (coordinador con cola de trabajos, timeout, retry con backoff, health check con heartbeat e idempotencia) y justificar los que agreguen.

## **Qué hace el sistema**

> 1. Un usuario envía una petición con el **tipo de modelo** (regresión lineal, MLP o CNN) y su **configuración**.  
> 2. El coordinador convierte la petición en uno o más **trabajos**, cada uno con un identificador (job\_id), y los pone en una cola.  
> 3. Los trabajos se reparten **en paralelo** a los nodos conectados a la red. Cada nodo ejecuta un pipeline completo.  
> 4. Si el usuario pide una **búsqueda en malla (grid search)**, el coordinador genera las combinaciones de hiperparámetros, las reparte entre los nodos y al final junta los resultados y reporta la mejor.  
> 5. El usuario consulta el estado de sus trabajos y recibe las métricas y el modelo entrenado.

**Alcance:** el paralelismo es entre trabajos (cada nodo corre un pipeline o una configuración completa). No se pide repartir el entrenamiento de un solo modelo entre varios nodos.

## **Modelos soportados**

El sistema acepta solo estos tres tipos de modelo. Una petición con otro tipo se rechaza con el código INVALID\_ARGUMENT. Así los nodos solo necesitan lo mínimo y ninguno se sobrecarga con modelos pesados que no se piden.

| Modelo | Para qué se usa | Biblioteca sugerida | Hiperparámetros para el grid search | Carga en el nodo |
| :---- | :---- | :---- | :---- | :---- |
| Regresión lineal | Predecir una variable numérica a partir de variables tabulares. Es la línea base. | scikit-learn (LinearRegression, Ridge o Lasso) | Regularización (alpha), normalizar o no las variables | Ligera: segundos |
| MLP (perceptrón multicapa) | La misma tarea, pero capturando relaciones no lineales. | scikit-learn (MLPRegressor) o PyTorch | Capas ocultas, neuronas por capa, tasa de aprendizaje, épocas | Media: de segundos a minutos |
| CNN (red convolucional) | Aprender de imágenes de las cámaras, reducidas de tamaño. | PyTorch, versión de CPU | Filtros, capas, tasa de aprendizaje, épocas, tamaño de imagen | Pesada: minutos |

## **Imagen de nodo preparada**

Los nodos usan una imagen de Docker preparada para los tres modelos, para que ningún trabajo instale nada mientras corre:

> * **Versiones fijas:** Python, scikit-learn y PyTorch (versión de CPU) con versión exacta, no latest.  
> * **Tres plantillas de pipeline**, una por modelo (por ejemplo lineal.py, mlp.py y cnn.py), con la misma interfaz: reciben la configuración, cargan los datos, entrenan, evalúan y devuelven métricas y el modelo guardado.  
> * **Solo CPU:** no todos los equipos tienen GPU dedicada, así que todo debe poder correr sin ella.  
> * **Límites de recursos** en el contenedor (CPU y memoria), para que un trabajo de CNN no tire al nodo.  
> * **Health check** que indique cuándo el nodo está listo para recibir trabajos.

## **Qué se va a correr: entrenamientos sobre nuScenes**

Todo el trabajo se hace sobre la versión mini de nuScenes (10 escenas), o la que fije el profesor. Para que los nodos no pierdan tiempo leyendo nuScenes con su biblioteca en cada trabajo, el equipo hace una **preparación de datos una sola vez**, antes de medir, y copia el resultado a los nodos.  
**Paso previo: preparación de datos**

> 1. **Tabla de objetos (objetos.csv):** una fila por objeto anotado, con la categoría, el tamaño (ancho, largo y alto), la distancia al vehículo, la visibilidad, el número de puntos de lidar y de radar dentro de su caja, y su velocidad.  
> 2. **Recortes de imagen (recortes.npy):** el recorte de cada objeto en la imagen de la cámara, reducido a un tamaño fijo (por ejemplo 64 x 64\) y con su categoría agrupada (por ejemplo vehículo, peatón y otros).  
> 3. **Partición por escena:** entrenamiento, validación y prueba se separan **por escena**, no por muestras al azar. Los cuadros consecutivos de una escena se parecen mucho, y repartirlos al azar haría que el modelo vea en entrenamiento casi lo mismo que en prueba. Todos los equipos usan la misma partición.

### **Entrenamientos propuestos**

| Modelo | Tarea propuesta | Datos | Métrica |
| :---- | :---- | :---- | :---- |
| Regresión lineal | Predecir el número de puntos de lidar de un objeto a partir de su distancia, tamaño, categoría y visibilidad | `objetos.csv` | RMSE y R² |
| MLP | La misma tarea, para comparar contra la regresión lineal | `objetos.csv` | RMSE y R² |
| CNN | Clasificar el recorte de un objeto en su categoría agrupada | `recortes.npy` | Exactitud y matriz de confusión |

Los profesores pueden cambiar la variable a predecir (por ejemplo la velocidad del objeto). Lo importante es que sea la misma para todos los equipos.

### **Conjunto de referencia (el mismo para todos)**

Con este conjunto se mide la reducción de tiempo y se comparan las métricas. Mezcla trabajos ligeros y pesados a propósito, para que el reparto entre nodos importe.

| Modelo | Combinaciones del grid search | Trabajos |
| :---- | :---- | :---- |
| Regresión lineal | Ridge y Lasso con alpha en 0.01, 0.1, 1 y 10 | 8 |
| MLP | 3 tamaños de capas ocultas x 3 tasas de aprendizaje x 2 números de épocas | 18 |
| CNN | 2 números de filtros x 2 tasas de aprendizaje x 2 tamaños de imagen | 8 |
| Total |  | 34 |

El profesor puede ajustar las cifras. Elijan las épocas para que un trabajo de CNN dure al menos un minuto: si todos los trabajos duran segundos, el arranque de los contenedores domina y la reducción de tiempo no se ve.

### 

### **Experimentos propios y bitácora**

Además del conjunto de referencia, cada equipo diseña y corre **al menos tres experimentos propios** (por ejemplo, otra variable a predecir, otra arquitectura de CNN, el efecto de normalizar las variables) y los documenta en una **bitácora de experimentos**. Cada experimento se registra con estos campos:

| Campo | Qué se escribe |
| :---- | :---- |
| ID | Identificador del experimento y job\_id de los trabajos que lo corrieron |
| Hipótesis | Qué esperan que pase y por qué |
| Modelo y datos | Tipo de modelo, versión de nuScenes, partición y variables usadas |
| Configuración | Hiperparámetros y semilla |
| Resultados | Métricas en validación y prueba, tiempo de entrenamiento y nodo que lo corrió |
| Conclusión | Si la hipótesis se cumplió y qué aprendieron |

Los trabajos de la bitácora se envían por el sistema distribuido, no a mano. Así la bitácora también prueba que el sistema funciona.

## **Requisitos obligatorios**

> * **Docker y gRPC:** todos los componentes corren en contenedores y se comunican por gRPC.  
> * **Tolerancia a fallos:** si un nodo cae o se vuelve lento, el sistema sigue funcionando y los trabajos de ese nodo se reasignan.  
> * **Idempotencia:** repetir o reasignar un trabajo no cambia el resultado ni lo duplica (ver la sección de idempotencia).  
> * **Patrones de diseño:** los cinco del núcleo y al menos uno de los recomendados, cada uno con su razón.  
> * **Reducción de tiempo:** el entrenamiento distribuido debe ser más rápido que el no distribuido, medido en porcentaje.  
> * **Métricas correctas:** las métricas de entrenamiento deben coincidir con las de una ejecución de referencia, dentro de la tolerancia que se fije.  
> * **Experimentos documentados:** el conjunto de referencia y al menos tres experimentos propios con su bitácora.

## **Datos**

La base de datos nuScenes la proporciona el profesor en esta carpeta de Drive: [link](https://drive.google.com/drive/folders/15NA1at7PRMABGRbQiaDbWK1Cg3bDdImh?usp=sharing). Cada equipo decide dónde viven los datos ya preparados:

| Opción | Ventaja | Costo |
| :---- | :---- | :---- |
| Copia local en cada nodo | La más simple. Sin transferencia durante el entrenamiento. | Hay que copiar los datos una vez antes de medir. |
| En el servidor | Un solo lugar que mantener. | El servidor puede volverse cuello de botella y punto único de falla. |
| Servicio web (punto extra) | Los nodos consultan los datos por red. | Es otra dependencia que puede fallar: también necesita timeout, reintento y health check. |

**Por definir por el profesor antes de empezar:** la versión de nuScenes (se sugiere la mini), la variable a predecir y la agrupación de categorías para la CNN. Se asume que no hay GPU en los nodos.

## **Patrones de diseño que se piden**

Se piden pocos patrones, los que de verdad resuelven los problemas de este sistema. No se trata de usar todos los que vimos en clase.

### **Núcleo (los cinco son obligatorios)**

| Patrón | Para qué sirve en este proyecto |
| :---- | :---- |
| Coordinador con cola de trabajos | Recibe las peticiones, genera los trabajos del grid search, mantiene la cola y el estado de cada trabajo (pendiente, corriendo, terminado, fallido), los asigna y reasigna los de un nodo caído. |
| Health check y heartbeat | Cada nodo avisa que está vivo cada cierto tiempo. Si faltan varios avisos seguidos, el coordinador lo marca como caído y devuelve sus trabajos a la cola. Un nodo que no está listo no recibe trabajos. |
| Timeout (plazo) | Plazo máximo para cada llamada y para cada trabajo, según el modelo: una CNN necesita más tiempo que una regresión lineal. Si vence, el trabajo se reasigna. |
| Retry con backoff | Reintentar llamadas que fallaron por causas pasajeras, esperando más cada vez y con jitter, con un número máximo de intentos. Es seguro porque los trabajos son idempotentes. |
| Idempotencia (job\_id) | Un trabajo repetido o reasignado produce un solo resultado. Ver la sección siguiente. |

### **Recomendados (al menos uno)**

| Patrón | Para qué sirve en este proyecto |
| :---- | :---- |
| Bulkhead | Limitar cuántos trabajos corre cada nodo a la vez según el modelo: por ejemplo, varias regresiones lineales juntas, pero una sola CNN. |
| Circuit Breaker | Dejar de mandar trabajos a un nodo que sigue fallando, y probarlo de nuevo después de un rato. |
| Consumidores competidores | Los nodos piden trabajo cuando están libres, en lugar de que el coordinador se los empuje. Los nodos rápidos toman más trabajos y el reparto se equilibra solo. |

Los patrones que no se piden, como Embajador, balanceadores externos o colas de mensajes como Kafka, no hacen falta en este proyecto. Si usan alguno, expliquen qué problema resuelve.

## **Idempotencia**

Las fallas obligan al sistema a repetir cosas: reenviar una petición, reintentar una llamada, reasignar un trabajo a otro nodo. Una operación es idempotente si repetirla deja el mismo resultado que hacerla una vez. Sin esto, un reintento puede contar dos veces un entrenamiento o un nodo lento puede sobrescribir el resultado de otro. Deben cubrir lo siguiente:

> * **Identificador determinista:** el job\_id se calcula a partir del tipo de modelo, la configuración, la versión de los datos y la semilla (por ejemplo con un hash). El mismo trabajo siempre tiene el mismo job\_id.  
> * **Envío repetido:** si el usuario manda dos veces el mismo trabajo, el coordinador no lo ejecuta dos veces: devuelve el estado o el resultado del que ya existe.  
> * **Resultado único:** el coordinador guarda un resultado por job\_id. Si llega otro del mismo trabajo (por ejemplo de un nodo lento que ya había sido reemplazado), lo descarta.  
> * **Escritura atómica:** el nodo guarda el modelo y las métricas en un archivo temporal y lo renombra al terminar, para que nadie lea un resultado a medias.  
> * **Mismo resultado al repetir:** con semillas fijas, correr dos veces el mismo trabajo da las mismas métricas. Si no, no se puede comprobar que el reintento fue correcto.

En la demostración se verificará enviando el mismo trabajo dos veces y reasignando uno a media ejecución: debe quedar un solo resultado.

## **Tolerancia a fallos: qué deben cubrir**

> * **Caída de un nodo durante un trabajo:** el coordinador lo detecta con el heartbeat y reasigna el trabajo a otro nodo.  
> * **Nodo lento:** el plazo vence y el trabajo se reasigna sin esperar indefinidamente.  
> * **Resultados duplicados:** se resuelven con la idempotencia descrita arriba.  
> * **Entrenamientos largos de MLP y CNN:** guardar puntos de control (checkpoints) por job\_id para no empezar de cero al reasignar.  
> * **El coordinador también puede fallar:** expliquen qué pasa si se cae y cómo se recupera (por ejemplo, guardando el estado de la cola en disco).

## **Cómo se mide la reducción de tiempo**

> * Fórmula: $reducción(%)=\frac{({T}_{base}-{T}_{distribuido})\ }{{T}_{base}\times 100}$  
> * **${T}_{base}$**: el conjunto de referencia corrido sin distribuir (un solo nodo, sin el sistema), en el mismo hardware.  
> * **${T}_{distribuido}$**: el mismo conjunto corrido en el sistema, contando arranque de contenedores y transferencia de datos.  
> * Midan con **1, 2 y 4 nodos** y repitan cada medición varias veces. Reporten el promedio y la variación.  
> * Usen el mismo conjunto de datos, la misma partición y las mismas semillas aleatorias en todas las mediciones.  
> * Con un solo trabajo y un solo nodo no hay ganancia posible: por eso se mide con el conjunto de referencia.

## **Entregables**

> 1. Repositorio con el código, los Dockerfile (incluida la imagen de nodo) y el docker-compose.yml (o la configuración de Swarm).  
> 2. README con los pasos para levantar el sistema desde cero, incluida la preparación de datos.  
> 3. Diagrama de la arquitectura y tabla de patrones usados, con la razón de cada uno.  
> 4. Reporte de medición: tabla de tiempos con 1, 2 y 4 nodos, porcentaje de reducción y comparación de métricas contra la referencia, para los tres modelos.  
> 5. Bitácora de experimentos: el conjunto de referencia y al menos tres experimentos propios documentados.  
> 6. Demostración en vivo con una falla inyectada (por ejemplo, detener un contenedor a media ejecución) y con un envío repetido para probar la idempotencia.

## **Evaluación (propuesta, ajustable)**

| Criterio | Puntos |
| :---- | :---- |
| Pipelines de los tres modelos enviados y ejecutados en paralelo en varios nodos | 20 |
| Tolerancia a fallos e idempotencia, demostradas en vivo | 20 |
| Patrones de diseño aplicados y justificados | 15 |
| Reducción de tiempo medida correctamente | 15 |
| Métricas de entrenamiento correctas | 10 |
| Docker y gRPC | 10 |
| Experimentos documentados y documentación | 10 |
| Total | 100 |

**Puntos extra:**

> * **Dashboard en tiempo real** de lo que se está corriendo (ver abajo).  
> * Base de datos levantada como servicio web.  
> * El equipo con mayor porcentaje de reducción de tiempo, siempre que sus métricas sean correctas.  
> * Este lo pueden preparar con cualquier modelo de LLM

## **Punto extra: dashboard en tiempo real**

Una página web que muestre lo que el sistema está corriendo, mientras lo corre. Para el punto extra debe cumplir:

> * **Nodos:** cuáles están vivos y cuáles caídos, y qué trabajos corre cada uno.  
> * **Cola y trabajos:** cuántos trabajos hay pendientes, corriendo, terminados, fallidos y reasignados.  
> * **Avance de cada trabajo:** por ejemplo la época actual y la pérdida del entrenamiento, y sus métricas al terminar.  
> * **Tiempo real:** se actualiza solo, sin recargar la página, con un retraso de pocos segundos. Se sugiere que el coordinador publique los eventos con un flujo de gRPC (streaming) y que el dashboard los reciba y los muestre.  
> * **Aislado del sistema:** corre en su propio contenedor. Si el dashboard se cae o se llena de visitas, el sistema sigue entrenando como si nada (es otro caso de Bulkhead).  
> * **Se ve la falla:** al detener un nodo en la demostración, el dashboard debe mostrarlo y mostrar los trabajos reasignados.

## **Definiciones**

| Término | Qué significa |
| :---- | :---- |
| Pipeline | Secuencia de pasos de un entrenamiento: cargar datos, preparar variables, entrenar, evaluar y guardar el modelo. |
| Nodo (worker) | Computadora o contenedor que ejecuta trabajos. |
| Coordinador | Componente que recibe las peticiones y reparte los trabajos entre los nodos. |
| Trabajo (job) | Unidad de trabajo que se envía a un nodo: un pipeline con una configuración concreta. |
| Regresión lineal | Modelo que predice un valor numérico como una combinación lineal de las variables de entrada. |
| MLP | Perceptrón multicapa: red neuronal de capas totalmente conectadas. |
| CNN | Red neuronal convolucional: red que aprende filtros sobre imágenes. |
| Grid search | Probar todas las combinaciones de una lista de hiperparámetros para encontrar la mejor. |
| Hiperparámetro | Ajuste del modelo que se elige antes de entrenar, como la tasa de aprendizaje o el número de capas. |
| Idempotente | Operación que se puede repetir sin cambiar el resultado. |
| job\_id | Identificador de un trabajo, calculado a partir de su contenido para que el mismo trabajo siempre tenga el mismo. |
| Heartbeat | Aviso periódico de un nodo para indicar que sigue vivo. |
| Checkpoint | Copia del estado de un entrenamiento que permite continuar desde ahí. |
| Bitácora de experimentos | Registro de cada experimento: hipótesis, configuración, resultados y conclusión. |
| Dashboard | Página que muestra en tiempo real el estado de los nodos y los trabajos. |
| Circuit Breaker | Dejar de llamar a un servicio que falla repetidamente durante un tiempo, en vez de seguir intentando. |
| Bulkhead | Compartimentos de recursos para que la saturación de uno no afecte a los demás. |
| Reducción de tiempo (%) | Cuánto menos tarda el sistema distribuido respecto al no distribuido, en porcentaje. |

