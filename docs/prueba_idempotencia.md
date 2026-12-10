# Prueba de idempotencia: envío repetido de un grid de MLP

Fecha: 9 de diciembre de 2026. Un coordinador, un dashboard y un worker en contenedores Docker (`docker compose -f docker/docker-compose.yml up -d`), con el estado del coordinador vacío al empezar.

## Qué se probó

Enviar el mismo grid de MLP más de una vez, sin cambiar modelo, configuración, dataset ni semilla, no debe crear trabajos nuevos ni volver a entrenar. El `job_id` es un SHA-256 de esos cuatro datos, así que los envíos repetidos apuntan a los mismos trabajos.

## Comando

El grid es el de 18 trabajos del conjunto de referencia (3 arquitecturas, 3 tasas de aprendizaje y 2 duraciones):

```bash
G='{"hidden_layers": [[32], [64, 32], [128, 64]], "learning_rate": [0.01, 0.001, 0.0001], "epochs": [20, 50]}'
python -m client.cli --addr localhost:50051 grid --model MLP --base-config '{}' --param-grid "$G"
```

## Resultado

| Hora | Envío | Estado de los trabajos | `grid_id` devuelto |
|---|---|---|---|
| 21:08:57 | Primero | Se encolan (`PENDING`) y el worker empieza a entrenarlos | `726af8990a50...f98c` |
| 21:08:58 | Segundo, con los trabajos aún en cola | Siguen `PENDING`; no se agregan trabajos | `726af8990a50...f98c` (el mismo) |
| 21:10:45 | Tercero, con los trabajos ya terminados | Todos `DONE`; responde al instante con lo guardado | `726af8990a50...f98c` (el mismo) |

`grid_id` completo: `726af8990a5018fce80b13e020357c2dd0a754f34e3b806742432d209fadf98c`.

Estado final, con `list` y un resumen en Python:

```
trabajos: 18
estados: {'DONE'}
attempts: {1}
workers: {'d079eb2b51b0'}
```

## Qué demuestra

- Tras tres envíos del mismo grid hay **18 trabajos**, no 36 ni 54: el reenvío no duplica trabajos, ni en cola ni ya terminados.
- Los 18 tienen **`attempts: 1`**: ninguno se ejecutó dos veces.
- El segundo y el tercer envío devuelven el mismo `grid_id`: el coordinador reconoce que ya tiene esos trabajos. Los tiempos de respuesta del comando no prueban nada, porque `grid` solo envía y siempre responde rápido; la prueba es el conteo y los intentos.

## Límites

- El `grid_id` y los `job_id` son deterministas: la comparación entre envíos comprueba que son iguales, no que los resultados numéricos coincidan. Eso lo cubren las pruebas `tests/test_grid_jobs.py` y `tests/test_job_queue.py`.
- La prueba usa un solo worker; con varios, la idempotencia es la misma porque depende del coordinador.
- Si el estado del coordinador (`state/coordinator_state.json`) se conserva, el resultado sobrevive a apagar y volver a levantar el sistema, y un envío posterior también responde con lo guardado. Para medir tiempos hay que borrar ese archivo, como hace `--reset-cmd` en el benchmark.
