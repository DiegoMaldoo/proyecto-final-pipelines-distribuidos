# Módulo `pipelines/` — Responsables: **Diego L** (`base.py`, `linear.py`, `mlp.py`) e **Isaac** (`cnn.py`)

## ¿Qué hace?
Contiene los 3 pipelines de entrenamiento. Cada uno: recibe config → carga datos → entrena → evalúa → guarda modelo → devuelve métricas. Misma interfaz para los tres.

## Quién toca qué (no editen el archivo del otro)
| Archivo | Dueño |
|---|---|
| `base.py`, `linear.py`, `mlp.py` | **Diego L** |
| `cnn.py` | **Isaac** |

## Interfaz obligatoria (ya está como stub)
```python
class XPipeline(BasePipeline):
    def run(self, on_progress=None, resume_checkpoint=None) -> dict:
        # {"metrics": {...}, "model_path": "results/<job_id>/model.*", "train_seconds": float}
```
- `on_progress(epoca, total_epocas, loss)` se llama cada época (MLP y CNN) para el dashboard.
- `get_pipeline(model_type)` en `base.py` devuelve la clase según `"LINEAR" | "MLP" | "CNN"` (Diego L; Isaac solo registra su clase cuando esté lista, avisando a Diego L).

## Qué debe hacer cada uno
- **Linear (Diego L):** `Ridge`/`Lasso` de scikit-learn. Hiperparámetros: `model` (ridge|lasso), `alpha`, `normalize`. Datos: `OBJECTS_CSV` de `shared/constants.py` (`data/nuscenes-mini-v1/objetos.csv`). Métricas: `rmse`, `r2` (validación y prueba).
- **MLP (Diego L):** `MLPRegressor` o PyTorch CPU. Hiperparámetros: `hidden_layers`, `learning_rate`, `epochs`. Misma tarea que lineal. Métricas: `rmse`, `r2`. Checkpoint por época en `checkpoints/<job_id>/`.
- **CNN (Isaac):** PyTorch **solo CPU**. Hiperparámetros: `filters`, `learning_rate`, `epochs`, `image_size`. Datos: `CROPS_NPY` y `CROP_METADATA_CSV` (`data/nuscenes-mini-v1/recortes.npy` y `recortes_metadata.csv`). Métricas: `accuracy`, `balanced_accuracy` y `confusion_matrix` (accuracy sola engaña: las clases están desbalanceadas). Checkpoint por época. Ajusta épocas para que un trabajo dure ≥ 1 minuto.

## Reglas importantes
- Usa `shared.utils.set_global_seed(seed)` al inicio: misma semilla ⇒ mismas métricas.
- Usa la partición por escena de `SPLIT_JSON` (`data/nuscenes-mini-v1/particion_escenas.json`, la genera Enrique), nunca partición aleatoria.
- Las rutas salen siempre de `shared/constants.py`; no escribas `data/...` a mano.
- Las métricas de validación se llaman `val_<metrica>` (p. ej. `val_rmse`, `val_balanced_accuracy`): el coordinador las usa (`BEST_METRIC`) para elegir el mejor trabajo de un grid search.
- Guarda con `atomic_write_*` de `shared/utils.py`.
- Ramas: `feature/pipelines-linear-mlp` (Diego L) y `feature/pipeline-cnn` (Isaac).
