"""Interfaz comun de los 3 pipelines. (Asignado a: Diego L)

Todos los pipelines reciben la config, cargan datos, entrenan, evaluan y devuelven
metricas + modelo guardado.

Ademas de la clase base, este archivo trae lo que Linear y MLP comparten:
  - rutas de resultados / checkpoints por job_id
  - carga de objetos.csv con la particion POR ESCENA (nunca aleatoria)
  - calculo de metricas de regresion (rmse y r2)
"""
import importlib
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from shared.constants import (CHECKPOINTS_DIR, MODEL_CNN, MODEL_LINEAR, MODEL_MLP,
                              OBJECTS_CSV, RESULTS_DIR, SPLIT_JSON, TARGET_COLUMN)
from shared.utils import atomic_write_json

ProgressCallback = Callable[[int, int, float], None]  # (epoca, total_epocas, loss)

# Columna que dice a que escena pertenece cada objeto (la usa la particion).
SCENE_COLUMN = "scene_token"
# Columnas que NUNCA son variables de entrada (ademas del objetivo y la escena).
# La tarea es predecir num_lidar_pts con distancia, tamano, categoria y visibilidad.
# Si Enrique nombra distinto las columnas, se puede fijar la lista exacta con
# config["feature_columns"] sin tocar este archivo.
DEFAULT_EXCLUDED_FEATURES = ("num_radar_pts", "velocidad")


@dataclass
class TabularData:
    """Datos de objetos.csv ya separados por escena y convertidos a numeros."""
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: List[str]


class BasePipeline(ABC):
    def __init__(self, config: Dict[str, Any], seed: int, job_id: str):
        self.config = config
        self.seed = seed
        self.job_id = job_id

    # ---------------------------------------------------------------- rutas
    @property
    def results_dir(self) -> str:
        """results/<job_id>/ (se puede cambiar con config['results_dir'])."""
        return os.path.join(self.config.get("results_dir", RESULTS_DIR), self.job_id)

    @property
    def checkpoint_dir(self) -> str:
        """checkpoints/<job_id>/ (se puede cambiar con config['checkpoints_dir'])."""
        return os.path.join(self.config.get("checkpoints_dir", CHECKPOINTS_DIR), self.job_id)

    # ---------------------------------------------------------------- datos
    def load_tabular_data(self) -> TabularData:
        """Lee objetos.csv y lo parte en train/val/test segun particion_escenas.json."""
        import pandas as pd  # import local: solo lo necesitan los pipelines tabulares

        csv_path = self.config.get("objects_csv", OBJECTS_CSV)
        split_path = self.config.get("split_json", SPLIT_JSON)
        target = self.config.get("target_column", TARGET_COLUMN)

        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"No existe {csv_path}. Pidele los datos a Enrique.")
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"No existe {split_path}. Pidele la particion a Enrique.")

        df = pd.read_csv(csv_path)
        with open(split_path, "r", encoding="utf-8") as f:
            split = json.load(f)

        for col in (target, SCENE_COLUMN):
            if col not in df.columns:
                raise ValueError(f"Falta la columna '{col}' en {csv_path}")

        features = self.config.get("feature_columns")
        if not features:
            excluded = {target, SCENE_COLUMN, *DEFAULT_EXCLUDED_FEATURES}
            features = [c for c in df.columns if c not in excluded]
        missing = [c for c in features if c not in df.columns]
        if missing:
            raise ValueError(f"Columnas de entrada que no existen en el CSV: {missing}")

        # Las columnas de texto (p. ej. categoria) pasan a columnas 0/1. Se hace sobre
        # TODO el CSV para que train, val y test tengan exactamente las mismas columnas.
        X_all = pd.get_dummies(df[features], dtype=float)
        feature_names = list(X_all.columns)
        y_all = df[target].astype(float).to_numpy()

        masks = {}
        for name in ("train", "val", "test"):
            if name not in split:
                raise ValueError(f"La particion no trae la clave '{name}'")
            masks[name] = df[SCENE_COLUMN].isin(split[name]).to_numpy()
            if not masks[name].any():
                raise ValueError(f"La particion '{name}' no tiene filas en {csv_path}")

        # Huecos (NaN) se rellenan con la mediana de ENTRENAMIENTO (nada de val/test).
        medians = X_all[masks["train"]].median().fillna(0.0)
        X_all = X_all.fillna(medians)

        X = X_all.to_numpy(dtype=float)
        return TabularData(
            X_train=X[masks["train"]], y_train=y_all[masks["train"]],
            X_val=X[masks["val"]], y_val=y_all[masks["val"]],
            X_test=X[masks["test"]], y_test=y_all[masks["test"]],
            feature_names=feature_names,
        )

    # -------------------------------------------------------------- metricas
    @staticmethod
    def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, prefix: str) -> Dict[str, float]:
        """{'<prefix>_rmse': ..., '<prefix>_r2': ...}"""
        from sklearn.metrics import mean_squared_error, r2_score
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        return {f"{prefix}_rmse": rmse, f"{prefix}_r2": float(r2_score(y_true, y_pred))}

    def save_metrics(self, metrics: Dict[str, float]) -> None:
        """results/<job_id>/metrics.json (escritura atomica)."""
        atomic_write_json(os.path.join(self.results_dir, "metrics.json"), metrics)

    # ------------------------------------------------------------------ API
    @abstractmethod
    def run(self, on_progress: Optional[ProgressCallback] = None,
            resume_checkpoint: Optional[str] = None) -> Dict[str, Any]:
        """Entrena y devuelve {"metrics": {...}, "model_path": "...", "train_seconds": float}."""
        raise NotImplementedError


# tipo de modelo -> (modulo, clase). Se importa al pedirlo, asi que el CNN de Isaac
# queda registrado solo en cuanto exista pipelines/cnn.py::CNNPipeline.
_REGISTRY = {
    MODEL_LINEAR: ("pipelines.linear", "LinearPipeline"),
    MODEL_MLP: ("pipelines.mlp", "MLPPipeline"),
    MODEL_CNN: ("pipelines.cnn", "CNNPipeline"),
}


def get_pipeline(model_type: str):
    """Fabrica: devuelve la clase de pipeline segun el tipo ('LINEAR', 'MLP', 'CNN')."""
    key = str(model_type).upper()
    if key not in _REGISTRY:
        raise ValueError(f"Tipo de modelo no soportado: {model_type!r}. "
                         f"Validos: {sorted(_REGISTRY)}")
    module_name, class_name = _REGISTRY[key]
    return getattr(importlib.import_module(module_name), class_name)
