"""Interfaz comun de los 3 pipelines. (Asignado a: Diego L)

Todos los pipelines reciben la config, cargan datos, entrenan, evaluan y devuelven
metricas + modelo guardado. Fase 1: Diego L implementa esta clase.
"""
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Optional

ProgressCallback = Callable[[int, int, float], None]  # (epoca, total_epocas, loss)


class BasePipeline(ABC):
    def __init__(self, config: Dict[str, Any], seed: int, job_id: str):
        self.config = config
        self.seed = seed
        self.job_id = job_id

    @abstractmethod
    def run(self, on_progress: Optional[ProgressCallback] = None,
            resume_checkpoint: Optional[str] = None) -> Dict[str, Any]:
        """Entrena y devuelve {"metrics": {...}, "model_path": "...", "train_seconds": float}."""
        raise NotImplementedError("TODO Fase 1")


def get_pipeline(model_type: str):
    """Fabrica: devuelve la clase de pipeline segun el tipo ('LINEAR', 'MLP', 'CNN')."""
    raise NotImplementedError("TODO Fase 1")
