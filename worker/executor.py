"""Ejecucion de trabajos con bulkhead por modelo, timeout, checkpoints y escritura atomica."""
import concurrent.futures
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

from pipelines import base as pipelines_base
from proto import training_service_pb2 as pb
from shared.constants import (
    CHECKPOINTS_DIR,
    DEFAULT_SEED,
    JOB_TIMEOUT_S,
    RESULTS_DIR,
    WORKER_CAPACITY,
)
from shared.utils import atomic_write_bytes, atomic_write_json, set_global_seed

ProgressCallback = Callable[[int, int, float], None]


class BulkheadPool:
    """Controla el maximo de trabajos simultaneos por tipo de modelo."""

    def __init__(self, capacity: Optional[Dict[str, int]] = None) -> None:
        self.capacity = dict(capacity if capacity is not None else WORKER_CAPACITY)
        self._lock = threading.Lock()
        self._active: Dict[str, int] = {model: 0 for model in self.capacity}

    def acquire(self, model_type: str) -> bool:
        with self._lock:
            limit = self.capacity.get(model_type, 0)
            current = self._active.get(model_type, 0)
            if current >= limit:
                return False
            self._active[model_type] = current + 1
            return True

    def release(self, model_type: str) -> None:
        with self._lock:
            current = self._active.get(model_type, 0)
            if current > 0:
                self._active[model_type] = current - 1

    def available_models(self) -> List[str]:
        with self._lock:
            return [
                model
                for model, limit in self.capacity.items()
                if self._active.get(model, 0) < limit
            ]

    def active_count(self, model_type: str) -> int:
        with self._lock:
            return self._active.get(model_type, 0)


def _resolve_model_type(raw_model_type: Any) -> str:
    if isinstance(raw_model_type, str):
        return raw_model_type.upper()
    return pb.ModelType.Name(raw_model_type)


def _save_job_outputs(
    job_id: str,
    raw_result: Dict[str, Any],
    results_dir: str = RESULTS_DIR,
) -> Dict[str, Any]:
    job_dir = os.path.join(results_dir, job_id)
    metrics = raw_result.get("metrics", {})
    metrics_path = os.path.join(job_dir, "metrics.json")
    atomic_write_json(metrics_path, metrics)

    src_model_path = raw_result.get("model_path", "")
    final_model_path = src_model_path

    if src_model_path and os.path.isfile(src_model_path):
        dest_model_path = os.path.join(job_dir, os.path.basename(src_model_path))
        if os.path.abspath(src_model_path) != os.path.abspath(dest_model_path):
            with open(src_model_path, "rb") as f:
                atomic_write_bytes(dest_model_path, f.read())
        final_model_path = dest_model_path
    elif "model_bytes" in raw_result and raw_result["model_bytes"] is not None:
        dest_model_path = os.path.join(job_dir, "model.bin")
        atomic_write_bytes(dest_model_path, raw_result["model_bytes"])
        final_model_path = dest_model_path

    return {
        "metrics": metrics,
        "model_path": final_model_path,
        "train_seconds": float(raw_result.get("train_seconds", 0.0)),
    }


def execute_job(
    assignment: pb.JobAssignment,
    on_progress: Optional[ProgressCallback] = None,
    results_dir: str = RESULTS_DIR,
    checkpoints_dir: str = CHECKPOINTS_DIR,
) -> Dict[str, Any]:
    """Ejecuta un JobAssignment usando pipelines.base.get_pipeline y guarda resultados atomicamente."""
    spec = assignment.spec
    model_type = _resolve_model_type(spec.model_type)
    config = json.loads(spec.config_json) if spec.config_json else {}
    seed = int(spec.seed) if spec.seed else DEFAULT_SEED
    set_global_seed(seed)

    timeout_s = float(assignment.timeout_s or JOB_TIMEOUT_S.get(model_type, 300))

    resume_ckpt: Optional[str] = None
    if assignment.resume_checkpoint and os.path.exists(assignment.resume_checkpoint):
        resume_ckpt = assignment.resume_checkpoint
    else:
        os.makedirs(os.path.join(checkpoints_dir, assignment.job_id), exist_ok=True)

    pipeline_cls = pipelines_base.get_pipeline(model_type)
    pipeline = pipeline_cls(config=config, seed=seed, job_id=assignment.job_id)

    start = time.monotonic()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(
        pipeline.run,
        on_progress=on_progress,
        resume_checkpoint=resume_ckpt,
    )
    try:
        raw_result = future.result(timeout=timeout_s)
    except concurrent.futures.TimeoutError as exc:
        executor.shutdown(wait=False)
        raise TimeoutError(
            f"Trabajo {assignment.job_id} excedio el timeout de {timeout_s}s"
        ) from exc
    else:
        executor.shutdown(wait=True)

    elapsed = time.monotonic() - start
    if "train_seconds" not in raw_result:
        raw_result["train_seconds"] = elapsed

    return _save_job_outputs(assignment.job_id, raw_result, results_dir=results_dir)
