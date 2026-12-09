"""Ejecucion de trabajos con bulkhead por modelo, timeout en proceso hijo, checkpoints y escritura atomica."""
import json
import multiprocessing
import os
import queue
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


def _run_pipeline_process(
    model_type: str,
    config: Dict[str, Any],
    seed: int,
    job_id: str,
    resume_ckpt: Optional[str],
    msg_queue: Any,
) -> None:
    """Punto de entrada del proceso hijo que ejecuta el pipeline."""
    try:
        set_global_seed(seed)
        pipeline_cls = pipelines_base.get_pipeline(model_type)

        def child_on_progress(epoch: int, total_epochs: int, loss: float) -> None:
            msg_queue.put(("progress", int(epoch), int(total_epochs), float(loss)))

        def correr(resume: Optional[str]) -> Dict[str, Any]:
            pipeline = pipeline_cls(config=config, seed=seed, job_id=job_id)
            return pipeline.run(on_progress=child_on_progress, resume_checkpoint=resume)

        try:
            raw_result = correr(resume_ckpt)
        except ValueError:
            if resume_ckpt is None:
                raise
            # Checkpoint incompatible con esta configuracion (por ejemplo, de una
            # version anterior del pipeline): empezar de cero en vez de fallar siempre.
            raw_result = correr(None)
        msg_queue.put(("result", raw_result))
    except BaseException as exc:
        msg_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _terminate_process(proc: Any) -> None:
    """Termina un proceso hijo de forma ordenada y fuerza kill si no responde."""
    if not proc.is_alive():
        return
    proc.terminate()
    proc.join(timeout=2.0)
    if proc.is_alive():
        proc.kill()
        proc.join(timeout=2.0)


CKPT_FILENAME = "ckpt.pt"


def _elegir_checkpoint(assignment: pb.JobAssignment, checkpoints_dir: str) -> Optional[str]:
    """Devuelve el checkpoint desde el que reanudar, o None para empezar de cero.

    1) La ruta que manda el coordinador, si existe en este nodo (carpeta compartida).
    2) En un reintento (intento >= 2), el checkpoint de este mismo nodo. Sirve en LAN,
       donde el coordinador no ve el disco del worker y no puede mandar la ruta.
    El primer intento nunca reanuda: un checkpoint viejo no debe contaminar una corrida nueva.
    """
    if assignment.resume_checkpoint and os.path.exists(assignment.resume_checkpoint):
        return assignment.resume_checkpoint
    if assignment.attempt > 1:
        local = os.path.join(checkpoints_dir, assignment.job_id, CKPT_FILENAME)
        if os.path.exists(local):
            return local
    return None


def execute_job(
    assignment: pb.JobAssignment,
    on_progress: Optional[ProgressCallback] = None,
    results_dir: str = RESULTS_DIR,
    checkpoints_dir: str = CHECKPOINTS_DIR,
) -> Dict[str, Any]:
    """Ejecuta un JobAssignment en un proceso hijo con timeout real y guarda resultados atomicamente."""
    spec = assignment.spec
    model_type = _resolve_model_type(spec.model_type)
    config = json.loads(spec.config_json) if spec.config_json else {}
    seed = int(spec.seed) if spec.seed else DEFAULT_SEED
    set_global_seed(seed)

    timeout_s = float(assignment.timeout_s or JOB_TIMEOUT_S.get(model_type, 300))

    resume_ckpt = _elegir_checkpoint(assignment, checkpoints_dir)
    if resume_ckpt is None:
        os.makedirs(os.path.join(checkpoints_dir, assignment.job_id), exist_ok=True)

    ctx = multiprocessing.get_context("spawn")
    msg_queue = ctx.Queue()
    proc = ctx.Process(
        target=_run_pipeline_process,
        args=(model_type, config, seed, assignment.job_id, resume_ckpt, msg_queue),
        daemon=True,
    )

    start = time.monotonic()
    deadline = start + timeout_s
    raw_result: Optional[Dict[str, Any]] = None
    proc.start()

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _terminate_process(proc)
                raise TimeoutError(
                    f"Trabajo {assignment.job_id} excedio el timeout de {timeout_s}s"
                )

            try:
                msg = msg_queue.get(timeout=min(0.2, remaining))
            except queue.Empty:
                if not proc.is_alive():
                    try:
                        msg = msg_queue.get_nowait()
                    except queue.Empty:
                        proc.join(timeout=1.0)
                        raise RuntimeError(
                            f"Proceso hijo del trabajo {assignment.job_id} termino inesperadamente "
                            f"(exitcode={proc.exitcode})"
                        )
                else:
                    continue

            kind = msg[0]
            if kind == "progress":
                if on_progress is not None:
                    on_progress(msg[1], msg[2], msg[3])
            elif kind == "result":
                raw_result = msg[1]
                proc.join(timeout=2.0)
                break
            elif kind == "error":
                proc.join(timeout=2.0)
                raise RuntimeError(msg[1])
    finally:
        if proc.is_alive():
            _terminate_process(proc)
        msg_queue.close()
        msg_queue.join_thread()

    assert raw_result is not None
    elapsed = time.monotonic() - start
    if "train_seconds" not in raw_result:
        raw_result["train_seconds"] = elapsed

    return _save_job_outputs(assignment.job_id, raw_result, results_dir=results_dir)
