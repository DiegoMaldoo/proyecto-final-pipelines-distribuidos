import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from proto import training_service_pb2 as pb
from shared.constants import SUPPORTED_MODELS
from shared.utils import compute_job_id
from shared.constants import JOB_MAX_ATTEMPTS, SUPPORTED_MODELS
from shared.constants import JOB_MAX_ATTEMPTS, JOB_TIMEOUT_S, SUPPORTED_MODELS

@dataclass
class Job:
    job_id: str
    model_type: str
    config: dict
    dataset_version: str
    seed: int
    state: int = pb.PENDING
    worker_id: str = ""
    attempts: int = 0
    epoch: int = 0
    total_epochs: int = 0
    last_loss: float = 0.0
    error_message: str = ""
    result: Optional[dict] = None
    assigned_at: Optional[float] = None
    created_at: float = field(default_factory=time.time)

VALID_TRANSITIONS = {
    pb.PENDING:    {pb.RUNNING},
    pb.RUNNING:    {pb.DONE, pb.FAILED, pb.REASSIGNED},
    pb.REASSIGNED: {pb.RUNNING, pb.FAILED},
    pb.DONE:       set(),
    pb.FAILED:     set(),
}

class JobQueue:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._pending: deque[str] = deque()
        self._lock = threading.Lock()
    def submit(self, model_type: str, config: dict, dataset_version: str, seed: int):
        model_type = model_type.upper()
        if model_type not in SUPPORTED_MODELS:
            raise ValueError(f"Tipo de modelo no soportado: {model_type}")

        job_id = compute_job_id(model_type, config, dataset_version, seed)

        with self._lock:
            if job_id in self._jobs:
                return job_id, True
            self._jobs[job_id] = Job(
                job_id=job_id,
                model_type=model_type,
                config=config,
                dataset_version=dataset_version,
                seed=seed,
            )
            self._pending.append(job_id)
            return job_id, False
        
    def get(self, job_id: str):
        with self._lock:
            return self._jobs.get(job_id)
    
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)
    
    def _transition(self, job: Job, new_state: int) -> None:
        if new_state not in VALID_TRANSITIONS[job.state]:
            raise ValueError(f"Transición inválida: {job.state} -> {new_state}")
        job.state = new_state

    def _requeue(self, job: Job, reason: str) -> None:
        self._transition(job, pb.REASSIGNED)
        job.worker_id = ""
        job.assigned_at = None
        job.error_message = reason
        self._pending.appendleft(job.job_id)

    def _retry_or_fail(self, job: Job, reason: str) -> None:
        if job.attempts < JOB_MAX_ATTEMPTS:
            self._requeue(job, reason)
        else:
            self._transition(job, pb.FAILED)
            job.error_message = reason

    def pull(self, worker_id: str, accepted_models):
        accepted = {m.upper() for m in accepted_models}

        with self._lock:
            for job_id in self._pending:
                job = self._jobs[job_id]
                if job.model_type in accepted:
                    self._pending.remove(job_id)
                    self._transition(job, pb.RUNNING)
                    job.worker_id = worker_id
                    job.attempts += 1
                    job.assigned_at = time.time()
                    return job
            return None

    def report_result(self, job_id, worker_id, success, metrics=None,
                      model_path="", train_seconds=0.0, error_message=""):
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)

            if job.state in (pb.DONE, pb.FAILED):
                return False, True

            if job.state != pb.RUNNING or job.worker_id != worker_id:
                return False, False

            if success:
                self._transition(job, pb.DONE)
                job.result = {
                    "metrics": metrics or {},
                    "model_path": model_path,
                    "train_seconds": train_seconds,
                    "worker_id": worker_id,
                }
            else:
                self._retry_or_fail(job, error_message)
            return True, False
    
    def requeue_worker_jobs(self, worker_id: str, reason: str = "worker caído") -> list:
        with self._lock:
            affected = []
            for job in self._jobs.values():
                if job.state == pb.RUNNING and job.worker_id == worker_id:
                    self._retry_or_fail(job, reason)
                    affected.append(job.job_id)
            return affected

    def requeue_expired(self, now: Optional[float] = None) -> list:
        now = time.time() if now is None else now
        with self._lock:
            affected = []
            for job in self._jobs.values():
                if job.state != pb.RUNNING:
                    continue
                if now - job.assigned_at > JOB_TIMEOUT_S[job.model_type]:
                    self._retry_or_fail(job, "plazo vencido")
                    affected.append(job.job_id)
            return affected