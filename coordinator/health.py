import threading
import time
from dataclasses import dataclass, field

from shared.constants import HEARTBEAT_INTERVAL_S, HEARTBEAT_MISSED_LIMIT


@dataclass
class WorkerInfo:
    worker_id: str
    hostname: str
    capacity: dict
    last_seen: float
    ready: bool = True
    running_job_ids: list = field(default_factory=list)
    cpu_percent: float = 0.0
    mem_percent: float = 0.0
    dead: bool = False

class WorkerRegistry:
    def __init__(self):
        self._workers: dict[str, WorkerInfo] = {}
        self._lock = threading.Lock()
        self._limit_s = HEARTBEAT_INTERVAL_S * HEARTBEAT_MISSED_LIMIT

    def register(self, worker_id: str, hostname: str, capacity: dict, now=None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            self._workers[worker_id] = WorkerInfo(
                worker_id=worker_id,
                hostname=hostname,
                capacity=dict(capacity),
                last_seen=now,
            )

    def heartbeat(self, worker_id: str, ready: bool, running_job_ids,
                  cpu_percent: float, mem_percent: float, now=None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None or worker.dead:
                return False
            worker.last_seen = now
            worker.ready = ready
            worker.running_job_ids = list(running_job_ids)
            worker.cpu_percent = cpu_percent
            worker.mem_percent = mem_percent
            return True
    
    def _expired(self, worker: WorkerInfo, now: float) -> bool:
        return now - worker.last_seen > self._limit_s

    def find_dead(self, now=None) -> list:
        now = time.time() if now is None else now
        with self._lock:
            newly_dead = []
            for worker in self._workers.values():
                if not worker.dead and self._expired(worker, now):
                    worker.dead = True
                    newly_dead.append(worker.worker_id)
            return newly_dead

    def is_alive(self, worker_id: str, now=None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            worker = self._workers.get(worker_id)
            return worker is not None and not worker.dead and not self._expired(worker, now)

    def is_ready(self, worker_id: str, now=None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            worker = self._workers.get(worker_id)
            return (worker is not None and not worker.dead
                    and not self._expired(worker, now) and worker.ready)