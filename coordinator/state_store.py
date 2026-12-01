import json
import os

from coordinator.job_queue import JobQueue
from shared.constants import STATE_DIR
from shared.utils import atomic_write_json

DEFAULT_STATE_PATH = os.path.join(STATE_DIR, "coordinator_state.json")


class StateStore:
    def __init__(self, path: str = DEFAULT_STATE_PATH):
        self.path = path

    def save(self, queue: JobQueue) -> None:
        atomic_write_json(self.path, queue.to_dict())

    def load(self) -> JobQueue:
        if not os.path.exists(self.path):
            return JobQueue()
        try:
            with open(self.path, "r", encoding="utf-8") as file:
                data = json.load(file)
            return JobQueue.from_dict(data)
        except (json.JSONDecodeError, KeyError, TypeError) as error:
            raise ValueError(
                f"Estado del coordinador ilegible en {self.path}: {error}"
            ) from error