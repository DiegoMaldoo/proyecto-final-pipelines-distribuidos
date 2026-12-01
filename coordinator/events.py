import threading
import time
from collections import deque

from proto import training_service_pb2 as pb


class Subscription:
    def __init__(self, bus, queue_size: int):
        self._bus = bus
        self._queue = deque()
        self._queue_size = queue_size
        self._cond = threading.Condition()
        self._closed = False
        self.dropped = 0

    def _push(self, event) -> None:
        with self._cond:
            if self._closed:
                return
            if len(self._queue) >= self._queue_size:
                self._queue.popleft()
                self.dropped += 1
            self._queue.append(event)
            self._cond.notify()

    def get(self, timeout=None):
        with self._cond:
            self._cond.wait_for(lambda: self._queue or self._closed, timeout)
            if self._queue:
                return self._queue.popleft()
            return None

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._bus._unsubscribe(self)

class EventBus:
    def __init__(self, history_size: int = 200, queue_size: int = 1000):
        self._history = deque(maxlen=history_size)
        self._subscribers = []
        self._queue_size = queue_size
        self._lock = threading.Lock()

    def publish(self, event_type, job_id: str = "", worker_id: str = "",
                state: int = 0, epoch: int = 0, loss: float = 0.0,
                message: str = "", now=None):
        now = time.time() if now is None else now
        event = pb.ClusterEvent(
            timestamp_ms=round(now * 1000),
            type=event_type,
            job_id=job_id,
            worker_id=worker_id,
            state=state,
            epoch=epoch,
            loss=loss,
            message=message,
        )
        with self._lock:
            self._history.append(event)
            for subscription in self._subscribers:
                subscription._push(event)
        return event

    def subscribe(self, replay: bool = True) -> Subscription:
        subscription = Subscription(self, self._queue_size)
        with self._lock:
            if replay:
                for event in self._history:
                    subscription._push(event)
            self._subscribers.append(subscription)
        return subscription

    def _unsubscribe(self, subscription: Subscription) -> None:
        with self._lock:
            if subscription in self._subscribers:
                self._subscribers.remove(subscription)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)