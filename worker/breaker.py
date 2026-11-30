"""Circuit breaker sencillo para proteger llamadas hacia el coordinador."""
import threading
import time
from typing import Any, Callable

from shared.constants import BREAKER_FAILURE_THRESHOLD, BREAKER_RESET_TIMEOUT_S


class CircuitBreakerOpenError(RuntimeError):
    """Se lanza cuando el circuito esta abierto y se rechazan llamadas."""


class CircuitBreaker:
    """Circuit breaker con estados CLOSED, OPEN y HALF_OPEN."""

    def __init__(
        self,
        failure_threshold: int = BREAKER_FAILURE_THRESHOLD,
        reset_timeout_s: float = BREAKER_RESET_TIMEOUT_S,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self._lock = threading.Lock()
        self._state = "CLOSED"
        self._failures = 0
        self._opened_at = 0.0

    @property
    def state(self) -> str:
        with self._lock:
            if (
                self._state == "OPEN"
                and (time.monotonic() - self._opened_at) >= self.reset_timeout_s
            ):
                self._state = "HALF_OPEN"
            return self._state

    @property
    def failures(self) -> int:
        with self._lock:
            return self._failures

    def reset(self) -> None:
        with self._lock:
            self._state = "CLOSED"
            self._failures = 0
            self._opened_at = 0.0

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            if self._state == "OPEN":
                if (time.monotonic() - self._opened_at) >= self.reset_timeout_s:
                    self._state = "HALF_OPEN"
                else:
                    raise CircuitBreakerOpenError(
                        "Circuit breaker abierto: coordinador no disponible temporalmente"
                    )

        try:
            result = fn(*args, **kwargs)
        except Exception:
            with self._lock:
                self._failures += 1
                if self._state == "HALF_OPEN" or self._failures >= self.failure_threshold:
                    self._state = "OPEN"
                    self._opened_at = time.monotonic()
            raise

        with self._lock:
            self._failures = 0
            self._state = "CLOSED"
        return result
