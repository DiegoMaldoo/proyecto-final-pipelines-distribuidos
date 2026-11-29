"""Reintentos con backoff exponencial y jitter para errores pasajeros de gRPC."""
import random
import time
from typing import Any, Callable

import grpc

from shared.constants import (
    RETRY_BASE_DELAY_S,
    RETRY_JITTER,
    RETRY_MAX_ATTEMPTS,
    RETRY_MAX_DELAY_S,
)

TRANSIENT_STATUS_CODES = (
    grpc.StatusCode.UNAVAILABLE,
    grpc.StatusCode.DEADLINE_EXCEEDED,
)


def is_transient_error(exc: BaseException) -> bool:
    """Devuelve True solo si la excepcion corresponde a un error pasajero de gRPC."""
    code = getattr(exc, "code", None)
    if callable(code):
        return code() in TRANSIENT_STATUS_CODES
    return False


def retry_with_backoff(
    fn: Callable[[], Any],
    max_attempts: int = RETRY_MAX_ATTEMPTS,
    base_delay_s: float = RETRY_BASE_DELAY_S,
    max_delay_s: float = RETRY_MAX_DELAY_S,
    jitter: float = RETRY_JITTER,
) -> Any:
    """Ejecuta `fn` reintentando solo errores pasajeros (UNAVAILABLE, DEADLINE_EXCEEDED)."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except grpc.RpcError as exc:
            if not is_transient_error(exc) or attempt >= max_attempts:
                raise
            delay = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            factor = random.uniform(1.0 - jitter, 1.0 + jitter)
            time.sleep(max(0.0, delay * factor))
