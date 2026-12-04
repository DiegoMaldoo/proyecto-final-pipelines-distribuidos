"""Pruebas unitarias para worker.retry y worker.breaker."""
import time

import grpc
import pytest

from worker import retry as worker_retry
from worker.breaker import CircuitBreaker, CircuitBreakerOpenError
from worker.retry import is_transient_error, retry_with_backoff


class FakeRpcError(grpc.RpcError):
    def __init__(self, code):
        self._code = code

    def code(self):
        return self._code


# ---------------------------------------------------------------------------
# retry.py
# ---------------------------------------------------------------------------

def test_is_transient_error():
    assert is_transient_error(FakeRpcError(grpc.StatusCode.UNAVAILABLE)) is True
    assert is_transient_error(FakeRpcError(grpc.StatusCode.DEADLINE_EXCEEDED)) is True
    assert is_transient_error(FakeRpcError(grpc.StatusCode.INVALID_ARGUMENT)) is False
    assert is_transient_error(FakeRpcError(grpc.StatusCode.NOT_FOUND)) is False
    assert is_transient_error(ValueError("no rpc")) is False


def test_retry_succeeds_first_attempt(monkeypatch):
    sleeps = []
    monkeypatch.setattr(worker_retry.time, "sleep", sleeps.append)

    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        return "ok"

    assert retry_with_backoff(fn, max_attempts=3) == "ok"
    assert calls == 1
    assert sleeps == []


def test_retry_transient_then_succeeds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(worker_retry.time, "sleep", sleeps.append)
    monkeypatch.setattr(worker_retry.random, "uniform", lambda a, b: 1.0)

    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        if calls < 3:
            raise FakeRpcError(grpc.StatusCode.UNAVAILABLE)
        return "recuperado"

    result = retry_with_backoff(
        fn,
        max_attempts=5,
        base_delay_s=0.5,
        max_delay_s=8.0,
        jitter=0.25,
    )
    assert result == "recuperado"
    assert calls == 3
    assert sleeps == [0.5, 1.0]


def test_retry_exhausts_max_attempts(monkeypatch):
    sleeps = []
    monkeypatch.setattr(worker_retry.time, "sleep", sleeps.append)
    monkeypatch.setattr(worker_retry.random, "uniform", lambda a, b: 1.0)

    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        raise FakeRpcError(grpc.StatusCode.DEADLINE_EXCEEDED)

    with pytest.raises(grpc.RpcError):
        retry_with_backoff(fn, max_attempts=3, base_delay_s=0.5, max_delay_s=1.0)

    assert calls == 3
    assert sleeps == [0.5, 1.0]


def test_retry_does_not_retry_permanent_error(monkeypatch):
    sleeps = []
    monkeypatch.setattr(worker_retry.time, "sleep", sleeps.append)

    calls = 0

    def fn():
        nonlocal calls
        calls += 1
        raise FakeRpcError(grpc.StatusCode.INVALID_ARGUMENT)

    with pytest.raises(grpc.RpcError):
        retry_with_backoff(fn, max_attempts=5)

    assert calls == 1
    assert sleeps == []


# ---------------------------------------------------------------------------
# breaker.py
# ---------------------------------------------------------------------------

def test_breaker_opens_after_threshold_and_blocks():
    breaker = CircuitBreaker(failure_threshold=3, reset_timeout_s=30.0)
    assert breaker.state == "CLOSED"

    for _ in range(3):
        with pytest.raises(RuntimeError):
            breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("fallo")))

    assert breaker.state == "OPEN"
    assert breaker.failures == 3

    executed = False

    def should_not_run():
        nonlocal executed
        executed = True
        return "ok"

    with pytest.raises(CircuitBreakerOpenError):
        breaker.call(should_not_run)

    assert executed is False


def test_breaker_half_open_and_recovery():
    breaker = CircuitBreaker(failure_threshold=2, reset_timeout_s=0.05)

    for _ in range(2):
        with pytest.raises(ValueError):
            breaker.call(lambda: (_ for _ in ()).throw(ValueError("err")))

    assert breaker.state == "OPEN"
    time.sleep(0.06)
    assert breaker.state == "HALF_OPEN"

    assert breaker.call(lambda: "ok") == "ok"
    assert breaker.state == "CLOSED"
    assert breaker.failures == 0


def test_breaker_half_open_failure_reopens():
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=0.05)

    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    assert breaker.state == "OPEN"
    time.sleep(0.06)
    assert breaker.state == "HALF_OPEN"

    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom2")))

    assert breaker.state == "OPEN"


def test_breaker_reset():
    breaker = CircuitBreaker(failure_threshold=1, reset_timeout_s=60.0)
    with pytest.raises(RuntimeError):
        breaker.call(lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    assert breaker.state == "OPEN"

    breaker.reset()
    assert breaker.state == "CLOSED"
    assert breaker.failures == 0
    assert breaker.call(lambda: 42) == 42
