import threading

import grpc
import pytest

from worker import agent


class FakeRpcError(grpc.RpcError):
    def __init__(self, code):
        self._code = code

    def code(self):
        return self._code


class FakeStub:
    def __init__(self, fallos, codigo=grpc.StatusCode.UNAVAILABLE):
        self.fallos = fallos
        self.codigo = codigo
        self.llamadas = 0

    def RegisterWorker(self, req, timeout=None):
        self.llamadas += 1
        if self.llamadas <= self.fallos:
            raise FakeRpcError(self.codigo)
        return "ok"


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    monkeypatch.setattr(agent, "retry_with_backoff", lambda fn: fn())


def test_registro_espera_al_coordinador():
    stub = FakeStub(fallos=10)
    resp = agent._register_with_coordinator(stub, object(), threading.Event(), wait_s=0)
    assert resp == "ok"
    assert stub.llamadas == 11


def test_error_permanente_no_se_reintenta():
    stub = FakeStub(fallos=1, codigo=grpc.StatusCode.INVALID_ARGUMENT)
    with pytest.raises(grpc.RpcError):
        agent._register_with_coordinator(stub, object(), threading.Event(), wait_s=0)
    assert stub.llamadas == 1


def test_si_lo_detienen_sale_sin_registrar():
    stop = threading.Event()
    stop.set()
    stub = FakeStub(fallos=0)
    assert agent._register_with_coordinator(stub, object(), stop, wait_s=0) is None
    assert stub.llamadas == 0