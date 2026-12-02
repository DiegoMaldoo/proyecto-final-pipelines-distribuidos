import threading
import time
from types import SimpleNamespace

import grpc
import pytest

from worker import agent


class FakeRpcError(grpc.RpcError):
    def __init__(self, code=grpc.StatusCode.UNAVAILABLE):
        self._code = code

    def code(self):
        return self._code


class StubLatido:
    """Coordinador falso: responde a cada latido con el siguiente ack de la lista."""

    def __init__(self, acks=(), fallar_primero=False):
        self.acks = list(acks)
        self.fallar_primero = fallar_primero
        self.latidos = 0
        self.registros = []

    def Heartbeat(self, req, timeout=None):
        self.latidos += 1
        if self.fallar_primero and self.latidos == 1:
            raise FakeRpcError()
        return SimpleNamespace(ack=self.acks.pop(0) if self.acks else True)

    def RegisterWorker(self, req, timeout=None):
        self.registros.append(req)
        return "ok"


@pytest.fixture(autouse=True)
def sin_esperas(monkeypatch):
    monkeypatch.setattr(agent, "retry_with_backoff", lambda fn: fn())


def correr_latidos(stub, reg_req, latidos_minimos=4):
    """Ejecuta el bucle de latidos en un hilo hasta que el stub reciba los latidos pedidos."""
    detener = threading.Event()
    ready = threading.Event()
    ready.set()
    hilo = threading.Thread(
        target=agent._heartbeat_loop,
        args=(stub, "w1", 0.005, ready, detener, set(), threading.Lock(), reg_req),
        daemon=True)
    hilo.start()
    limite = time.time() + 3.0
    while stub.latidos < latidos_minimos and time.time() < limite:
        time.sleep(0.005)
    detener.set()
    hilo.join(timeout=2.0)
    assert not hilo.is_alive()


def test_si_el_coordinador_responde_ack_false_el_worker_se_registra_de_nuevo():
    stub = StubLatido(acks=[False, True, True])
    reg_req = object()
    correr_latidos(stub, reg_req)
    assert stub.registros == [reg_req]


def test_con_ack_true_no_se_vuelve_a_registrar():
    stub = StubLatido(acks=[True, True, True])
    correr_latidos(stub, object())
    assert stub.registros == []


def test_cada_ack_false_provoca_un_registro():
    stub = StubLatido(acks=[False, True, False, True])
    correr_latidos(stub, object())
    assert len(stub.registros) == 2


def test_un_error_de_red_en_el_latido_no_mata_el_bucle():
    stub = StubLatido(fallar_primero=True)
    correr_latidos(stub, object())
    assert stub.latidos >= 4
    assert stub.registros == []
