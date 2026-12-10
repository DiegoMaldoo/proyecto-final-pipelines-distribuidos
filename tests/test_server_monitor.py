import threading
import time

import grpc
import pytest

from coordinator.server import (CoordinatorServicer, crear_servidor,
                                iniciar_monitor)
from coordinator.state_store import StateStore
from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc
from shared.constants import (HEARTBEAT_INTERVAL_S, HEARTBEAT_MISSED_LIMIT,
                              JOB_TIMEOUT_S)
from tests.test_server_cliente import ContextoFalso, enviar
from tests.test_server_worker import CAP, nuevo, pedir, tipos

LIMITE_LATIDO_S = HEARTBEAT_INTERVAL_S * HEARTBEAT_MISSED_LIMIT


class ContextoStream(ContextoFalso):
    """Contexto de un stream: is_active() responde True solo `activos` veces."""

    def __init__(self, activos):
        self._restantes = activos

    def is_active(self):
        if self._restantes <= 0:
            return False
        self._restantes -= 1
        return True


# WatchEvents
def test_watch_events_reproduce_el_historial_y_se_da_de_baja():
    s = CoordinatorServicer()
    s.bus.publish(pb.JOB_SUBMITTED, job_id="a")
    s.bus.publish(pb.JOB_DONE, job_id="a")
    salida = list(s.WatchEvents(pb.WatchEventsRequest(), ContextoStream(2)))
    assert [e.type for e in salida] == [pb.JOB_SUBMITTED, pb.JOB_DONE]
    assert s.bus.subscriber_count == 0


def test_watch_events_termina_si_el_cliente_ya_se_fue():
    s = CoordinatorServicer()
    s.bus.publish(pb.JOB_SUBMITTED, job_id="a")
    assert list(s.WatchEvents(pb.WatchEventsRequest(), ContextoStream(0))) == []
    assert s.bus.subscriber_count == 0


def test_watch_events_sin_eventos_no_se_queda_bloqueado(monkeypatch):
    monkeypatch.setattr("coordinator.server.WATCH_POLL_S", 0.01)
    s = CoordinatorServicer()
    salida = list(s.WatchEvents(pb.WatchEventsRequest(), ContextoStream(3)))
    assert salida == []
    assert s.bus.subscriber_count == 0


def test_watch_events_cerrar_el_generador_libera_la_suscripcion():
    s = CoordinatorServicer()
    s.bus.publish(pb.JOB_SUBMITTED, job_id="a")
    flujo = s.WatchEvents(pb.WatchEventsRequest(), ContextoStream(10))
    next(flujo)
    assert s.bus.subscriber_count == 1
    flujo.close()
    assert s.bus.subscriber_count == 0


# check_health
def test_check_health_no_hace_nada_si_todo_esta_vivo():
    s = nuevo()
    enviar(s)
    pedir(s)
    sub = s.bus.subscribe(replay=False)
    s.check_health(now=time.time())
    assert tipos(sub) == []


def test_worker_caido_publica_evento_y_reasigna_sus_trabajos():
    s = nuevo()
    enviar(s)
    job_id = pedir(s).assignment.job_id
    sub = s.bus.subscribe(replay=False)
    s.check_health(now=time.time() + LIMITE_LATIDO_S + 1)
    assert tipos(sub) == [pb.WORKER_DEAD, pb.JOB_REASSIGNED]
    job = s.queue.get(job_id)
    assert job.state == pb.REASSIGNED
    assert job.error_message == "worker caído"
    assert s.queue.pending_count() == 1


def test_worker_caido_se_reporta_una_sola_vez():
    s = nuevo()
    enviar(s)
    pedir(s)
    futuro = time.time() + LIMITE_LATIDO_S + 1
    s.check_health(now=futuro)
    sub = s.bus.subscribe(replay=False)
    s.check_health(now=futuro)
    assert tipos(sub) == []


def test_worker_caido_ya_no_recibe_trabajo():
    s = nuevo()
    enviar(s)
    s.check_health(now=time.time() + LIMITE_LATIDO_S + 1)
    assert pedir(s).has_job is False


def test_evento_de_worker_caido_lleva_su_id():
    s = nuevo()
    sub = s.bus.subscribe(replay=False)
    s.check_health(now=time.time() + LIMITE_LATIDO_S + 1)
    evento = sub.get(timeout=0.01)
    assert evento.type == pb.WORKER_DEAD
    assert evento.worker_id == "w1"


def test_plazo_vencido_reasigna_el_trabajo():
    s = CoordinatorServicer()
    enviar(s)
    job = s.queue.pull("w1", ["LINEAR"])
    sub = s.bus.subscribe(replay=False)
    s.check_health(now=time.time() + JOB_TIMEOUT_S["LINEAR"] + 1)
    assert tipos(sub) == [pb.JOB_REASSIGNED]
    assert s.queue.get(job.job_id).error_message == "plazo vencido"


def test_antes_del_plazo_no_se_reasigna():
    s = CoordinatorServicer()
    enviar(s)
    s.queue.pull("w1", ["LINEAR"])
    sub = s.bus.subscribe(replay=False)
    s.check_health(now=time.time() + JOB_TIMEOUT_S["LINEAR"] - 5)
    assert tipos(sub) == []


def test_al_agotar_intentos_el_trabajo_falla_definitivamente():
    s = CoordinatorServicer()
    enviar(s)
    sub = s.bus.subscribe(replay=False)
    job_id = None
    for _ in range(3):
        job_id = s.queue.pull("w1", ["LINEAR"]).job_id
        s.check_health(now=time.time() + JOB_TIMEOUT_S["LINEAR"] + 1)
    assert tipos(sub) == [pb.JOB_REASSIGNED, pb.JOB_REASSIGNED, pb.JOB_FAILED]
    assert s.queue.get(job_id).state == pb.FAILED


def test_check_health_guarda_el_estado(tmp_path):
    store = StateStore(str(tmp_path / "estado.json"))
    s = CoordinatorServicer(store=store)
    enviar(s)
    job_id = s.queue.pull("w1", ["LINEAR"]).job_id
    s.check_health(now=time.time() + JOB_TIMEOUT_S["LINEAR"] + 1)
    assert store.load().get(job_id).state == pb.REASSIGNED


# monitor
def test_monitor_detecta_un_worker_caido_por_su_cuenta():
    s = CoordinatorServicer()
    sub = s.bus.subscribe(replay=False)
    s.registry.register("w1", "host", CAP, now=time.time() - 1000)
    hilo, detener = iniciar_monitor(s, intervalo=0.01)
    try:
        evento = sub.get(timeout=2.0)
    finally:
        detener.set()
        hilo.join(timeout=2.0)
    assert evento is not None and evento.type == pb.WORKER_DEAD
    assert not hilo.is_alive()


def test_monitor_sobrevive_a_un_error():
    class Falso:
        def __init__(self):
            self.llamadas = 0

        def check_health(self):
            self.llamadas += 1
            if self.llamadas == 1:
                raise RuntimeError("fallo de prueba")

    falso = Falso()
    hilo, detener = iniciar_monitor(falso, intervalo=0.01)
    try:
        limite = time.time() + 2.0
        while falso.llamadas < 3 and time.time() < limite:
            time.sleep(0.01)
    finally:
        detener.set()
        hilo.join(timeout=2.0)
    assert falso.llamadas >= 3
    assert hilo.daemon is True


# serve
def test_servidor_real_responde_por_la_red():
    servidor, puerto = crear_servidor(CoordinatorServicer(), puerto=0)
    servidor.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{puerto}") as canal:
            stub = pb_grpc.CoordinatorStub(canal)
            respuesta = stub.ListJobs(pb.ListJobsRequest(), timeout=5)
        assert len(respuesta.jobs) == 0
    finally:
        servidor.stop(0)
