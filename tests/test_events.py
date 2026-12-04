import threading

from coordinator.events import EventBus
from proto import training_service_pb2 as pb


def test_publicar_sin_suscriptores_no_falla():
    bus = EventBus()
    evento = bus.publish(pb.JOB_SUBMITTED, job_id="j1", now=1.0)
    assert evento.type == pb.JOB_SUBMITTED
    assert evento.job_id == "j1"


def test_evento_trae_los_campos_y_el_timestamp_en_milisegundos():
    bus = EventBus()
    sub = bus.subscribe(replay=False)
    bus.publish(pb.JOB_PROGRESS, job_id="j1", worker_id="w1", state=pb.RUNNING,
                epoch=3, loss=0.5, message="ok", now=2.5)
    e = sub.get(timeout=0.1)
    assert (e.type, e.job_id, e.worker_id, e.state) == (pb.JOB_PROGRESS, "j1", "w1", pb.RUNNING)
    assert e.epoch == 3 and e.loss == 0.5 and e.message == "ok"
    assert e.timestamp_ms == 2500


def test_todos_los_suscriptores_reciben_el_evento():
    bus = EventBus()
    a = bus.subscribe(replay=False)
    b = bus.subscribe(replay=False)
    bus.publish(pb.WORKER_REGISTERED, worker_id="w1", now=1.0)
    assert a.get(timeout=0.1).worker_id == "w1"
    assert b.get(timeout=0.1).worker_id == "w1"


def test_suscriptor_nuevo_recibe_el_historial_en_orden():
    bus = EventBus()
    for i in range(3):
        bus.publish(pb.JOB_SUBMITTED, job_id=f"j{i}", now=float(i))
    sub = bus.subscribe()
    assert [sub.get(timeout=0.1).job_id for _ in range(3)] == ["j0", "j1", "j2"]
    assert sub.get(timeout=0.05) is None


def test_el_historial_esta_acotado():
    bus = EventBus(history_size=3)
    for i in range(5):
        bus.publish(pb.JOB_SUBMITTED, job_id=f"j{i}", now=float(i))
    sub = bus.subscribe()
    assert [sub.get(timeout=0.1).job_id for _ in range(3)] == ["j2", "j3", "j4"]
    assert sub.get(timeout=0.05) is None


def test_suscriptor_lento_pierde_los_mas_viejos_y_no_bloquea():
    bus = EventBus(queue_size=2)
    sub = bus.subscribe(replay=False)
    for i in range(5):
        bus.publish(pb.JOB_PROGRESS, job_id=f"j{i}", now=float(i))
    assert sub.dropped == 3
    assert [sub.get(timeout=0.1).job_id for _ in range(2)] == ["j3", "j4"]


def test_get_devuelve_none_si_no_hay_eventos():
    sub = EventBus().subscribe(replay=False)
    assert sub.get(timeout=0.05) is None


def test_cerrar_la_suscripcion_deja_de_recibir():
    bus = EventBus()
    sub = bus.subscribe(replay=False)
    assert bus.subscriber_count == 1
    sub.close()
    assert bus.subscriber_count == 0
    bus.publish(pb.JOB_DONE, job_id="j1", now=1.0)
    assert sub.get(timeout=0.05) is None


def test_publicar_desde_varios_hilos_no_pierde_eventos():
    bus = EventBus(queue_size=1000)
    sub = bus.subscribe(replay=False)

    def trabajo(k):
        for i in range(100):
            bus.publish(pb.JOB_PROGRESS, job_id=f"{k}-{i}", now=0.0)

    hilos = [threading.Thread(target=trabajo, args=(k,)) for k in range(4)]
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()

    recibidos = 0
    while sub.get(timeout=0.01) is not None:
        recibidos += 1
    assert recibidos == 400