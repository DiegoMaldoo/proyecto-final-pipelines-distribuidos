from coordinator.health import WorkerRegistry
from shared.constants import HEARTBEAT_INTERVAL_S, HEARTBEAT_MISSED_LIMIT

LIMITE = HEARTBEAT_INTERVAL_S * HEARTBEAT_MISSED_LIMIT   # 6 s sin avisar => caido
CAP = {"LINEAR": 4, "MLP": 2, "CNN": 1}


def nuevo(now=0.0):
    r = WorkerRegistry()
    r.register("w1", "host-1", CAP, now=now)
    return r


def latido(r, now, ready=True, worker="w1"):
    return r.heartbeat(worker, ready, [], 10.0, 20.0, now=now)


def test_worker_registrado_esta_vivo():
    r = nuevo()
    assert r.is_alive("w1", now=1.0) is True


def test_heartbeat_de_worker_desconocido_devuelve_false():
    r = WorkerRegistry()
    assert latido(r, now=1.0, worker="fantasma") is False


def test_dentro_del_limite_no_esta_caido():
    r = nuevo()
    assert r.find_dead(now=LIMITE) == []          # justo en el limite sigue vivo
    assert r.is_alive("w1", now=LIMITE) is True


def test_pasado_el_limite_se_declara_caido():
    r = nuevo()
    assert r.find_dead(now=LIMITE + 0.1) == ["w1"]
    assert r.is_alive("w1", now=LIMITE + 0.1) is False


def test_caido_se_reporta_una_sola_vez():
    r = nuevo()
    assert r.find_dead(now=LIMITE + 1) == ["w1"]
    assert r.find_dead(now=LIMITE + 2) == []


def test_heartbeat_renueva_el_plazo():
    r = nuevo()
    assert latido(r, now=5.0) is True
    assert r.find_dead(now=10.0) == []             # 10 - 5 = 5 s < 6 s
    assert r.find_dead(now=11.5) == ["w1"]         # 11.5 - 5 = 6.5 s > 6 s


def test_heartbeat_de_worker_caido_devuelve_false():
    r = nuevo()
    r.find_dead(now=LIMITE + 1)
    assert latido(r, now=LIMITE + 2) is False      # debe volver a registrarse


def test_registrar_de_nuevo_revive_al_worker():
    r = nuevo()
    r.find_dead(now=LIMITE + 1)
    r.register("w1", "host-1", CAP, now=LIMITE + 2)
    assert r.is_alive("w1", now=LIMITE + 3) is True
    assert latido(r, now=LIMITE + 3) is True


def test_worker_no_listo_no_recibe_trabajos():
    r = nuevo()
    latido(r, now=1.0, ready=False)
    assert r.is_ready("w1", now=1.5) is False
    latido(r, now=2.0, ready=True)
    assert r.is_ready("w1", now=2.5) is True


def test_worker_caido_no_esta_listo():
    r = nuevo()
    latido(r, now=1.0, ready=True)
    assert r.is_ready("w1", now=1.0 + LIMITE + 1) is False