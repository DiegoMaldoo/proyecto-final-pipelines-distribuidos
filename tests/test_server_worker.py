import json
import os

import grpc
import pytest

from coordinator.server import CoordinatorServicer
from coordinator.state_store import StateStore
from proto import training_service_pb2 as pb
from shared.constants import HEARTBEAT_INTERVAL_S, JOB_TIMEOUT_S
from tests.test_server_cliente import Abortado, ContextoFalso, enviar, enviar_grid

CAP = {"LINEAR": 4, "MLP": 2, "CNN": 1}
TODOS = (pb.LINEAR, pb.MLP, pb.CNN)


def registrar(s, worker="w1"):
    return s.RegisterWorker(
        pb.RegisterWorkerRequest(worker_id=worker, hostname="host", capacity=CAP),
        ContextoFalso())


def latido(s, worker="w1", ready=True):
    return s.Heartbeat(pb.HeartbeatRequest(worker_id=worker, ready=ready), ContextoFalso())


def pedir(s, worker="w1", modelos=TODOS):
    return s.PullJob(pb.PullJobRequest(worker_id=worker, accepted=list(modelos)),
                     ContextoFalso())


def reportar(s, job_id, worker="w1", success=True, metrics=None, error=""):
    metricas = {"val_rmse": 2.0} if metrics is None else metrics
    return s.ReportResult(pb.ReportResultRequest(
        job_id=job_id, worker_id=worker, success=success,
        metrics_json=json.dumps(metricas), model_path="m.pkl",
        train_seconds=1.5, error_message=error), ContextoFalso())


def tipos(sub):
    salida = []
    while True:
        evento = sub.get(timeout=0.01)
        if evento is None:
            return salida
        salida.append(evento.type)


def nuevo(**kwargs):
    s = CoordinatorServicer(**kwargs)
    registrar(s)
    return s


# ------------------------------------------------------------ RegisterWorker
def test_register_worker_responde_ok_y_publica_evento():
    s = CoordinatorServicer()
    sub = s.bus.subscribe(replay=False)
    r = registrar(s)
    assert r.ok is True
    assert r.heartbeat_interval_s == HEARTBEAT_INTERVAL_S
    assert s.registry.is_alive("w1")
    assert tipos(sub) == [pb.WORKER_REGISTERED]


def test_register_worker_sin_id_es_invalid_argument():
    with pytest.raises(Abortado) as e:
        CoordinatorServicer().RegisterWorker(pb.RegisterWorkerRequest(), ContextoFalso())
    assert e.value.code == grpc.StatusCode.INVALID_ARGUMENT


def test_register_worker_de_nuevo_reasigna_sus_trabajos_en_ejecucion():
    s = nuevo()
    job_id = enviar(s).job_id
    pedir(s)                                       # w1 ejecuta el trabajo
    sub = s.bus.subscribe(replay=False)
    registrar(s)                                   # w1 se reinicio y vuelve a registrarse
    assert s.queue.get(job_id).state == pb.REASSIGNED
    assert pb.JOB_REASSIGNED in tipos(sub)


# ----------------------------------------------------------------- Heartbeat
def test_heartbeat_de_worker_registrado_y_desconocido():
    s = nuevo()
    assert latido(s).ack is True
    assert latido(s, worker="fantasma").ack is False


# ------------------------------------------------------------------- PullJob
def test_pull_sin_trabajos_no_entrega_nada():
    assert pedir(nuevo()).has_job is False


def test_pull_entrega_el_trabajo_con_su_especificacion():
    s = nuevo()
    job_id = enviar(s, config={"alpha": 1.0}).job_id
    sub = s.bus.subscribe(replay=False)
    r = pedir(s)
    assert r.has_job is True
    a = r.assignment
    assert a.job_id == job_id
    assert a.spec.model_type == pb.LINEAR
    assert json.loads(a.spec.config_json) == {"alpha": 1.0}
    assert a.spec.dataset_version == "v1" and a.spec.seed == 42
    assert a.timeout_s == JOB_TIMEOUT_S["LINEAR"]
    assert a.attempt == 1
    assert a.resume_checkpoint == ""
    assert s.queue.get(job_id).state == pb.RUNNING
    assert tipos(sub) == [pb.JOB_ASSIGNED]


def test_pull_respeta_los_tipos_aceptados():
    s = nuevo()
    enviar(s, model=pb.MLP, config={"epochs": 3})
    assert pedir(s, modelos=[pb.LINEAR]).has_job is False
    assert pedir(s, modelos=[pb.MLP]).has_job is True


def test_pull_de_worker_no_registrado_no_entrega_nada():
    s = CoordinatorServicer()
    enviar(s)
    assert pedir(s, worker="fantasma").has_job is False
    assert s.queue.pending_count() == 1


def test_pull_de_worker_no_listo_no_entrega_nada():
    s = nuevo()
    enviar(s)
    latido(s, ready=False)
    assert pedir(s).has_job is False
    latido(s, ready=True)
    assert pedir(s).has_job is True


def test_reasignacion_entrega_el_checkpoint_si_existe_en_disco(tmp_path):
    s = nuevo(checkpoints_dir=str(tmp_path))
    registrar(s, worker="w2")
    job_id = enviar(s, model=pb.MLP, config={"epochs": 3}).job_id
    pedir(s, worker="w1")
    ckpt = tmp_path / job_id / "ckpt.pt"
    ckpt.parent.mkdir()
    ckpt.write_bytes(b"x")
    s.queue.requeue_worker_jobs("w1")
    a = pedir(s, worker="w2").assignment
    assert a.attempt == 2
    assert a.resume_checkpoint == str(ckpt)


def test_reasignacion_sin_checkpoint_en_disco_no_pide_reanudar(tmp_path):
    s = nuevo(checkpoints_dir=str(tmp_path))
    registrar(s, worker="w2")
    enviar(s, model=pb.MLP, config={"epochs": 3})
    pedir(s, worker="w1")
    s.queue.requeue_worker_jobs("w1")
    a = pedir(s, worker="w2").assignment
    assert a.attempt == 2
    assert a.resume_checkpoint == ""


# ------------------------------------------------------------ ReportProgress
def test_report_progress_actualiza_estado_y_publica_evento():
    s = nuevo()
    job_id = enviar(s, model=pb.MLP, config={"epochs": 5}).job_id
    pedir(s)
    sub = s.bus.subscribe(replay=False)
    ack = s.ReportProgress(pb.ReportProgressRequest(
        job_id=job_id, worker_id="w1", epoch=2, total_epochs=5, loss=0.5), ContextoFalso())
    assert ack.accepted is True
    st = s.GetJobStatus(pb.GetJobStatusRequest(job_id=job_id), ContextoFalso())
    assert (st.epoch, st.total_epochs, st.last_loss) == (2, 5, 0.5)
    assert tipos(sub) == [pb.JOB_PROGRESS]


def test_report_progress_de_otro_worker_se_rechaza():
    s = nuevo()
    job_id = enviar(s, model=pb.MLP, config={"epochs": 5}).job_id
    pedir(s)
    sub = s.bus.subscribe(replay=False)
    ack = s.ReportProgress(pb.ReportProgressRequest(
        job_id=job_id, worker_id="w2", epoch=1, total_epochs=5, loss=0.5), ContextoFalso())
    assert ack.accepted is False
    assert tipos(sub) == []


# -------------------------------------------------------------- ReportResult
def test_report_result_exitoso_guarda_el_resultado_y_publica_job_done(tmp_path):
    path = str(tmp_path / "estado.json")
    s = nuevo(store=StateStore(path))
    job_id = enviar(s).job_id
    pedir(s)
    sub = s.bus.subscribe(replay=False)
    ack = reportar(s, job_id)
    assert (ack.accepted, ack.duplicate) == (True, False)
    r = s.GetResult(pb.GetResultRequest(job_id=job_id), ContextoFalso())
    assert r.state == pb.DONE and json.loads(r.metrics_json) == {"val_rmse": 2.0}
    assert tipos(sub) == [pb.JOB_DONE]
    assert os.path.exists(path)


def test_report_result_duplicado_se_descarta_sin_eventos():
    s = nuevo()
    job_id = enviar(s).job_id
    pedir(s)
    reportar(s, job_id)
    sub = s.bus.subscribe(replay=False)
    ack = reportar(s, job_id, metrics={"val_rmse": 99.0})
    assert (ack.accepted, ack.duplicate) == (False, True)
    r = s.GetResult(pb.GetResultRequest(job_id=job_id), ContextoFalso())
    assert json.loads(r.metrics_json) == {"val_rmse": 2.0}      # gana el primero
    assert tipos(sub) == []


def test_fallo_con_intentos_restantes_publica_job_reassigned():
    s = nuevo()
    job_id = enviar(s).job_id
    pedir(s)
    sub = s.bus.subscribe(replay=False)
    ack = reportar(s, job_id, success=False, error="se cayo")
    assert ack.accepted is True
    assert s.queue.get(job_id).state == pb.REASSIGNED
    assert tipos(sub) == [pb.JOB_REASSIGNED]


def test_fallo_sin_intentos_restantes_publica_job_failed():
    s = nuevo()
    job_id = enviar(s).job_id
    for _ in range(3):
        pedir(s)
        sub = s.bus.subscribe(replay=False)
        reportar(s, job_id, success=False, error="se cayo")
    assert s.queue.get(job_id).state == pb.FAILED
    assert tipos(sub) == [pb.JOB_FAILED]


def test_report_result_de_trabajo_desconocido_es_not_found():
    s = nuevo()
    with pytest.raises(Abortado) as e:
        reportar(s, "nada")
    assert e.value.code == grpc.StatusCode.NOT_FOUND


def test_report_result_exitoso_con_metricas_ilegibles_es_invalid_argument():
    s = nuevo()
    job_id = enviar(s).job_id
    pedir(s)
    peticion = pb.ReportResultRequest(job_id=job_id, worker_id="w1", success=True,
                                      metrics_json="{no es json")
    with pytest.raises(Abortado) as e:
        s.ReportResult(peticion, ContextoFalso())
    assert e.value.code == grpc.StatusCode.INVALID_ARGUMENT


def test_grid_done_se_publica_solo_al_terminar_el_ultimo_trabajo():
    s = nuevo()
    grid_id = enviar_grid(s).grid_id
    sub = s.bus.subscribe(replay=False)
    for valor in (5.0, 2.0):
        job = pedir(s).assignment
        reportar(s, job.job_id, metrics={"val_rmse": valor})
    assert pb.GRID_DONE not in tipos(sub)
    job = pedir(s).assignment
    reportar(s, job.job_id, metrics={"val_rmse": 9.0})
    eventos = []
    while True:
        e = sub.get(timeout=0.01)
        if e is None:
            break
        eventos.append(e)
    terminados = [e for e in eventos if e.type == pb.GRID_DONE]
    assert len(terminados) == 1 and terminados[0].message == grid_id