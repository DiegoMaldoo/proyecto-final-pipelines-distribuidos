import pytest

from shared.constants import JOB_MAX_ATTEMPTS
from coordinator.job_queue import JobQueue
from proto import training_service_pb2 as pb
from shared.constants import JOB_MAX_ATTEMPTS, JOB_TIMEOUT_S


def test_submit_devuelve_job_id_y_encola():
    q = JobQueue()
    job_id, existed = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    assert len(job_id) == 64
    assert existed is False
    assert q.get(job_id).state == pb.PENDING
    assert q.pending_count() == 1


def test_submit_repetido_es_idempotente():
    q = JobQueue()
    id1, existed1 = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    id2, existed2 = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    assert id1 == id2
    assert (existed1, existed2) == (False, True)
    assert q.pending_count() == 1


def test_submit_modelo_invalido():
    q = JobQueue()
    with pytest.raises(ValueError):
        q.submit("SVM", {}, "v1", 42)

def test_pull_entrega_en_orden_y_marca_running():
    q = JobQueue()
    id1, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    id2, _ = q.submit("LINEAR", {"alpha": 10.0}, "v1", 42)
    job = q.pull("worker-1", ["LINEAR"])
    assert job.job_id == id1
    assert job.state == pb.RUNNING
    assert job.worker_id == "worker-1"
    assert job.attempts == 1
    assert job.assigned_at is not None
    assert q.pending_count() == 1


def test_pull_sin_trabajos_devuelve_none():
    q = JobQueue()
    assert q.pull("worker-1", ["LINEAR", "MLP", "CNN"]) is None


def test_pull_respeta_los_modelos_aceptados():
    q = JobQueue()
    job_id, _ = q.submit("CNN", {"filters": 8}, "v1", 42)
    assert q.pull("worker-1", ["LINEAR", "MLP"]) is None
    assert q.pending_count() == 1
    assert q.pull("worker-2", ["CNN"]).job_id == job_id


def test_un_trabajo_no_se_entrega_dos_veces():
    q = JobQueue()
    q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    assert q.pull("worker-1", ["LINEAR"]) is not None
    assert q.pull("worker-2", ["LINEAR"]) is None


def test_transicion_invalida_lanza_error():
    q = JobQueue()
    job_id, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    job = q.get(job_id)
    job.state = pb.DONE
    with pytest.raises(ValueError):
        q._transition(job, pb.RUNNING)

def _un_trabajo_corriendo(q, worker="worker-1"):
    job_id, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    q.pull(worker, ["LINEAR"])
    return job_id


def test_resultado_exitoso_marca_done():
    q = JobQueue()
    job_id = _un_trabajo_corriendo(q)
    accepted, duplicate = q.report_result(
        job_id, "worker-1", True, metrics={"rmse": 1.5},
        model_path="results/x/model.pkl", train_seconds=2.0)
    assert (accepted, duplicate) == (True, False)
    job = q.get(job_id)
    assert job.state == pb.DONE
    assert job.result["metrics"] == {"rmse": 1.5}


def test_segundo_resultado_se_descarta():
    q = JobQueue()
    job_id = _un_trabajo_corriendo(q)
    q.report_result(job_id, "worker-1", True, metrics={"rmse": 1.5})
    accepted, duplicate = q.report_result(job_id, "worker-1", True, metrics={"rmse": 99})
    assert (accepted, duplicate) == (False, True)
    assert q.get(job_id).result["metrics"] == {"rmse": 1.5}


def test_reporte_de_otro_worker_se_descarta():
    q = JobQueue()
    job_id = _un_trabajo_corriendo(q, "worker-1")
    accepted, duplicate = q.report_result(job_id, "worker-2", True, metrics={})
    assert (accepted, duplicate) == (False, False)
    assert q.get(job_id).state == pb.RUNNING


def test_job_desconocido_lanza_keyerror():
    q = JobQueue()
    with pytest.raises(KeyError):
        q.report_result("no-existe", "worker-1", True)


def test_fallo_con_intentos_restantes_reencola():
    q = JobQueue()
    job_id = _un_trabajo_corriendo(q)
    q.report_result(job_id, "worker-1", False, error_message="boom")
    job = q.get(job_id)
    assert job.state == pb.REASSIGNED
    assert job.worker_id == ""
    assert q.pending_count() == 1
    assert q.pull("worker-2", ["LINEAR"]).attempts == 2


def test_fallo_sin_intentos_restantes_es_failed():
    q = JobQueue()
    job_id, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    for _ in range(JOB_MAX_ATTEMPTS):
        job = q.pull("w", ["LINEAR"])
        assert job is not None
        q.report_result(job.job_id, "w", False, error_message="boom")
    assert q.get(job_id).state == pb.FAILED
    assert q.pull("w", ["LINEAR"]) is None

def test_requeue_worker_jobs_solo_toca_los_de_ese_worker():
    q = JobQueue()
    id1, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    id2, _ = q.submit("LINEAR", {"alpha": 10.0}, "v1", 42)
    q.pull("worker-1", ["LINEAR"])
    q.pull("worker-2", ["LINEAR"])
    assert q.requeue_worker_jobs("worker-1") == [id1]
    assert q.get(id1).state == pb.REASSIGNED
    assert q.get(id2).state == pb.RUNNING
    assert q.pending_count() == 1


def test_requeue_worker_jobs_ignora_trabajos_terminados():
    q = JobQueue()
    job_id = _un_trabajo_corriendo(q)
    q.report_result(job_id, "worker-1", True, metrics={})
    assert q.requeue_worker_jobs("worker-1") == []
    assert q.get(job_id).state == pb.DONE


def test_worker_que_siempre_cae_agota_intentos():
    q = JobQueue()
    job_id, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    for _ in range(JOB_MAX_ATTEMPTS):
        assert q.pull("w", ["LINEAR"]) is not None
        q.requeue_worker_jobs("w")
    assert q.get(job_id).state == pb.FAILED


def test_requeue_expired_reencola_si_vence_el_plazo():
    q = JobQueue()
    job_id = _un_trabajo_corriendo(q)
    job = q.get(job_id)
    ahora = job.assigned_at + JOB_TIMEOUT_S["LINEAR"] + 1
    assert q.requeue_expired(now=ahora) == [job_id]
    assert q.get(job_id).state == pb.REASSIGNED


def test_requeue_expired_no_toca_los_que_van_a_tiempo():
    q = JobQueue()
    job_id = _un_trabajo_corriendo(q)
    job = q.get(job_id)
    assert q.requeue_expired(now=job.assigned_at + 1) == []
    assert q.get(job_id).state == pb.RUNNING


def test_el_plazo_depende_del_modelo():
    q = JobQueue()
    job_id, _ = q.submit("CNN", {"filters": 8}, "v1", 42)
    job = q.pull("worker-1", ["CNN"])
    ahora = job.assigned_at + JOB_TIMEOUT_S["LINEAR"] + 1
    assert q.requeue_expired(now=ahora) == []

