import os

import pytest

from coordinator.job_queue import JobQueue
from coordinator.state_store import StateStore
from proto import training_service_pb2 as pb


def ruta(tmp_path):
    return str(tmp_path / "estado" / "cola.json")


def guardar_y_cargar(q, path):
    StateStore(path).save(q)
    return StateStore(path).load()


def test_cargar_sin_archivo_devuelve_cola_vacia(tmp_path):
    q = StateStore(ruta(tmp_path)).load()
    assert q.pending_count() == 0


def test_guardar_y_cargar_conserva_trabajos_pendientes(tmp_path):
    q = JobQueue()
    j1, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    j2, _ = q.submit("MLP", {"epochs": 5}, "v1", 42)
    q2 = guardar_y_cargar(q, ruta(tmp_path))
    assert q2.pending_count() == 2
    assert q2.get(j1).config == {"alpha": 1.0}
    assert q2.get(j2).model_type == "MLP"
    assert q2.get(j1).state == pb.PENDING


def test_resultado_terminado_sobrevive_y_el_reenvio_sigue_siendo_idempotente(tmp_path):
    q = JobQueue()
    j1, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    job = q.pull("w1", ["LINEAR"])
    q.report_result(job.job_id, "w1", True, metrics={"val_rmse": 2.5},
                    model_path="m.pkl", train_seconds=1.5)
    q2 = guardar_y_cargar(q, ruta(tmp_path))
    assert q2.get(j1).state == pb.DONE
    assert q2.get(j1).result["metrics"] == {"val_rmse": 2.5}
    _, existia = q2.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    assert existia is True
    assert q2.pending_count() == 0


def test_trabajo_en_ejecucion_se_reasigna_al_recuperar(tmp_path):
    q = JobQueue()
    j1, _ = q.submit("LINEAR", {"alpha": 1}, "v1", 42)
    q.submit("LINEAR", {"alpha": 2}, "v1", 42)
    q.pull("w1", ["LINEAR"])                       # j1 queda RUNNING
    q2 = guardar_y_cargar(q, ruta(tmp_path))
    assert q2.get(j1).state == pb.REASSIGNED
    assert q2.get(j1).worker_id == ""
    primero = q2.pull("w2", ["LINEAR"])
    assert primero.job_id == j1                    # vuelve al frente de la cola
    assert primero.attempts == 2                   # conserva el intento anterior


def test_los_grids_sobreviven(tmp_path):
    q = JobQueue()
    grid_id, _ = q.submit_grid("LINEAR", {}, {"alpha": [1.0, 2.0]}, "v1", 42)
    for valor in (5.0, 3.0):
        job = q.pull("w1", ["LINEAR"])
        q.report_result(job.job_id, "w1", True, metrics={"val_rmse": valor})
    q2 = guardar_y_cargar(q, ruta(tmp_path))
    r = q2.get_grid_result(grid_id)
    assert r["finished"] is True
    assert r["best_job_id"] == q.get_grid_result(grid_id)["best_job_id"]


def test_trabajo_fallido_conserva_el_error(tmp_path):
    q = JobQueue()
    j1, _ = q.submit("LINEAR", {"alpha": 1.0}, "v1", 42)
    for _ in range(3):
        job = q.pull("w1", ["LINEAR"])
        q.report_result(job.job_id, "w1", False, error_message="se cayo")
    q2 = guardar_y_cargar(q, ruta(tmp_path))
    assert q2.get(j1).state == pb.FAILED
    assert q2.get(j1).error_message == "se cayo"


def test_guardar_no_deja_archivos_temporales(tmp_path):
    StateStore(ruta(tmp_path)).save(JobQueue())
    assert os.listdir(tmp_path / "estado") == ["cola.json"]


def test_archivo_corrupto_lanza_valueerror(tmp_path):
    path = ruta(tmp_path)
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("{esto no es json")
    with pytest.raises(ValueError):
        StateStore(path).load()


def test_archivo_con_estructura_invalida_lanza_valueerror(tmp_path):
    path = ruta(tmp_path)
    os.makedirs(os.path.dirname(path))
    with open(path, "w") as f:
        f.write("{}")
    with pytest.raises(ValueError):
        StateStore(path).load()