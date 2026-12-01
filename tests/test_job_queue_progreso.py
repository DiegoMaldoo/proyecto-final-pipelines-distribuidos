from coordinator.job_queue import JobQueue
from proto import training_service_pb2 as pb


def en_ejecucion():
    q = JobQueue()
    job_id, _ = q.submit("MLP", {"epochs": 5}, "v1", 42)
    q.pull("w1", ["MLP"])
    return q, job_id


def test_report_progress_actualiza_el_trabajo_en_ejecucion():
    q, job_id = en_ejecucion()
    assert q.report_progress(job_id, "w1", 2, 5, 0.75) is True
    job = q.get(job_id)
    assert (job.epoch, job.total_epochs, job.last_loss) == (2, 5, 0.75)


def test_report_progress_de_otro_worker_se_rechaza():
    q, job_id = en_ejecucion()
    assert q.report_progress(job_id, "w2", 2, 5, 0.75) is False
    assert q.get(job_id).epoch == 0


def test_report_progress_de_trabajo_desconocido_o_pendiente_se_rechaza():
    q = JobQueue()
    job_id, _ = q.submit("MLP", {"epochs": 5}, "v1", 42)
    assert q.report_progress(job_id, "w1", 1, 5, 0.5) is False   # sigue PENDING
    assert q.report_progress("nada", "w1", 1, 5, 0.5) is False


def test_grid_ids_for_job_devuelve_los_grids_que_lo_contienen():
    q = JobQueue()
    grid_id, job_ids = q.submit_grid("LINEAR", {}, {"alpha": [1.0, 2.0]}, "v1", 42)
    suelto, _ = q.submit("LINEAR", {"alpha": 99.0}, "v1", 42)
    assert q.grid_ids_for_job(job_ids[0]) == [grid_id]
    assert q.grid_ids_for_job(suelto) == []