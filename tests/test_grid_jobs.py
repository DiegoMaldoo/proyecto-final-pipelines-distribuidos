import pytest

from coordinator.job_queue import JobQueue


def hacer_grid(q, model="LINEAR", base=None, grid=None):
    base = base if base is not None else {"model": "ridge"}
    grid = grid if grid is not None else {"alpha": [0.1, 1.0, 10.0]}
    return q.submit_grid(model, base, grid, "v1", 42)


def terminar(q, worker, modelo, valor_metrica, nombre_metrica):
    job = q.pull(worker, [modelo])
    q.report_result(job.job_id, worker, True, metrics={nombre_metrica: valor_metrica})
    return job.job_id


def test_submit_grid_crea_un_trabajo_por_combinacion():
    q = JobQueue()
    grid_id, job_ids = hacer_grid(q)
    assert len(job_ids) == 3
    assert q.pending_count() == 3


def test_submit_grid_es_idempotente():
    q = JobQueue()
    g1, ids1 = hacer_grid(q)
    g2, ids2 = hacer_grid(q)
    assert g1 == g2 and ids1 == ids2
    assert q.pending_count() == 3


def test_submit_grid_deduplica_combinaciones_repetidas():
    q = JobQueue()
    _, job_ids = hacer_grid(q, grid={"alpha": [1.0, 1.0]})
    assert len(job_ids) == 1


def test_grid_no_terminado_no_tiene_mejor():
    q = JobQueue()
    grid_id, _ = hacer_grid(q)
    r = q.get_grid_result(grid_id)
    assert r["finished"] is False
    assert r["best_job_id"] == ""


def test_mejor_trabajo_minimiza_val_rmse_en_modelos_de_regresion():
    q = JobQueue()
    grid_id, _ = hacer_grid(q)
    ids = [terminar(q, "w1", "LINEAR", v, "val_rmse") for v in (5.0, 2.0, 9.0)]
    r = q.get_grid_result(grid_id)
    assert r["finished"] is True
    assert r["metric_name"] == "val_rmse"
    assert r["best_job_id"] == ids[1]          # el de val_rmse = 2.0


def test_mejor_trabajo_maximiza_balanced_accuracy_en_cnn():
    q = JobQueue()
    grid_id, _ = hacer_grid(q, model="CNN", base={}, grid={"filters": [8, 16]})
    ids = [terminar(q, "w1", "CNN", v, "val_balanced_accuracy") for v in (0.60, 0.85)]
    r = q.get_grid_result(grid_id)
    assert r["best_job_id"] == ids[1]          # el de 0.85


def test_grid_con_todos_los_trabajos_fallidos_no_tiene_mejor():
    q = JobQueue()
    grid_id, _ = hacer_grid(q, grid={"alpha": [1.0]})
    for _ in range(3):                          # JOB_MAX_ATTEMPTS = 3
        job = q.pull("w1", ["LINEAR"])
        q.report_result(job.job_id, "w1", False, error_message="falla")
    r = q.get_grid_result(grid_id)
    assert r["finished"] is True
    assert r["best_job_id"] == ""


def test_grid_desconocido_lanza_keyerror():
    q = JobQueue()
    with pytest.raises(KeyError):
        q.get_grid_result("no-existe")