import json
import os

import grpc
import pytest

from coordinator.server import CoordinatorServicer
from coordinator.state_store import StateStore
from proto import training_service_pb2 as pb


class Abortado(Exception):
    def __init__(self, code, details):
        super().__init__(details)
        self.code = code


class ContextoFalso:
    def abort(self, code, details):
        raise Abortado(code, details)


def spec(model=pb.LINEAR, config=None):
    config = {"alpha": 1.0} if config is None else config
    return pb.JobSpec(model_type=model, config_json=json.dumps(config),
                      dataset_version="v1", seed=42)


def enviar(s, **kwargs):
    return s.SubmitJob(pb.SubmitJobRequest(spec=spec(**kwargs)), ContextoFalso())


def enviar_grid(s, grid=None):
    grid = {"alpha": [0.1, 1.0, 10.0]} if grid is None else grid
    return s.SubmitGridSearch(pb.GridSearchRequest(
        model_type=pb.LINEAR,
        base_config_json=json.dumps({"model": "ridge"}),
        param_grid_json=json.dumps(grid),
        dataset_version="v1", seed=42), ContextoFalso())


def terminar_todos(s, modelo, valores):
    """Simula a un worker: toma cada trabajo y reporta su val_rmse."""
    ids = []
    for valor in valores:
        job = s.queue.pull("w1", [modelo])
        s.queue.report_result(job.job_id, "w1", True, metrics={"val_rmse": valor},
                              model_path="m.pkl", train_seconds=1.5)
        ids.append(job.job_id)
    return ids


# ---------------------------------------------------------------- SubmitJob
def test_submit_job_devuelve_id_y_estado_pendiente():
    r = enviar(CoordinatorServicer())
    assert len(r.job_id) == 64
    assert r.state == pb.PENDING
    assert r.already_existed is False


def test_submit_job_repetido_es_idempotente_y_no_publica_evento():
    s = CoordinatorServicer()
    primero = enviar(s)
    sub = s.bus.subscribe(replay=False)
    segundo = enviar(s)
    assert segundo.job_id == primero.job_id
    assert segundo.already_existed is True
    assert sub.get(timeout=0.05) is None


def test_submit_job_con_tipo_no_especificado_es_invalid_argument():
    with pytest.raises(Abortado) as e:
        enviar(CoordinatorServicer(), model=pb.MODEL_TYPE_UNSPECIFIED)
    assert e.value.code == grpc.StatusCode.INVALID_ARGUMENT


def test_submit_job_con_config_ilegible_es_invalid_argument():
    s = CoordinatorServicer()
    peticion = pb.SubmitJobRequest(spec=pb.JobSpec(
        model_type=pb.LINEAR, config_json="{no es json", dataset_version="v1", seed=42))
    with pytest.raises(Abortado) as e:
        s.SubmitJob(peticion, ContextoFalso())
    assert e.value.code == grpc.StatusCode.INVALID_ARGUMENT


def test_submit_job_publica_job_submitted():
    s = CoordinatorServicer()
    sub = s.bus.subscribe(replay=False)
    r = enviar(s)
    evento = sub.get(timeout=0.1)
    assert evento.type == pb.JOB_SUBMITTED
    assert evento.job_id == r.job_id


def test_submit_job_guarda_el_estado_en_disco(tmp_path):
    path = str(tmp_path / "estado.json")
    s = CoordinatorServicer(store=StateStore(path))
    enviar(s)
    assert os.path.exists(path)


# ---------------------------------------------------------- SubmitGridSearch
def test_submit_grid_crea_un_trabajo_por_combinacion():
    r = enviar_grid(CoordinatorServicer())
    assert len(r.grid_id) == 64
    assert r.total_jobs == 3
    assert len(r.job_ids) == 3


def test_submit_grid_con_hiperparametro_vacio_es_invalid_argument():
    with pytest.raises(Abortado) as e:
        enviar_grid(CoordinatorServicer(), grid={"alpha": []})
    assert e.value.code == grpc.StatusCode.INVALID_ARGUMENT


# ------------------------------------------------------------- GetJobStatus
def test_get_job_status_conocido_y_desconocido():
    s = CoordinatorServicer()
    job_id = enviar(s).job_id
    st = s.GetJobStatus(pb.GetJobStatusRequest(job_id=job_id), ContextoFalso())
    assert st.job_id == job_id
    assert st.model_type == pb.LINEAR
    assert st.state == pb.PENDING
    with pytest.raises(Abortado) as e:
        s.GetJobStatus(pb.GetJobStatusRequest(job_id="nada"), ContextoFalso())
    assert e.value.code == grpc.StatusCode.NOT_FOUND


# --------------------------------------------------------------- GetResult
def test_get_result_de_trabajo_terminado():
    s = CoordinatorServicer()
    job_id = enviar(s).job_id
    terminar_todos(s, "LINEAR", [2.5])
    r = s.GetResult(pb.GetResultRequest(job_id=job_id), ContextoFalso())
    assert r.state == pb.DONE
    assert json.loads(r.metrics_json) == {"val_rmse": 2.5}
    assert r.model_path == "m.pkl"
    assert r.worker_id == "w1"
    assert r.train_seconds == 1.5


def test_get_result_de_trabajo_pendiente_no_trae_metricas():
    s = CoordinatorServicer()
    job_id = enviar(s).job_id
    r = s.GetResult(pb.GetResultRequest(job_id=job_id), ContextoFalso())
    assert r.state == pb.PENDING
    assert r.metrics_json == ""


def test_get_result_desconocido_es_not_found():
    with pytest.raises(Abortado) as e:
        CoordinatorServicer().GetResult(pb.GetResultRequest(job_id="nada"), ContextoFalso())
    assert e.value.code == grpc.StatusCode.NOT_FOUND


# ------------------------------------------------------------ GetGridResult
def test_get_grid_result_antes_y_despues_de_terminar():
    s = CoordinatorServicer()
    grid_id = enviar_grid(s).grid_id
    r = s.GetGridResult(pb.GetGridResultRequest(grid_id=grid_id), ContextoFalso())
    assert r.finished is False
    assert r.best_job_id == ""
    assert len(r.results) == 3

    terminar_todos(s, "LINEAR", [5.0, 2.0, 9.0])
    r = s.GetGridResult(pb.GetGridResultRequest(grid_id=grid_id), ContextoFalso())
    assert r.finished is True
    assert r.metric_name == "val_rmse"
    mejor = next(x for x in r.results if x.job_id == r.best_job_id)
    assert json.loads(mejor.metrics_json) == {"val_rmse": 2.0}


def test_get_grid_result_desconocido_es_not_found():
    with pytest.raises(Abortado) as e:
        CoordinatorServicer().GetGridResult(pb.GetGridResultRequest(grid_id="nada"),
                                            ContextoFalso())
    assert e.value.code == grpc.StatusCode.NOT_FOUND


# ----------------------------------------------------------------- ListJobs
def test_list_jobs_devuelve_todos_los_trabajos():
    s = CoordinatorServicer()
    enviar(s, config={"alpha": 1.0})
    enviar(s, config={"alpha": 2.0})
    r = s.ListJobs(pb.ListJobsRequest(), ContextoFalso())
    assert len(r.jobs) == 2