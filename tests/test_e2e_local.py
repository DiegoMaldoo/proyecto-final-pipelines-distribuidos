"""Extremo a extremo local: servidor gRPC real + worker real + cliente real.

Solo se reemplaza el entrenamiento (execute_job) por uno falso y rápido.
Todo lo demás (red, registro, latidos, PullJob, avance, resultado, eventos)
es el código de verdad.
"""
import json
import threading
import time

import grpc
import pytest

import worker.agent as agente
from coordinator.server import CoordinatorServicer, crear_servidor, iniciar_monitor
from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc


def entrenamiento_falso(assignment, on_progress=None):
    config = json.loads(assignment.spec.config_json)
    for epoca in range(1, 4):
        on_progress(epoca, 3, 1.0 / epoca)
    return {"metrics": {"val_rmse": float(config.get("alpha", 1.0))},
            "model_path": f"modelos/{assignment.job_id[:8]}.pkl",
            "train_seconds": 0.01}


@pytest.fixture
def cluster(monkeypatch):
    monkeypatch.setattr(agente, "execute_job", entrenamiento_falso)
    monkeypatch.setattr(agente, "validate_data_package", lambda *a, **k: True)
    servicio = CoordinatorServicer()
    servidor, puerto = crear_servidor(servicio, puerto=0)
    servidor.start()
    hilo_monitor, detener_monitor = iniciar_monitor(servicio, intervalo=0.2)
    parar = threading.Event()
    hilo_worker = threading.Thread(
        target=agente.run_worker,
        args=(f"127.0.0.1:{puerto}", "w-e2e", parar, 0.05), daemon=True)
    hilo_worker.start()
    canal = grpc.insecure_channel(f"127.0.0.1:{puerto}")
    try:
        yield servicio, pb_grpc.CoordinatorStub(canal)
    finally:
        parar.set()
        hilo_worker.join(timeout=5.0)
        detener_monitor.set()
        hilo_monitor.join(timeout=2.0)
        canal.close()
        servidor.stop(0)


def tipos_publicados(servicio):
    sub = servicio.bus.subscribe(replay=True)
    salida = []
    while True:
        evento = sub.get(timeout=0.01)
        if evento is None:
            sub.close()
            return salida
        salida.append(evento.type)


def esperar(condicion, segundos=10.0):
    limite = time.time() + segundos
    while time.time() < limite:
        valor = condicion()
        if valor:
            return valor
        time.sleep(0.05)
    return None


def spec(alpha):
    return pb.JobSpec(model_type=pb.LINEAR, config_json=json.dumps({"alpha": alpha}),
                      dataset_version="v1", seed=42)


def test_un_trabajo_viaja_de_cliente_a_worker_y_vuelve(cluster):
    servicio, stub = cluster
    job_id = stub.SubmitJob(pb.SubmitJobRequest(spec=spec(2.5))).job_id

    estado = esperar(lambda: stub.GetJobStatus(
        pb.GetJobStatusRequest(job_id=job_id)).state == pb.DONE)
    assert estado, "el trabajo no llegó a DONE"

    resultado = stub.GetResult(pb.GetResultRequest(job_id=job_id))
    assert json.loads(resultado.metrics_json)["val_rmse"] == 2.5
    assert stub.GetJobStatus(pb.GetJobStatusRequest(job_id=job_id)).worker_id == "w-e2e"

    tipos = tipos_publicados(servicio)
    for esperado in (pb.WORKER_REGISTERED, pb.JOB_SUBMITTED, pb.JOB_ASSIGNED,
                     pb.JOB_PROGRESS, pb.JOB_DONE):
        assert esperado in tipos


def test_grid_search_completo_elige_el_mejor(cluster):
    servicio, stub = cluster
    respuesta = stub.SubmitGridSearch(pb.GridSearchRequest(
        model_type=pb.LINEAR, base_config_json=json.dumps({"model": "ridge"}),
        param_grid_json=json.dumps({"alpha": [3.0, 0.5, 9.0]}),
        dataset_version="v1", seed=42))

    grid = esperar(lambda: (lambda g: g if g.finished else None)(
        stub.GetGridResult(pb.GetGridResultRequest(grid_id=respuesta.grid_id))))
    assert grid, "el grid no terminó"
    assert len(grid.results) == 3
    mejor = stub.GetResult(pb.GetResultRequest(job_id=grid.best_job_id))
    assert json.loads(mejor.metrics_json)["val_rmse"] == 0.5
    tipos = tipos_publicados(servicio)
    assert pb.GRID_DONE in tipos
