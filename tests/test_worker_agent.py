"""Pruebas para validacion del paquete de datos y metricas de heartbeat en worker.agent."""
import json
import threading
from pathlib import Path

import grpc

import numpy as np

from data_prep.create_manifest import write_manifest
from proto import training_service_pb2 as pb
from worker import agent


def _create_valid_package(pkg_dir: Path) -> None:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "objetos.csv").write_text("annotation_token,scene_token\na1,s1\n", encoding="utf-8")
    np.save(pkg_dir / "recortes.npy", np.zeros((1, 64, 64, 3), dtype=np.uint8))
    (pkg_dir / "recortes_metadata.csv").write_text(
        "crop_index,annotation_token,scene_token,label\n0,a1,s1,vehiculo\n",
        encoding="utf-8",
    )
    (pkg_dir / "particion_escenas.json").write_text(
        json.dumps({"train": ["s1"], "val": ["s2"], "test": ["s3"]}),
        encoding="utf-8",
    )
    (pkg_dir / "folds.json").write_text(
        json.dumps({"n_splits": 1, "seed": 42, "folds": [{"train": ["s1"], "val": ["s2"]}]}),
        encoding="utf-8",
    )
    write_manifest(pkg_dir)


def test_validate_data_package_missing_dir(tmp_path):
    assert agent.validate_data_package(str(tmp_path / "no-existe")) is False


def test_validate_data_package_valid(tmp_path):
    pkg = tmp_path / "nuscenes-mini-v1"
    _create_valid_package(pkg)
    assert agent.validate_data_package(str(pkg)) is True


def test_validate_data_package_missing_file(tmp_path):
    pkg = tmp_path / "nuscenes-mini-v1"
    _create_valid_package(pkg)
    (pkg / "objetos.csv").unlink()
    assert agent.validate_data_package(str(pkg)) is False


def test_validate_data_package_modified_file(tmp_path):
    pkg = tmp_path / "nuscenes-mini-v1"
    _create_valid_package(pkg)
    (pkg / "objetos.csv").write_text("alterado", encoding="utf-8")
    assert agent.validate_data_package(str(pkg)) is False


def test_validate_data_package_invalid_manifest(tmp_path):
    pkg = tmp_path / "nuscenes-mini-v1"
    _create_valid_package(pkg)
    (pkg / "manifest.json").write_text("{invalido", encoding="utf-8")
    assert agent.validate_data_package(str(pkg)) is False


def test_run_worker_blocks_registration_when_package_invalid(tmp_path, monkeypatch):
    """Si falla la validacion del paquete, no debe registrarse ni pedir trabajos."""
    called = {"register": 0, "pull": 0}

    class GuardStub:
        def __init__(self, _channel):
            pass

        def RegisterWorker(self, req, timeout=None):
            called["register"] += 1
            return pb.RegisterWorkerResponse(ok=True, heartbeat_interval_s=1)

        def PullJob(self, req, timeout=None):
            called["pull"] += 1
            return pb.PullJobResponse(has_job=False)

    monkeypatch.setattr(agent.pb_grpc, "CoordinatorStub", GuardStub)
    monkeypatch.setattr(agent.grpc, "insecure_channel", lambda addr: type("Ch", (), {"close": lambda self: None})())

    bad_dir = tmp_path / "bad-data"
    bad_dir.mkdir()

    agent.run_worker("localhost:50051", "w-test", data_dir=str(bad_dir))
    assert called["register"] == 0
    assert called["pull"] == 0


def test_system_metrics_sampler_returns_valid_range():
    sampler = agent.SystemMetricsSampler()
    cpu, mem = sampler.sample()
    assert isinstance(cpu, float)
    assert isinstance(mem, float)
    assert 0.0 <= cpu <= 100.0
    assert 0.0 <= mem <= 100.0


def test_heartbeat_loop_sends_ready_and_real_metrics():
    sent = []
    stop = threading.Event()
    ready = threading.Event()

    class Stub:
        def Heartbeat(self, req, timeout=None):
            sent.append(req)
            if len(sent) == 1:
                ready.set()
            elif len(sent) >= 2:
                stop.set()
            return pb.HeartbeatResponse(ack=True)

    class FixedSampler(agent.SystemMetricsSampler):
        def sample(self):
            return 37.5, 62.25

    agent._heartbeat_loop(
        stub=Stub(),
        worker_id="w-1",
        interval_s=0.01,
        ready_event=ready,
        stop_event=stop,
        running_jobs={"job-a"},
        jobs_lock=threading.Lock(),
        metrics_sampler=FixedSampler(),
    )

    assert len(sent) >= 2
    assert sent[0].ready is False
    assert sent[1].ready is True
    assert sent[0].cpu_percent == 37.5
    assert sent[0].mem_percent == 62.25
    assert list(sent[0].running_job_ids) == ["job-a"]
