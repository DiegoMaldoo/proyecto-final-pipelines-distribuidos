"""Pruebas unitarias para worker.executor (BulkheadPool y execute_job en proceso hijo)."""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

from proto import training_service_pb2 as pb
import queue

from worker import executor
from worker.executor import BulkheadPool, execute_job


# ---------------------------------------------------------------------------
# BulkheadPool
# ---------------------------------------------------------------------------

def test_bulkhead_respects_capacity_and_releases():
    pool = BulkheadPool({"LINEAR": 2, "MLP": 1, "CNN": 1})

    assert pool.acquire("LINEAR") is True
    assert pool.acquire("LINEAR") is True
    assert pool.acquire("LINEAR") is False
    assert pool.active_count("LINEAR") == 2
    assert "LINEAR" not in pool.available_models()
    assert set(pool.available_models()) == {"MLP", "CNN"}

    pool.release("LINEAR")
    assert pool.active_count("LINEAR") == 1
    assert "LINEAR" in pool.available_models()

    # Release extra no vuelve negativo el contador
    pool.release("LINEAR")
    pool.release("LINEAR")
    assert pool.active_count("LINEAR") == 0


def test_bulkhead_unknown_model_rejected():
    pool = BulkheadPool({"LINEAR": 1})
    assert pool.acquire("CNN") is False
    assert pool.active_count("CNN") == 0


def test_bulkhead_thread_safety():
    pool = BulkheadPool({"MLP": 2})
    max_seen = 0
    current = 0
    lock = threading.Lock()

    def worker():
        nonlocal max_seen, current
        if not pool.acquire("MLP"):
            return
        try:
            with lock:
                current += 1
                max_seen = max(max_seen, current)
            time.sleep(0.02)
        finally:
            with lock:
                current -= 1
            pool.release("MLP")

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert max_seen <= 2
    assert pool.active_count("MLP") == 0


# ---------------------------------------------------------------------------
# Helpers importables para spawn de execute_job
# ---------------------------------------------------------------------------

def _write_fake_pipeline_module(tmp_path: Path, module_name: str, code: str) -> str:
    pkg_dir = tmp_path / "fake_pipelines_pkg"
    pkg_dir.mkdir(exist_ok=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / f"{module_name}.py").write_text(code, encoding="utf-8")
    return str(tmp_path)


def _make_assignment(
    job_id: str,
    model_type: int = pb.LINEAR,
    config: dict | None = None,
    timeout_s: int = 10,
    seed: int = 42,
) -> pb.JobAssignment:
    return pb.JobAssignment(
        job_id=job_id,
        spec=pb.JobSpec(
            model_type=model_type,
            config_json=json.dumps(config or {}),
            dataset_version="nuscenes-mini-v1",
            seed=seed,
        ),
        timeout_s=timeout_s,
        attempt=1,
    )


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def test_execute_job_real_linear_pipeline_and_progress(tmp_path):
    """Ejecuta LinearPipeline real en proceso hijo y valida metrics.json + model.pkl."""
    import pandas as pd

    csv_path = tmp_path / "objetos.csv"
    split_path = tmp_path / "particion.json"
    results_dir = tmp_path / "results"
    ckpts_dir = tmp_path / "checkpoints"

    rows = []
    for scene, n in (("s1", 6), ("s2", 4), ("s3", 4)):
        for i in range(n):
            rows.append({
                "scene_token": scene,
                "width": 1.5 + i * 0.1,
                "length": 4.0 + i * 0.2,
                "height": 1.6,
                "distance": 10.0 + i,
                "category": "vehicle.car" if i % 2 == 0 else "human.pedestrian.adult",
                "visibility_level": 3,
                "num_lidar_pts": 50.0 + i * 3.0,
            })
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    split_path.write_text(
        json.dumps({"train": ["s1"], "val": ["s2"], "test": ["s3"]}),
        encoding="utf-8",
    )

    assignment = _make_assignment(
        job_id="job-linear-test",
        model_type=pb.LINEAR,
        config={
            "model": "ridge",
            "alpha": 1.0,
            "objects_csv": str(csv_path),
            "split_json": str(split_path),
            "results_dir": str(results_dir),
            "checkpoints_dir": str(ckpts_dir),
        },
        timeout_s=30,
    )

    progress_events = []
    out = execute_job(
        assignment,
        on_progress=lambda e, tot, loss: progress_events.append((e, tot, loss)),
        results_dir=str(results_dir),
        checkpoints_dir=str(ckpts_dir),
    )

    assert "val_rmse" in out["metrics"]
    assert os.path.isfile(out["model_path"])
    assert os.path.isfile(results_dir / "job-linear-test" / "metrics.json")
    assert out["train_seconds"] >= 0.0


def test_execute_job_timeout_terminates_child_process(tmp_path, monkeypatch):
    """Verifica que el timeout corta de verdad el proceso hijo y no lo deja corriendo."""
    pid_file = tmp_path / "child.pid"
    done_file = tmp_path / "should_not_exist.txt"

    # Escribimos un sitecustomize temporal para registrar el pipeline lento en el proceso hijo spawn
    site_dir = tmp_path / "site_inject"
    site_dir.mkdir()
    (site_dir / "sitecustomize.py").write_text(
        f"""
import os, time
from pathlib import Path
from pipelines import base as pipelines_base

class SlowPipeline:
    def __init__(self, config, seed, job_id):
        self.config = config
    def run(self, on_progress=None, resume_checkpoint=None):
        Path({str(pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")
        time.sleep(20.0)
        Path({str(done_file)!r}).write_text("finished", encoding="utf-8")
        return {{"metrics": {{}}, "model_path": ""}}

pipelines_base._REGISTRY["LINEAR"] = ("sitecustomize", "SlowPipeline")
""",
        encoding="utf-8",
    )

    old_pp = os.environ.get("PYTHONPATH", "")
    repo_root = str(Path(__file__).resolve().parents[1])
    new_pp = os.pathsep.join(p for p in [str(site_dir), repo_root, old_pp] if p)
    monkeypatch.setenv("PYTHONPATH", new_pp)

    assignment = _make_assignment(
        job_id="job-timeout-kill",
        model_type=pb.LINEAR,
        config={},
        timeout_s=1,
    )

    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        execute_job(
            assignment,
            results_dir=str(tmp_path / "results"),
            checkpoints_dir=str(tmp_path / "checkpoints"),
        )
    elapsed = time.monotonic() - t0

    assert elapsed < 5.0
    assert pid_file.is_file()
    child_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert child_pid != os.getpid()
    # Confirmamos que el proceso hijo fue terminado realmente
    assert _is_pid_alive(child_pid) is False
    assert not done_file.exists()


# ---------------------------------------------------------------------------
# Elección del checkpoint al reintentar (también en LAN)
# ---------------------------------------------------------------------------

def _con_checkpoint_local(tmp_path, job_id):
    carpeta = tmp_path / "checkpoints" / job_id
    carpeta.mkdir(parents=True)
    ruta = carpeta / "ckpt.pt"
    ruta.write_bytes(b"x")
    return str(ruta)


def _asignacion(job_id, attempt, resume=""):
    a = _make_assignment(job_id)
    a.attempt = attempt
    a.resume_checkpoint = resume
    return a


def test_checkpoint_del_coordinador_se_usa_si_existe_en_este_nodo(tmp_path):
    ruta = _con_checkpoint_local(tmp_path, "j1")
    a = _asignacion("j1", attempt=2, resume=ruta)

    assert executor._elegir_checkpoint(a, str(tmp_path / "checkpoints")) == ruta


def test_checkpoint_local_se_usa_en_un_reintento_sin_ruta_del_coordinador(tmp_path):
    ruta = _con_checkpoint_local(tmp_path, "j1")
    a = _asignacion("j1", attempt=2)

    assert executor._elegir_checkpoint(a, str(tmp_path / "checkpoints")) == ruta


def test_checkpoint_local_se_usa_si_la_ruta_del_coordinador_no_existe_aqui(tmp_path):
    ruta = _con_checkpoint_local(tmp_path, "j1")
    a = _asignacion("j1", attempt=2, resume="/disco/del/coordinador/ckpt.pt")

    assert executor._elegir_checkpoint(a, str(tmp_path / "checkpoints")) == ruta


def test_el_primer_intento_nunca_reanuda(tmp_path):
    _con_checkpoint_local(tmp_path, "j1")
    a = _asignacion("j1", attempt=1)

    assert executor._elegir_checkpoint(a, str(tmp_path / "checkpoints")) is None


def test_reintento_sin_checkpoint_empieza_de_cero(tmp_path):
    a = _asignacion("j1", attempt=3)

    assert executor._elegir_checkpoint(a, str(tmp_path / "checkpoints")) is None


class _PipelineConCheckpointIncompatible:
    llamadas = []

    def __init__(self, config, seed, job_id):
        pass

    def run(self, on_progress=None, resume_checkpoint=None):
        _PipelineConCheckpointIncompatible.llamadas.append(resume_checkpoint)
        if resume_checkpoint:
            raise ValueError("El checkpoint no corresponde a esta configuracion")
        return {"metrics": {"val_rmse": 1.0}, "model_path": ""}


def test_checkpoint_incompatible_reinicia_desde_cero(monkeypatch):
    _PipelineConCheckpointIncompatible.llamadas = []
    monkeypatch.setattr(executor.pipelines_base, "get_pipeline",
                        lambda tipo: _PipelineConCheckpointIncompatible)
    cola = queue.Queue()

    executor._run_pipeline_process("MLP", {}, 42, "j1", "viejo/ckpt.pt", cola)

    assert _PipelineConCheckpointIncompatible.llamadas == ["viejo/ckpt.pt", None]
    assert cola.get_nowait()[0] == "result"


def test_error_de_configuracion_sin_checkpoint_se_reporta(monkeypatch):
    class Falla:
        def __init__(self, config, seed, job_id):
            pass

        def run(self, on_progress=None, resume_checkpoint=None):
            raise ValueError("alpha invalido")

    monkeypatch.setattr(executor.pipelines_base, "get_pipeline", lambda tipo: Falla)
    cola = queue.Queue()

    executor._run_pipeline_process("LINEAR", {}, 42, "j1", None, cola)

    tipo, mensaje = cola.get_nowait()
    assert tipo == "error"
    assert "alpha invalido" in mensaje
