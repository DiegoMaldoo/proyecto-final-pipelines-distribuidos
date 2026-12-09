
import json
from types import SimpleNamespace

from google.protobuf.struct_pb2 import Struct
from proto import training_service_pb2 as pb

from client import cli


def test_build_parser_submit():
    parser = cli.build_parser()

    args = parser.parse_args([
        "submit",
        "--model", "LINEAR",
        "--config", '{"model": "ridge", "alpha": 0.1}',
    ])

    assert args.command == "submit"
    assert args.model == "LINEAR"
    assert args.config["model"] == "ridge"
    assert args.seed == 42


def test_build_parser_grid():
    parser = cli.build_parser()

    args = parser.parse_args([
        "grid",
        "--model", "MLP",
        "--base-config", '{"epochs": 20}',
        "--param-grid", '{"learning_rate": [0.01, 0.001]}',
    ])

    assert args.command == "grid"
    assert args.model == "MLP"
    assert args.base_config["epochs"] == 20
    assert args.param_grid["learning_rate"] == [0.01, 0.001]


def test_build_parser_status():
    parser = cli.build_parser()
    args = parser.parse_args(["status", "job-123"])

    assert args.command == "status"
    assert args.job_id == "job-123"


def test_build_parser_result():
    parser = cli.build_parser()
    args = parser.parse_args(["result", "job-123"])

    assert args.command == "result"
    assert args.job_id == "job-123"


def test_build_parser_list():
    parser = cli.build_parser()
    args = parser.parse_args(["list"])

    assert args.command == "list"


def test_submit_command(monkeypatch, capsys):
    def fake_submit_job(**kwargs):
        assert kwargs["model_type"] == "LINEAR"
        return "job-123", False

    monkeypatch.setattr(cli, "submit_job", fake_submit_job)

    args = cli.build_parser().parse_args([
        "submit",
        "--model", "LINEAR",
        "--config", '{"model": "ridge"}',
    ])

    assert cli.execute_command(args) == 0

    output = json.loads(capsys.readouterr().out)

    assert output["job_id"] == "job-123"
    assert output["already_existed"] is False


def test_grid_command(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "submit_grid",
        lambda **kwargs: "grid-123",
    )

    args = cli.build_parser().parse_args([
        "grid",
        "--model", "MLP",
        "--base-config", '{"epochs": 20}',
        "--param-grid", '{"learning_rate": [0.01]}',
    ])

    assert cli.execute_command(args) == 0

    output = json.loads(capsys.readouterr().out)

    assert output["grid_id"] == "grid-123"


def test_status_command(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "get_job_status",
        lambda addr, job_id: pb.JobStatus(
            job_id=job_id,
            state=pb.JobState.Value("DONE"),
        ),
    )

    args = cli.build_parser().parse_args([
        "status", "job-123",
    ])

    assert cli.execute_command(args) == 0

    output = json.loads(capsys.readouterr().out)

    assert output["job_id"] == "job-123"
    assert output["state"] == "DONE"


def test_result_command(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "get_result",
        lambda addr, job_id: pb.JobResult(
            job_id=job_id,
            state=pb.JobState.Value("DONE"),
            model_path="results/model.pkl",
        ),
    )

    args = cli.build_parser().parse_args([
        "result", "job-123",
    ])

    assert cli.execute_command(args) == 0

    output = json.loads(capsys.readouterr().out)

    assert output["job_id"] == "job-123"
    assert output["model_path"] == "results/model.pkl"


def test_list_command(monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "list_jobs",
        lambda addr: [
            pb.JobStatus(
                job_id="job-1",
                state=pb.JobState.Value("DONE"),
            ),
            pb.JobStatus(
                job_id="job-2",
                state=pb.JobState.Value("RUNNING"),
            ),
        ],
    )

    args = cli.build_parser().parse_args(["list"])

    assert cli.execute_command(args) == 0

    output = json.loads(capsys.readouterr().out)

    assert len(output) == 2
    assert output[0]["job_id"] == "job-1"
    assert output[1]["job_id"] == "job-2"

# ---------------------------------------------------------------
# Subcomando benchmark
# ---------------------------------------------------------------

import grpc
import pytest


def test_build_parser_benchmark_valores_por_defecto():
    args = cli.build_parser().parse_args(["benchmark", "--nodes", "2"])

    assert args.command == "benchmark"
    assert args.nodes == 2
    assert args.repeats == 3
    assert args.reset_cmd is None
    assert args.output is None
    assert args.baseline_file is None


def test_build_parser_benchmark_rechaza_nodos_invalidos():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["benchmark", "--nodes", "3"])


def test_main_benchmark_guarda_el_resumen(monkeypatch, tmp_path):
    recibido = {}

    def benchmark_falso(addr, nodes, repeats, reset_hook, baseline_file):
        recibido.update(addr=addr, nodes=nodes, repeats=repeats,
                        reset_hook=reset_hook, baseline_file=baseline_file)
        return {"nodes": nodes, "repeats": repeats,
                "average_baseline_seconds": 100.0,
                "average_distributed_seconds": 50.0,
                "average_reduction_percent": 50.0,
                "std_reduction_percent": 0.0,
                "all_metrics_within_tolerance": True,
                "repetitions": [{"detalle": "x"}]}

    monkeypatch.setattr(cli, "run_benchmark", benchmark_falso)
    salida = tmp_path / "carpeta" / "bench.json"

    codigo = cli.main(["--addr", "h:1", "benchmark", "--nodes", "2",
                       "--repeats", "1", "--output", str(salida),
                       "--baseline-file", "base.json"])

    assert codigo == 0
    assert recibido["addr"] == "h:1"
    assert recibido["nodes"] == 2
    assert recibido["reset_hook"] is None
    assert recibido["baseline_file"] == "base.json"
    assert json.loads(salida.read_text())["repetitions"] == [{"detalle": "x"}]


def test_make_reset_hook_sin_comando_devuelve_none():
    assert cli._make_reset_hook(None, "h:1") is None


def test_reset_hook_ejecuta_el_comando_y_espera_coordinador_limpio(monkeypatch):
    ejecutados = []
    intentos = {"n": 0}

    class ErrorRpc(grpc.RpcError):
        pass

    def list_jobs_falso(addr):
        intentos["n"] += 1
        if intentos["n"] == 1:
            raise ErrorRpc()
        return []

    monkeypatch.setattr(cli.subprocess, "run",
                        lambda cmd, **kw: ejecutados.append(cmd))
    monkeypatch.setattr(cli, "list_jobs", list_jobs_falso)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    hook = cli._make_reset_hook("echo reset", "h:1")
    hook()

    assert ejecutados == ["echo reset"]
    assert intentos["n"] == 2


def test_reset_hook_falla_si_el_coordinador_conserva_trabajos(monkeypatch):
    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: None)
    monkeypatch.setattr(cli, "list_jobs", lambda addr: [object()])
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    with pytest.raises(RuntimeError, match="limpio"):
        cli._make_reset_hook("echo reset", "h:1")()


def test_reset_hook_falla_si_el_coordinador_no_vuelve(monkeypatch):
    class ErrorRpc(grpc.RpcError):
        pass

    def siempre_caido(addr):
        raise ErrorRpc()

    monkeypatch.setattr(cli.subprocess, "run", lambda cmd, **kw: None)
    monkeypatch.setattr(cli, "list_jobs", siempre_caido)
    monkeypatch.setattr(cli.time, "sleep", lambda s: None)

    with pytest.raises(RuntimeError, match="no respondió"):
        cli._make_reset_hook("echo reset", "h:1", timeout_s=4, poll_s=2)()


# ---------------------------------------------------------------
# Subcomando baseline
# ---------------------------------------------------------------

def test_build_parser_baseline_requiere_output():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["baseline"])

    args = cli.build_parser().parse_args(["baseline", "--output", "b.json"])
    assert args.command == "baseline"
    assert args.repeats == 3
    assert args.output == "b.json"


def test_main_baseline_mide_las_repeticiones_y_las_guarda(monkeypatch, capsys):
    llamadas = []

    def obtener_falso(indice, archivo):
        llamadas.append((indice, archivo))
        return {"elapsed_seconds": 100.0 + indice, "completed_jobs": 34}

    monkeypatch.setattr(cli, "obtener_baseline", obtener_falso)

    codigo = cli.main(["baseline", "--repeats", "2", "--output", "b.json"])

    assert codigo == 0
    assert llamadas == [(0, "b.json"), (1, "b.json")]
    salida = json.loads(capsys.readouterr().out)
    assert salida["repeats"] == 2
    assert salida["elapsed_seconds"] == [100.0, 101.0]
    assert salida["average_seconds"] == 100.5
