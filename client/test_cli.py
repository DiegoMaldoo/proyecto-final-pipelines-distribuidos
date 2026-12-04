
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