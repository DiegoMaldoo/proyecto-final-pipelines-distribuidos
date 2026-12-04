
from unittest.mock import Mock

import pytest

from proto import training_service_pb2 as pb

from client import api


def test_model_type_conversion():
    assert api._model_type_to_enum("LINEAR") == pb.LINEAR
    assert api._model_type_to_enum("mlp") == pb.MLP
    assert api._model_type_to_enum("CNN") == pb.CNN


def test_invalid_model_type():
    with pytest.raises(ValueError):
        api._model_type_to_enum("RANDOM_FOREST")


def test_submit_job(monkeypatch):
    response = Mock()
    response.job_id = "abc123"
    response.already_existed = True

    captured = {}

    def fake_rpc(addr, method_name, request, timeout=30.0):
        captured["addr"] = addr
        captured["method"] = method_name
        captured["request"] = request
        return response

    monkeypatch.setattr(api, "_rpc", fake_rpc)

    job_id, existed = api.submit_job(
        "localhost:50051",
        "LINEAR",
        {"model": "ridge", "alpha": 1.0},
        seed=42,
    )

    assert job_id == "abc123"
    assert existed is True
    assert captured["method"] == "SubmitJob"
    assert captured["request"].spec.model_type == pb.LINEAR
    assert captured["request"].spec.seed == 42


def test_submit_grid(monkeypatch):
    response = Mock()
    response.grid_id = "grid123"

    captured = {}

    def fake_rpc(addr, method_name, request, timeout=30.0):
        captured["method"] = method_name
        captured["request"] = request
        return response

    monkeypatch.setattr(api, "_rpc", fake_rpc)

    grid_id = api.submit_grid(
        "localhost:50051",
        "MLP",
        {"batch_size": 64},
        {"learning_rate": [0.01, 0.001]},
    )

    assert grid_id == "grid123"
    assert captured["method"] == "SubmitGridSearch"
    assert captured["request"].model_type == pb.MLP


def test_get_job_status(monkeypatch):
    response = Mock()

    captured = {}

    def fake_rpc(addr, method_name, request, timeout=30.0):
        captured["method"] = method_name
        captured["request"] = request
        return response

    monkeypatch.setattr(api, "_rpc", fake_rpc)

    result = api.get_job_status("localhost:50051", "job123")

    assert result is response
    assert captured["method"] == "GetJobStatus"
    assert captured["request"].job_id == "job123"


def test_get_result(monkeypatch):
    response = Mock()

    monkeypatch.setattr(
        api,
        "_rpc",
        lambda *args, **kwargs: response,
    )

    result = api.get_result("localhost:50051", "job123")

    assert result is response


def test_get_grid_result(monkeypatch):
    response = Mock()

    monkeypatch.setattr(
        api,
        "_rpc",
        lambda *args, **kwargs: response,
    )

    result = api.get_grid_result("localhost:50051", "grid123")

    assert result is response


def test_list_jobs(monkeypatch):
    response = Mock()
    response.jobs = ["job1", "job2"]

    monkeypatch.setattr(
        api,
        "_rpc",
        lambda *args, **kwargs: response,
    )

    assert api.list_jobs("localhost:50051") == ["job1", "job2"]


def test_submit_job_rejects_non_dict_config():
    with pytest.raises(ValueError):
        api.submit_job(
            "localhost:50051",
            "LINEAR",
            "not a dictionary",
        )


def test_submit_grid_rejects_empty_grid():
    with pytest.raises(ValueError):
        api.submit_grid(
            "localhost:50051",
            "MLP",
            {},
            {},
        )

