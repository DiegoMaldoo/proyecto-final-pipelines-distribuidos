from types import SimpleNamespace

import pytest

from client import benchmark


def test_reduction_percent():
    assert benchmark.reduction_percent(100, 75) == 25.0


def test_reduction_percent_rejects_zero_baseline():
    with pytest.raises(ValueError):
        benchmark.reduction_percent(0, 50)


def test_reduction_percent_rejects_negative_distributed_time():
    with pytest.raises(ValueError):
        benchmark.reduction_percent(100, -1)


def test_compare_values_accepts_equal_metrics():
    reference = {
        "val_rmse": 0.25,
        "val_r2": 0.90,
        "confusion_matrix": [[10, 2], [1, 12]],
    }

    distributed = {
        "val_rmse": 0.25000001,
        "val_r2": 0.90,
        "confusion_matrix": [[10, 2], [1, 12]],
    }

    differences = benchmark._compare_values(reference, distributed)

    assert differences == []


def test_compare_values_detects_different_metrics():
    reference = {"val_rmse": 0.25}
    distributed = {"val_rmse": 0.30}

    differences = benchmark._compare_values(reference, distributed)

    assert len(differences) == 1
    assert differences[0]["metric"] == "metrics.val_rmse"


def test_compare_values_detects_different_confusion_matrix():
    reference = {"confusion_matrix": [[10, 2], [1, 12]]}
    distributed = {"confusion_matrix": [[9, 3], [1, 12]]}

    differences = benchmark._compare_values(reference, distributed)

    assert len(differences) == 2
    assert differences[0]["metric"] == "metrics.confusion_matrix[0][0]"
    assert differences[1]["metric"] == "metrics.confusion_matrix[0][1]"

def test_compare_values_detects_different_keys():
    reference = {"val_rmse": 0.25}
    distributed = {"val_accuracy": 0.90}

    differences = benchmark._compare_values(reference, distributed)

    assert differences[0]["reason"] == "different_keys"


def test_compare_results_matches_jobs():
    baseline_results = [
        {
            "job_id": "job-1",
            "model_type": "LINEAR",
            "metrics": {"val_rmse": 0.25},
        }
    ]

    distributed_results = [
        SimpleNamespace(
            job_id="job-1",
            metrics_json='{"val_rmse": 0.25}',
            worker_id="worker-1",
        )
    ]

    comparison = benchmark._compare_results(
        baseline_results,
        distributed_results,
    )

    assert comparison["total_jobs"] == 1
    assert comparison["matching_jobs"] == 1
    assert comparison["mismatching_jobs"] == 0
    assert comparison["within_tolerance"] is True


def test_compare_results_rejects_missing_jobs():
    baseline_results = [
        {
            "job_id": "job-1",
            "model_type": "LINEAR",
            "metrics": {"val_rmse": 0.25},
        }
    ]

    with pytest.raises(ValueError, match="conjuntos de trabajos"):
        benchmark._compare_results(baseline_results, [])


def test_run_benchmark_returns_summary(monkeypatch):
    baseline_results = [
        {
            "job_id": f"job-{i}",
            "model_type": "LINEAR",
            "metrics": {"val_rmse": 0.25},
        }
        for i in range(34)
    ]

    distributed_results = [
        SimpleNamespace(
            job_id=f"job-{i}",
            metrics_json='{"val_rmse": 0.25}',
            worker_id="worker-1",
        )
        for i in range(34)
    ]

    def fake_baseline():
        return {
            "completed_jobs": 34,
            "elapsed_seconds": 100.0,
            "run_id": "baseline-test",
            "results": baseline_results,
        }

    def fake_distributed(addr, nodes):
        return {
            "nodes": nodes,
            "elapsed_seconds": 75.0,
            "grid_ids": ["grid-1", "grid-2", "grid-3"],
            "total_jobs": 34,
            "workers": ["worker-1"],
            "worker_count": 1,
            "results": distributed_results,
        }

    monkeypatch.setattr(benchmark, "run_baseline", fake_baseline)
    monkeypatch.setattr(benchmark, "_run_distributed", fake_distributed)

    result = benchmark.run_benchmark(
        addr="localhost:50051",
        nodes=1,
        repeats=2,
    )

    assert result["repeats"] == 2
    assert result["average_baseline_seconds"] == 100.0
    assert result["average_distributed_seconds"] == 75.0
    assert result["average_reduction_percent"] == 25.0
    assert result["all_metrics_within_tolerance"] is True
    assert len(result["repetitions"]) == 2


def test_run_benchmark_rejects_invalid_nodes():
    with pytest.raises(ValueError, match="nodes debe ser"):
        benchmark.run_benchmark("localhost:50051", nodes=3)


def test_run_benchmark_rejects_invalid_repeats():
    with pytest.raises(ValueError, match="repeats debe ser"):
        benchmark.run_benchmark("localhost:50051", nodes=1, repeats=0)