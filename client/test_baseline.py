
from client.baseline import run_baseline


def test_baseline_executes_all_jobs(monkeypatch):
    executed_jobs = []

    class FakePipeline:
        def __init__(self, config, seed, job_id):
            self.config = config
            self.seed = seed
            self.job_id = job_id

        def run(self):
            executed_jobs.append(self.job_id)

            return {
                "metrics": {"val_rmse": 1.5},
                "model_path": "fake/model.pkl",
                "train_seconds": 0.25,
            }

    monkeypatch.setattr(
        "client.baseline.get_pipeline",
        lambda model_type: FakePipeline,
    )

    result = run_baseline()

    assert result["nodes"] == 1
    assert result["total_jobs"] == 34
    assert result["completed_jobs"] == 34
    assert len(result["results"]) == 34
    assert len(executed_jobs) == 34


def test_baseline_returns_timing_information(monkeypatch):
    class FakePipeline:
        def __init__(self, config, seed, job_id):
            pass

        def run(self):
            return {
                "metrics": {"val_rmse": 1.5},
                "model_path": "fake/model.pkl",
                "train_seconds": 0.25,
            }

    monkeypatch.setattr(
        "client.baseline.get_pipeline",
        lambda model_type: FakePipeline,
    )

    result = run_baseline(jobs=[
        {
            "model_type": "LINEAR",
            "config": {
                "model": "ridge",
                "alpha": 1.0,
                "normalize": True,
            },
            "seed": 42,
        }
    ])

    assert result["elapsed_seconds"] >= 0
    assert result["results"][0]["elapsed_seconds"] >= 0
    assert result["results"][0]["train_seconds"] == 0.25
    assert result["results"][0]["metrics"]["val_rmse"] == 1.5
