
from collections import Counter

from shared.constants import (
    DEFAULT_SEED,
    MODEL_LINEAR,
    MODEL_MLP,
    MODEL_CNN,
)

from client.reference_set import reference_jobs


def test_reference_jobs_total():
    jobs = reference_jobs()
    assert len(jobs) == 34


def test_reference_jobs_by_model():
    jobs = reference_jobs()
    counts = Counter(job["model_type"] for job in jobs)

    assert counts[MODEL_LINEAR] == 8
    assert counts[MODEL_MLP] == 18
    assert counts[MODEL_CNN] == 8


def test_all_jobs_have_required_fields():
    for job in reference_jobs():
        assert set(job.keys()) == {"model_type", "config", "seed"}
        assert isinstance(job["config"], dict)
        assert job["seed"] == DEFAULT_SEED


def test_linear_configurations():
    jobs = [
        job for job in reference_jobs()
        if job["model_type"] == MODEL_LINEAR
    ]

    assert {job["config"]["model"] for job in jobs} == {
        "ridge", "lasso"
    }
    assert {job["config"]["alpha"] for job in jobs} == {
        0.01, 0.1, 1.0, 10.0
    }
    assert all(job["config"]["normalize"] is True for job in jobs)


def test_mlp_configurations():
    jobs = [
        job for job in reference_jobs()
        if job["model_type"] == MODEL_MLP
    ]

    assert {
        tuple(job["config"]["hidden_layers"])
        for job in jobs
    } == {
        (32,), (64, 32), (128, 64)
    }

    assert {
        job["config"]["learning_rate"] for job in jobs
    } == {0.01, 0.001, 0.0001}

    assert {
        job["config"]["epochs"] for job in jobs
    } == {20, 50}


def test_cnn_configurations():
    jobs = [
        job for job in reference_jobs()
        if job["model_type"] == MODEL_CNN
    ]

    assert {job["config"]["filters"] for job in jobs} == {8, 16}
    assert {
        job["config"]["learning_rate"] for job in jobs
    } == {0.0003, 0.001}
    assert {job["config"]["image_size"] for job in jobs} == {32, 64}
    assert {job["config"]["epochs"] for job in jobs} == {25}
    assert {job["config"]["batch_size"] for job in jobs} == {64}


def test_grids_generan_exactamente_los_trabajos_de_referencia():
    """El grid enviado al coordinador debe producir los mismos job_id
    que el baseline secuencial, o la comparación por job_id fallaría."""
    from coordinator.grid import generate_grid
    from shared.constants import DATASET_VERSION
    from shared.utils import compute_job_id
    from client.reference_set import reference_grids

    desde_grids = set()
    for grid in reference_grids():
        for config in generate_grid(grid["base_config"], grid["param_grid"]):
            desde_grids.add(compute_job_id(
                grid["model_type"], config, DATASET_VERSION, grid["seed"]))

    desde_trabajos = {
        compute_job_id(job["model_type"], job["config"],
                       DATASET_VERSION, job["seed"])
        for job in reference_jobs()
    }

    assert desde_grids == desde_trabajos
    assert len(desde_trabajos) == 34


def test_reference_jobs_are_reproducible():
    assert reference_jobs() == reference_jobs()
