"""Pruebas de Linear y MLP (Diego L) con datos sinteticos: no necesitan los datos reales."""
import json

import numpy as np
import pandas as pd
import pytest

from pipelines.base import get_pipeline
from shared.utils import compute_job_id


@pytest.fixture
def cfg_paths(tmp_path):
    """CSV sintetico con las columnas de la spec + particion por escena."""
    rng = np.random.default_rng(0)
    n = 600
    scenes = [f"scene_{i}" for i in range(10)]
    df = pd.DataFrame({
        "annotation_token": [f"ann_{i}" for i in range(n)],      # único por fila
        "sample_token": [f"sample_{i % 50}" for i in range(n)],
        "scene_token": rng.choice(scenes, n),
        "category": rng.choice(["vehicle.car", "human.pedestrian.adult", "movable_object.barrier"], n),
        "width": rng.uniform(0.5, 3, n), "length": rng.uniform(0.5, 6, n),
        "height": rng.uniform(0.5, 3, n), "distance": rng.uniform(2, 60, n),
        "visibility_level": rng.integers(1, 5, n).astype(float),
        "num_radar_pts": rng.integers(0, 20, n),
        "velocity": rng.uniform(0, 15, n),
    })
    df["num_lidar_pts"] = (300 / df["distance"] * df["width"] * df["height"]
                           + 5 * df["visibility_level"] + rng.normal(0, 2, n))
    df.loc[3, "width"] = np.nan  # un hueco, para probar el relleno
    csv, split = tmp_path / "objetos.csv", tmp_path / "split.json"
    df.to_csv(csv, index=False)
    split.write_text(json.dumps({"train": scenes[:6], "val": scenes[6:8], "test": scenes[8:]}))
    return {"objects_csv": str(csv), "split_json": str(split),
            "results_dir": str(tmp_path / "results"), "checkpoints_dir": str(tmp_path / "ckpt")}


def make(model_type, config, cfg_paths, seed=42):
    job_id = compute_job_id(model_type, config, "test", seed)
    return get_pipeline(model_type)({**config, **cfg_paths}, seed, job_id)


def test_fabrica():
    assert get_pipeline("linear").__name__ == "LinearPipeline"
    assert get_pipeline("MLP").__name__ == "MLPPipeline"
    with pytest.raises(ValueError):
        get_pipeline("XYZ")


@pytest.mark.parametrize("kind", ["ridge", "lasso"])
def test_linear_devuelve_contrato(kind, cfg_paths):
    out = make("LINEAR", {"model": kind, "alpha": 0.1, "normalize": True}, cfg_paths).run()
    assert set(out) == {"metrics", "model_path", "train_seconds"}
    assert set(out["metrics"]) == {"val_rmse", "val_r2", "test_rmse", "test_r2"}
    assert out["metrics"]["test_r2"] > 0.2   # aprende algo con datos que si tienen senal


def test_linear_reproducible(cfg_paths):
    cfg = {"model": "lasso", "alpha": 0.1, "normalize": False}
    a = make("LINEAR", cfg, cfg_paths).run()["metrics"]
    b = make("LINEAR", cfg, cfg_paths).run()["metrics"]
    assert a == b


def test_mlp_progreso_y_checkpoints(cfg_paths):
    cfg = {"hidden_layers": [16, 8], "learning_rate": 0.01, "epochs": 5}
    calls = []
    p = make("MLP", cfg, cfg_paths)
    out = p.run(on_progress=lambda e, t, l: calls.append((e, t, l)))
    assert [(e, t) for e, t, _ in calls] == [(i, 5) for i in range(1, 6)]
    assert calls[-1][2] < calls[0][2]            # la perdida baja
    assert set(out["metrics"]) == {"val_rmse", "val_r2", "test_rmse", "test_r2"}
    import os
    assert os.path.exists(os.path.join(p.checkpoint_dir, "ckpt.pt"))


def test_mlp_reproducible(cfg_paths):
    cfg = {"hidden_layers": 16, "learning_rate": 0.01, "epochs": 4}
    a = make("MLP", cfg, cfg_paths).run()["metrics"]
    b = make("MLP", cfg, cfg_paths).run()["metrics"]
    assert a == b


def test_mlp_reanudar_da_lo_mismo(cfg_paths):
    """Simula una caida a la mitad: reanudar debe igualar al entrenamiento completo."""
    import os
    full_cfg = {"hidden_layers": [16], "learning_rate": 0.01, "epochs": 6}
    completo = make("MLP", full_cfg, cfg_paths).run()["metrics"]

    # 'Caida': entrena solo 3 epocas con el mismo job_id (mismo ckpt), luego reanuda a 6.
    p = make("MLP", full_cfg, cfg_paths)
    p.config = {**p.config, "epochs": 3}
    p.run()
    ckpt = os.path.join(p.checkpoint_dir, "ckpt.pt")
    p.config = {**p.config, "epochs": 6}
    seen = []
    reanudado = p.run(on_progress=lambda e, t, l: seen.append(e), resume_checkpoint=ckpt)["metrics"]
    assert seen == [4, 5, 6]                     # no repitio las epocas 1-3
    assert reanudado == completo

def test_variables_de_entrada_no_incluyen_identificadores(cfg_paths):
    p = make("LINEAR", {"model": "ridge", "alpha": 1.0}, cfg_paths)
    nombres = p.load_tabular_data().feature_names
    assert not any("token" in nombre for nombre in nombres)
    assert "num_radar_pts" not in nombres
    assert "velocity" not in nombres
    assert len(nombres) < 20      # con tokens como dummies serian ~600