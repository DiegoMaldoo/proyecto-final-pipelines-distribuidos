import json
import os

from shared import constants
from shared.utils import atomic_write_json, compute_job_id


def test_job_id_es_determinista_sin_importar_orden_de_claves():
    a = compute_job_id("linear", {"alpha": 1, "normalize": True}, "v1", 42)
    b = compute_job_id("LINEAR", {"normalize": True, "alpha": 1}, "v1", 42)
    assert a == b and len(a) == 64


def test_job_id_cambia_si_cambia_algo():
    base = compute_job_id("MLP", {"lr": 0.01}, "v1", 42)
    assert base != compute_job_id("MLP", {"lr": 0.1}, "v1", 42)
    assert base != compute_job_id("MLP", {"lr": 0.01}, "v1", 7)


def test_escritura_atomica(tmp_path):
    p = tmp_path / "sub" / "m.json"
    atomic_write_json(str(p), {"rmse": 1.5})
    assert json.loads(p.read_text())["rmse"] == 1.5
    assert [f for f in os.listdir(p.parent) if f.startswith(".tmp_")] == []


def test_contrato_grpc_importa():
    from proto import training_service_pb2 as pb
    spec = pb.JobSpec(model_type=pb.LINEAR, config_json="{}", seed=1)
    assert spec.model_type == pb.LINEAR


def test_rutas_de_datos_apuntan_al_paquete_versionado():
    base = f"data/{constants.DATASET_VERSION}"
    assert constants.DATASET_DIR == base
    for ruta in (constants.OBJECTS_CSV, constants.CROPS_NPY, constants.CROP_METADATA_CSV,
                 constants.SPLIT_JSON, constants.FOLDS_JSON, constants.MANIFEST_JSON):
        assert ruta.startswith(base + "/")


def test_best_metric_cubre_todos_los_modelos():
    assert set(constants.BEST_METRIC) == set(constants.SUPPORTED_MODELS)
    for nombre, maximizar in constants.BEST_METRIC.values():
        assert nombre.startswith("val_") and isinstance(maximizar, bool)
