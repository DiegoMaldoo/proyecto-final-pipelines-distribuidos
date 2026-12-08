"""Pruebas del pipeline CNN (Isaac) con datos sinteticos diminutos.

No necesitan los datos reales: el fixture crea en tmp_path 60 recortes de 16x16,
su CSV de metadatos y una particion por escena.
"""
import json
import os

import numpy as np
import pandas as pd
import pytest

from pipelines.base import get_pipeline
from shared.constants import CNN_CLASSES
from shared.utils import compute_job_id

CLAVES_METRICAS = {
    "val_accuracy", "val_balanced_accuracy", "val_confusion_matrix",
    "test_accuracy", "test_balanced_accuracy", "test_confusion_matrix",
}
CONFIG_BASE = {"filters": 4, "learning_rate": 0.01, "epochs": 3, "batch_size": 16}


@pytest.fixture
def rutas(tmp_path):
    """60 recortes 16x16 en 6 escenas (10 por escena, las 3 clases en cada una)."""
    rng = np.random.default_rng(0)
    n, lado = 60, 16
    etiquetas = [CNN_CLASSES[i % 3] for i in range(n)]
    imagenes = rng.integers(0, 80, size=(n, lado, lado, 3), dtype=np.uint8)
    for i in range(n):
        # cada clase tiene un canal de color dominante: hay algo que aprender
        imagenes[i, :, :, i % 3] += 120
    escenas = [f"escena_{i // 10}" for i in range(n)]
    df = pd.DataFrame({
        "crop_index": range(n),
        "annotation_token": [f"ann_{i}" for i in range(n)],
        "sample_token": [f"sample_{i}" for i in range(n)],
        "scene_token": escenas,
        "label": etiquetas,
    })
    npy, csv, split = tmp_path / "recortes.npy", tmp_path / "meta.csv", tmp_path / "split.json"
    np.save(npy, imagenes)
    df.to_csv(csv, index=False)
    split.write_text(json.dumps({
        "train": ["escena_0", "escena_1", "escena_2", "escena_3"],
        "val": ["escena_4"], "test": ["escena_5"],
    }))
    return {"crops_npy": str(npy), "crops_csv": str(csv), "split_json": str(split),
            "results_dir": str(tmp_path / "results"), "checkpoints_dir": str(tmp_path / "ckpt")}


def crear(config, rutas, seed=42):
    job_id = compute_job_id("CNN", config, "test", seed)
    return get_pipeline("CNN")({**config, **rutas}, seed, job_id)


# ------------------------------------------------------------------ contrato
def test_resultado_trae_metrics_model_path_y_train_seconds(rutas):
    salida = crear(CONFIG_BASE, rutas).run()
    assert set(salida) == {"metrics", "model_path", "train_seconds"}
    assert os.path.exists(salida["model_path"])
    assert salida["model_path"].endswith("model.pt")
    assert salida["train_seconds"] >= 0


def test_metricas_completas_y_matrices_3x3(rutas):
    p = crear(CONFIG_BASE, rutas)
    metricas = p.run()["metrics"]
    assert set(metricas) == CLAVES_METRICAS
    for clave in ("val_confusion_matrix", "test_confusion_matrix"):
        m = metricas[clave]
        assert len(m) == 3 and all(len(fila) == 3 for fila in m)
        assert sum(sum(fila) for fila in m) == 10   # 10 recortes por escena
    assert os.path.exists(os.path.join(p.results_dir, "metrics.json"))


def test_metricas_son_serializables_a_json(rutas):
    metricas = crear(CONFIG_BASE, rutas).run()["metrics"]
    assert json.loads(json.dumps(metricas)) == metricas
    assert type(metricas["val_balanced_accuracy"]) is float
    assert type(metricas["val_confusion_matrix"][0][0]) is int


def test_aprende_algo_con_datos_que_tienen_senal(rutas):
    metricas = crear({**CONFIG_BASE, "epochs": 15}, rutas).run()["metrics"]
    assert metricas["val_balanced_accuracy"] > 0.5   # azar serian 0.33


# ----------------------------------------------------------- reproducibilidad
def test_misma_semilla_mismas_metricas(rutas):
    a = crear(CONFIG_BASE, rutas, seed=7).run()["metrics"]
    b = crear(CONFIG_BASE, rutas, seed=7).run()["metrics"]
    assert a == b


def test_semilla_distinta_cambia_el_entrenamiento(rutas):
    perdidas = {}
    for semilla in (1, 2):
        vistas = []
        crear(CONFIG_BASE, rutas, seed=semilla).run(on_progress=lambda e, t, l: vistas.append(l))
        perdidas[semilla] = vistas
    assert perdidas[1] != perdidas[2]


# ------------------------------------------------------- progreso y checkpoint
def test_on_progress_una_vez_por_epoca(rutas):
    llamadas = []
    crear({**CONFIG_BASE, "epochs": 4}, rutas).run(
        on_progress=lambda e, t, l: llamadas.append((e, t, l)))
    assert [(e, t) for e, t, _ in llamadas] == [(i, 4) for i in range(1, 5)]
    assert all(isinstance(l, float) for _, _, l in llamadas)


def test_se_crea_ckpt_en_cada_epoca(rutas):
    p = crear({**CONFIG_BASE, "epochs": 3}, rutas)
    ckpt = os.path.join(p.checkpoint_dir, "ckpt.pt")
    existian = []
    p.run(on_progress=lambda e, t, l: existian.append(os.path.exists(ckpt)))
    assert existian == [True, True, True]   # ya existe cuando se avisa el progreso


def test_reanudar_desde_epoca_2_de_4_da_las_mismas_metricas(rutas):
    cfg = {**CONFIG_BASE, "epochs": 4}
    completo = crear(cfg, rutas).run()["metrics"]

    # 'Caida': 2 epocas con el mismo job_id (queda el ckpt de la epoca 2), luego reanuda a 4.
    p = crear(cfg, rutas)
    p.config = {**p.config, "epochs": 2}
    p.run()
    ckpt = os.path.join(p.checkpoint_dir, "ckpt.pt")
    p.config = {**p.config, "epochs": 4}
    vistas = []
    reanudado = p.run(on_progress=lambda e, t, l: vistas.append(e), resume_checkpoint=ckpt)["metrics"]
    assert vistas == [3, 4]          # no repitio las epocas 1 y 2
    assert reanudado == completo


def test_reanudar_con_checkpoint_de_otra_configuracion_falla(rutas):
    p = crear({**CONFIG_BASE, "epochs": 2}, rutas)
    p.run()
    ckpt = os.path.join(p.checkpoint_dir, "ckpt.pt")
    otra = crear({**CONFIG_BASE, "filters": 8, "epochs": 4}, rutas)
    with pytest.raises(ValueError, match="checkpoint"):
        otra.run(resume_checkpoint=ckpt)


def test_image_size_distinto_redimensiona_por_lote(rutas):
    metricas = crear({**CONFIG_BASE, "image_size": 8}, rutas).run()["metrics"]
    assert set(metricas) == CLAVES_METRICAS


# ------------------------------------------------------------ config invalida
@pytest.mark.parametrize("cambio, texto", [
    ({"epochs": 0}, "epochs"),
    ({"epochs": 2.5}, "epochs"),
    ({"filters": -4}, "filters"),
    ({"filters": 0}, "filters"),
    ({"learning_rate": 0}, "learning_rate"),
    ({"learning_rate": -0.1}, "learning_rate"),
    ({"image_size": 0}, "image_size"),
    ({"batch_size": 0}, "batch_size"),
    ({"filters": "mucho"}, "filters"),
])
def test_config_invalida_lanza_value_error(rutas, cambio, texto):
    with pytest.raises(ValueError, match=texto):
        crear({**CONFIG_BASE, **cambio}, rutas).run()


# ------------------------------------------------------------ datos invalidos
def test_falta_una_particion(rutas):
    with open(rutas["split_json"], encoding="utf-8") as f:
        split = json.load(f)
    del split["test"]
    with open(rutas["split_json"], "w", encoding="utf-8") as f:
        json.dump(split, f)
    with pytest.raises(ValueError, match="test"):
        crear(CONFIG_BASE, rutas).run()


def test_particion_cuyas_escenas_no_tienen_recortes(rutas):
    with open(rutas["split_json"], encoding="utf-8") as f:
        split = json.load(f)
    split["val"] = ["escena_que_no_existe"]
    with open(rutas["split_json"], "w", encoding="utf-8") as f:
        json.dump(split, f)
    with pytest.raises(ValueError, match="val"):
        crear(CONFIG_BASE, rutas).run()


def test_etiqueta_desconocida(rutas):
    df = pd.read_csv(rutas["crops_csv"])
    df.loc[0, "label"] = "bicicleta"
    df.to_csv(rutas["crops_csv"], index=False)
    with pytest.raises(ValueError, match="bicicleta"):
        crear(CONFIG_BASE, rutas).run()


# ------------------------------------------------------------------- fabrica
def test_get_pipeline_cnn_devuelve_cnn_pipeline():
    assert get_pipeline("CNN").__name__ == "CNNPipeline"


# ------------------------------------------------------------- class_weights
def test_class_weights_por_defecto_es_true(rutas):
    por_defecto = crear(CONFIG_BASE, rutas).run()["metrics"]
    explicito = crear({**CONFIG_BASE, "class_weights": True}, rutas).run()["metrics"]
    assert por_defecto == explicito


def test_class_weights_false_cambia_la_perdida(rutas):
    # quitamos 'otros' de dos escenas de train para que las clases queden desbalanceadas
    df = pd.read_csv(rutas["crops_csv"])
    quitar = df["scene_token"].isin(["escena_0", "escena_1"]) & (df["label"] == "otros")
    df[~quitar].to_csv(rutas["crops_csv"], index=False)

    perdidas = {}
    for usar in (True, False):
        historial = []
        crear({**CONFIG_BASE, "class_weights": usar}, rutas).run(
            on_progress=lambda e, t, loss: historial.append(loss))
        perdidas[usar] = historial
    assert perdidas[True] != perdidas[False]


def test_class_weights_no_booleano_falla(rutas):
    with pytest.raises(ValueError, match="class_weights"):
        crear({**CONFIG_BASE, "class_weights": "no"}, rutas).run()
