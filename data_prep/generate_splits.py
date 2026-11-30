import json
from pathlib import Path

import pandas as pd

from data_prep.split import (
    DEFAULT_SEED,
    NUSCENES_MINI_SCENES,
    TRAIN_SCENES,
    VAL_SCENES,
    TEST_SCENES,
    CV_FOLDS,
    make_scene_split,
    make_group_folds,
)


DATA_DIR = Path("data")
OBJECTS_FILE = DATA_DIR / "objetos.csv"
METADATA_FILE = DATA_DIR / "recortes_metadata.csv"

PARTITION_FILE = DATA_DIR / "particion_escenas.json"
FOLDS_FILE = DATA_DIR / "folds.json"


def validate_main_split(split):
    """Comprueba que la partición principal sea correcta."""

    train = set(split["train"])
    val = set(split["val"])
    test = set(split["test"])

    assert len(train) == TRAIN_SCENES
    assert len(val) == VAL_SCENES
    assert len(test) == TEST_SCENES

    assert train.isdisjoint(val), "Fuga entre train y val"
    assert train.isdisjoint(test), "Fuga entre train y test"
    assert val.isdisjoint(test), "Fuga entre val y test"

    assert len(train | val | test) == NUSCENES_MINI_SCENES

    print("Partición principal validada.")


def validate_folds(folds, development_scenes):
    """Comprueba que los cuatro folds no incluyan escenas de test."""

    development = set(development_scenes)

    assert len(folds["folds"]) == CV_FOLDS

    for fold in folds["folds"]:
        train = set(fold["train"])
        val = set(fold["val"])

        assert len(train) == TRAIN_SCENES
        assert len(val) == VAL_SCENES

        assert train.isdisjoint(val)
        assert train | val == development

        print(
            f"Fold {fold['fold']}: "
            f"{len(train)} train / {len(val)} val"
        )

    print("Folds validados.")


def print_class_distribution(metadata, scenes, title):
    """Muestra la distribución de clases para un conjunto de escenas."""

    subset = metadata[metadata["scene_token"].isin(scenes)]

    print(f"\n{title}")
    print(f"Escenas: {len(scenes)}")
    print(f"Recortes: {len(subset):,}")

    distribution = subset["label"].value_counts()

    for label in ["vehiculo", "peaton", "otros"]:
        count = int(distribution.get(label, 0))
        percentage = (
            count / len(subset) * 100
            if len(subset) > 0
            else 0
        )

        print(f"  {label}: {count:,} ({percentage:.2f}%)")


def main():
    print("=" * 60)
    print("GENERACIÓN DE PARTICIONES")
    print("=" * 60)

    if not OBJECTS_FILE.exists():
        raise FileNotFoundError(OBJECTS_FILE)

    if not METADATA_FILE.exists():
        raise FileNotFoundError(METADATA_FILE)

    objects = pd.read_csv(OBJECTS_FILE)
    metadata = pd.read_csv(METADATA_FILE)

    # Obtener las escenas reales del dataset.
    scene_tokens = sorted(objects["scene_token"].dropna().unique())

    if len(scene_tokens) != NUSCENES_MINI_SCENES:
        raise ValueError(
            f"Se esperaban {NUSCENES_MINI_SCENES} escenas, "
            f"pero se encontraron {len(scene_tokens)}."
        )

    print(f"Escenas encontradas: {len(scene_tokens)}")
    print(f"Semilla: {DEFAULT_SEED}")

    # 1. Partición principal 6/2/2.
    split = make_scene_split(
        scene_tokens=scene_tokens,
        seed=DEFAULT_SEED,
    )

    validate_main_split(split)

    partition_data = {
        "seed": DEFAULT_SEED,
        "n_scenes": len(scene_tokens),
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
    }

    # 2. Folds sobre las ocho escenas de desarrollo.
    development_scenes = split["train"] + split["val"]

    folds = make_group_folds(
        development_scene_tokens=development_scenes,
        n_splits=CV_FOLDS,
        seed=DEFAULT_SEED,
    )

    validate_folds(folds, development_scenes)

    # 3. Guardar JSON.
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    with open(PARTITION_FILE, "w", encoding="utf-8") as file:
        json.dump(
            partition_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    with open(FOLDS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            folds,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\nArchivos generados:")
    print(f"- {PARTITION_FILE}")
    print(f"- {FOLDS_FILE}")

    # 4. Distribución de clases.
    print("\n" + "=" * 60)
    print("DISTRIBUCIÓN DE CLASES")
    print("=" * 60)

    print_class_distribution(
        metadata,
        split["train"],
        "PARTICIÓN TRAIN",
    )

    print_class_distribution(
        metadata,
        split["val"],
        "PARTICIÓN VALIDACIÓN",
    )

    print_class_distribution(
        metadata,
        split["test"],
        "PARTICIÓN TEST",
    )

    print("\n" + "=" * 60)
    print("DISTRIBUCIÓN POR FOLD")
    print("=" * 60)

    for fold in folds["folds"]:
        print_class_distribution(
            metadata,
            fold["train"],
            f"FOLD {fold['fold']} - TRAIN",
        )

        print_class_distribution(
            metadata,
            fold["val"],
            f"FOLD {fold['fold']} - VALIDACIÓN",
        )

    print("\nGENERACIÓN COMPLETADA CORRECTAMENTE.")


if __name__ == "__main__":
    main()
