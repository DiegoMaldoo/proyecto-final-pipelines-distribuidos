
"""
Auditoría y validación del paquete de datos de nuScenes mini.

Responsabilidades:
- Validar archivos y estructura.
- Comprobar objetos, recortes y metadatos.
- Validar etiquetas y bounding boxes.
- Verificar la partición oficial por escenas.
- Verificar los folds de validación cruzada.
- Calcular hashes SHA-256.

Este módulo es exclusivamente de lectura.
No genera ni modifica datos.
"""

import argparse
import hashlib
import json
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from data_prep.config import (
    DATASET_ROOT,
    OBJECTS_FILE,
    CROPS_FILE,
    CROP_METADATA_FILE,
    SPLIT_FILE,
    FOLDS_FILE,
    EXPECTED_CROP_SHAPE,
    CROP_DTYPE,
    CLASSES,
    TRAIN_SCENES,
    VAL_SCENES,
    TEST_SCENES,
    CV_FOLDS,
    CV_VALIDATION_SCENES,
    EXPECTED_SCENE_COUNT,
)


# ============================================================
# COLUMNAS Y CONTRATOS
# ============================================================

REQUIRED_OBJECT_COLUMNS = {
    "annotation_token",
    "sample_token",
    "scene_token",
    "category",
    "width",
    "length",
    "height",
    "distance",
    "visibility",
    "visibility_level",
    "num_lidar_pts",
    "num_radar_pts",
    "velocity_x",
    "velocity_y",
    "velocity",
}

REQUIRED_METADATA_COLUMNS = {
    "crop_index",
    "annotation_token",
    "sample_token",
    "scene_token",
    "category_original",
    "label",
    "camera_channel",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
}

# Columnas que deben contener exclusivamente valores finitos.
NUMERIC_OBJECT_COLUMNS = {
    "width",
    "length",
    "height",
    "distance",
    "visibility_level",
    "num_lidar_pts",
    "num_radar_pts",
}

# Columnas de velocidad: pueden contener NaN, pero no infinito.
VELOCITY_COLUMNS = {
    "velocity_x",
    "velocity_y",
    "velocity",
}

BBOX_COLUMNS = [
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
]

CAMERA_CHANNELS = {
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
}

# ============================================================
# UTILIDADES
# ============================================================

def expected_label(category):
    """Convierte una categoría nuScenes a una clase del proyecto."""

    if not isinstance(category, str):
        return None

    if category.startswith("vehicle."):
        return "vehiculo"

    if category.startswith("human.pedestrian."):
        return "peaton"

    return "otros"


def sha256_file(path, chunk_size=8 * 1024 * 1024):
    """Calcula SHA-256 sin cargar el archivo completo en RAM."""

    digest = hashlib.sha256()

    with open(path, "rb") as file:
        while True:
            chunk = file.read(chunk_size)

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


def report_errors(errors):
    """Imprime los errores encontrados."""

    if errors:
        print(f"\nSe encontraron {len(errors)} errores:")

        for error in errors:
            print(f"  [ERROR] {error}")

        return False

    return True


def normalize_folds(raw_folds):
    """
    Normaliza estructuras comunes de folds.

    Formatos admitidos:
    1. Lista:
       [{"train": [...], "val": [...]}, ...]

    2. Diccionario:
       {"folds": [{"train": [...], "val": [...]}, ...]}

    3. Diccionario indexado:
       {"fold_1": {"train": [...], "val": [...]}, ...}

    También acepta claves de validación llamadas "validation".
    """

    if isinstance(raw_folds, list):
        folds = raw_folds

    elif isinstance(raw_folds, dict) and "folds" in raw_folds:
        folds = raw_folds["folds"]

    elif isinstance(raw_folds, dict):
        folds = list(raw_folds.values())

    else:
        raise ValueError("Formato de folds.json no reconocido.")

    if not isinstance(folds, list):
        raise ValueError("La colección de folds debe ser una lista.")

    normalized = []

    for index, fold in enumerate(folds, start=1):

        if not isinstance(fold, dict):
            raise ValueError(f"El fold {index} no es un diccionario.")

        train = fold.get("train")
        val = fold.get("val", fold.get("validation"))

        if not isinstance(train, list) or not isinstance(val, list):
            raise ValueError(
                f"El fold {index} debe contener listas train y val."
            )

        normalized.append({
            "train": train,
            "val": val,
        })

    return normalized


# ============================================================
# VERIFICACIÓN PRINCIPAL
# ============================================================

def verify_dataset(dataset_root=DATASET_ROOT):
    """Ejecuta todas las validaciones del paquete."""

    dataset_root = Path(dataset_root)

    objects_path = dataset_root / OBJECTS_FILE
    crops_path = dataset_root / CROPS_FILE
    metadata_path = dataset_root / CROP_METADATA_FILE
    partition_path = dataset_root / SPLIT_FILE
    folds_path = dataset_root / FOLDS_FILE

    errors = []

    print("=" * 70)
    print("AUDITORÍA DEL PAQUETE DE DATOS")
    print("=" * 70)
    print(f"Directorio: {dataset_root}")

    # --------------------------------------------------------
    # 1. EXISTENCIA DE ARCHIVOS
    # --------------------------------------------------------

    print("\n1. ARCHIVOS")

    required_files = [
        objects_path,
        crops_path,
        metadata_path,
        partition_path,
        folds_path,
    ]

    for path in required_files:
        if not path.is_file():
            errors.append(f"No existe el archivo obligatorio: {path}")
        else:
            print(f"[OK] {path.name}")

    if errors:
        report_errors(errors)
        return False

    # --------------------------------------------------------
    # 2. CARGA DE ARCHIVOS
    # --------------------------------------------------------

    print("\n2. CARGA DE DATOS")

    try:
        objects = pd.read_csv(objects_path)
        metadata = pd.read_csv(metadata_path)

        # Memoria mapeada: evita cargar todas las imágenes en RAM.
        crops = np.load(crops_path, mmap_mode="r", allow_pickle=False)

        with open(partition_path, "r", encoding="utf-8") as file:
            partition = json.load(file)

        with open(folds_path, "r", encoding="utf-8") as file:
            raw_folds = json.load(file)

    except Exception as exc:
        errors.append(f"No se pudieron cargar los archivos: {exc}")
        report_errors(errors)
        return False

    print("[OK] CSV, NPY y JSON cargados.")

    # --------------------------------------------------------
    # 3. DIMENSIONES Y TIPOS
    # --------------------------------------------------------

    print("\n3. DIMENSIONES Y TIPOS")

    print(f"Objetos: {len(objects):,}")
    print(f"Metadatos: {len(metadata):,}")
    print(f"Recortes: {crops.shape}")
    print(f"Tipo NPY: {crops.dtype}")

    if crops.ndim != 4 or crops.shape[1:] != EXPECTED_CROP_SHAPE:
        errors.append(
            f"Forma incorrecta en NPY. Esperada: "
            f"(N, {EXPECTED_CROP_SHAPE}). Actual: {crops.shape}"
        )

    if crops.dtype != np.dtype(CROP_DTYPE):
        errors.append(
            f"Tipo de dato incorrecto. Esperado: {CROP_DTYPE}; "
            f"actual: {crops.dtype}"
        )

    if len(metadata) != crops.shape[0]:
        errors.append(
            "La cantidad de metadatos no coincide con los recortes."
        )

    if crops.shape[0] == 0:
        errors.append("El archivo NPY no contiene recortes.")

    # --------------------------------------------------------
    # 4. ESTRUCTURA DE CSV
    # --------------------------------------------------------

    print("\n4. ESTRUCTURA DE CSV")

    missing_objects = REQUIRED_OBJECT_COLUMNS - set(objects.columns)
    missing_metadata = REQUIRED_METADATA_COLUMNS - set(metadata.columns)

    if missing_objects:
        errors.append(
            f"Faltan columnas en objetos.csv: {sorted(missing_objects)}"
        )

    if missing_metadata:
        errors.append(
            f"Faltan columnas en metadatos: {sorted(missing_metadata)}"
        )

    if missing_objects or missing_metadata:
        report_errors(errors)
        return False

    print("[OK] Columnas obligatorias presentes.")

    # --------------------------------------------------------
    # 5. VALORES NULOS Y NUMÉRICOS
    # --------------------------------------------------------

    print("\n5. VALORES NULOS Y NUMÉRICOS")

    object_id_columns = [
        "annotation_token",
        "sample_token",
        "scene_token",
    ]

    metadata_id_columns = [
        "crop_index",
        "annotation_token",
        "sample_token",
        "scene_token",
        "category_original",
        "label",
        "camera_channel",
    ]

    if objects[object_id_columns].isna().any().any():
        errors.append("Hay identificadores nulos en objetos.csv.")

    if metadata[metadata_id_columns].isna().any().any():
        errors.append("Hay campos esenciales nulos en los metadatos.")

    for column in NUMERIC_OBJECT_COLUMNS:
        values = pd.to_numeric(
            objects[column],
            errors="coerce",
        )

        if not np.isfinite(values).all():
            errors.append(
                f"Hay valores no numéricos, nulos o infinitos "
                f"en objetos.csv: {column}"
            )

    # La visibilidad de nuScenes debe estar entre los niveles 1 y 4.
    visibility_levels = objects["visibility_level"]

    if not visibility_levels.isin([1, 2, 3, 4]).all():
        errors.append(
            "visibility_level contiene valores fuera del rango 1-4."
        )

    for column in VELOCITY_COLUMNS:
        values = objects[column]

        if np.isinf(values.dropna()).any():
            errors.append(
                f"Hay valores infinitos en objetos.csv: {column}"
            )

    # --------------------------------------------------------
    # 6. IDENTIFICADORES Y CORRESPONDENCIA
    # --------------------------------------------------------

    print("\n6. IDENTIFICADORES Y CORRESPONDENCIA")

    if objects["annotation_token"].duplicated().any():
        errors.append("Hay annotation_token duplicados en objetos.csv.")

    if metadata["annotation_token"].duplicated().any():
        errors.append("Hay anotaciones duplicadas en los metadatos.")

    if metadata["crop_index"].duplicated().any():
        errors.append("Hay crop_index duplicados.")

    expected_indices = np.arange(len(metadata))

    try:
        actual_indices = metadata["crop_index"].to_numpy(dtype=np.int64)

        if not np.array_equal(actual_indices, expected_indices):
            errors.append(
                "crop_index no coincide con el orden de recortes.npy."
            )

    except (ValueError, TypeError):
        errors.append("crop_index contiene valores no enteros.")

    object_lookup = objects.set_index(
        "annotation_token"
    )["scene_token"]

    unknown_annotations = ~metadata["annotation_token"].isin(
        object_lookup.index
    )

    if unknown_annotations.any():
        errors.append(
            f"Hay {unknown_annotations.sum()} anotaciones "
            "que no existen en objetos.csv."
        )

    known = metadata.loc[~unknown_annotations]

    if not known.empty:
        expected_scenes = known["annotation_token"].map(object_lookup)

        mismatches = (
            expected_scenes.to_numpy()
            != known["scene_token"].to_numpy()
        )

        if mismatches.any():
            errors.append(
                f"Hay {mismatches.sum()} escenas inconsistentes "
                "entre objetos y metadatos."
            )

    print(f"Anotaciones: {metadata['annotation_token'].nunique():,}")
    print(f"Índices: {metadata['crop_index'].nunique():,}")
    print(f"Escenas: {metadata['scene_token'].nunique()}")

    # --------------------------------------------------------
    # 7. ETIQUETAS
    # --------------------------------------------------------

    print("\n7. ETIQUETAS")

    expected_labels = metadata["category_original"].map(expected_label)
    wrong_labels = expected_labels != metadata["label"]

    if wrong_labels.any():
        errors.append(
            f"Hay {wrong_labels.sum()} etiquetas que no corresponden "
            "a su categoría original."
        )

    unexpected_labels = (
        set(metadata["label"].dropna().unique()) - set(CLASSES)
    )

    if unexpected_labels:
        errors.append(
            f"Hay etiquetas desconocidas: {sorted(unexpected_labels)}"
        )

    print(metadata["label"].value_counts().to_string())

    # --------------------------------------------------------
    # 8. CÁMARAS Y BOUNDING BOXES
    # --------------------------------------------------------

    print("\n8. CÁMARAS Y BOUNDING BOXES")

    invalid_cameras = (
        ~metadata["camera_channel"].isin(CAMERA_CHANNELS)
    )

    if invalid_cameras.any():
        errors.append(
            f"Hay {invalid_cameras.sum()} canales de cámara desconocidos."
        )

    bbox = metadata[BBOX_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    bbox_values = bbox.to_numpy(dtype=float)

    invalid_numeric = ~np.isfinite(bbox_values).all(axis=1)

    widths = bbox["bbox_x_max"] - bbox["bbox_x_min"]
    heights = bbox["bbox_y_max"] - bbox["bbox_y_min"]

    invalid_dimensions = (widths <= 0) | (heights <= 0)

    invalid_boxes = invalid_numeric | invalid_dimensions.to_numpy()

    if invalid_boxes.any():
        errors.append(
            f"Hay {invalid_boxes.sum()} bounding boxes inválidos."
        )

    print(f"Bounding boxes inválidos: {invalid_boxes.sum()}")

    if len(bbox) > 0:
        print(f"Ancho mínimo: {widths.min()} px")
        print(f"Alto mínimo: {heights.min()} px")
        print(f"Ancho mediano: {widths.median():.1f} px")
        print(f"Alto mediano: {heights.median():.1f} px")

    # --------------------------------------------------------
    # 9. CONTENIDO DE RECORTES
    # --------------------------------------------------------

    print("\n9. CONTENIDO DE RECORTES")

    if crops.shape[0] > 0 and crops.dtype == np.uint8:
        # Se inspecciona por bloques para limitar el uso de RAM.
        block_size = 256
        all_black = 0

        for start in range(0, crops.shape[0], block_size):
            block = crops[start:start + block_size]

            black_mask = np.all(block == 0, axis=(1, 2, 3))
            all_black += int(black_mask.sum())

        print(f"Recortes completamente negros: {all_black}")

        if all_black > 0:
            errors.append(
                f"Hay {all_black} recortes completamente negros."
            )

    # --------------------------------------------------------
    # 10. PARTICIÓN OFICIAL
    # --------------------------------------------------------

    print("\n10. PARTICIÓN OFICIAL")

    required_partitions = {"train", "val", "test"}
    allowed_keys = required_partitions | {"seed", "n_scenes"}

    if not isinstance(partition, dict):
        errors.append("La partición debe ser un objeto JSON.")

    elif not required_partitions.issubset(partition.keys()):
        errors.append(
            "particion_escenas.json debe contener train, val y test."
        )

    elif not set(partition.keys()).issubset(allowed_keys):
        errors.append(
            "particion_escenas.json contiene claves no permitidas."
        )

    else:
        train = set(partition["train"])
        val = set(partition["val"])
        test = set(partition["test"])

        if not all(isinstance(x, str) for x in train | val | test):
            errors.append("Los identificadores de escenas deben ser strings.")

        if len(train) != TRAIN_SCENES:
            errors.append(
                f"Train debe contener {TRAIN_SCENES} escenas."
            )

        if len(val) != VAL_SCENES:
            errors.append(
                f"Val debe contener {VAL_SCENES} escenas."
            )

        if len(test) != TEST_SCENES:
            errors.append(
                f"Test debe contener {TEST_SCENES} escenas."
            )

        if train & val or train & test or val & test:
            errors.append("Hay escenas compartidas entre particiones.")

        assigned = train | val | test

        dataset_scenes = set(
            objects["scene_token"].dropna().unique()
        )

        if len(dataset_scenes) != EXPECTED_SCENE_COUNT:
            errors.append(
                f"Se esperaban {EXPECTED_SCENE_COUNT} escenas "
                f"en objetos.csv; se encontraron {len(dataset_scenes)}."
            )

        if assigned != dataset_scenes:
            missing = dataset_scenes - assigned
            extra = assigned - dataset_scenes

            if missing:
                errors.append(f"Escenas sin asignar: {sorted(missing)}")

            if extra:
                errors.append(f"Escenas desconocidas: {sorted(extra)}")

        print(f"Train: {len(train)} escenas")
        print(f"Val: {len(val)} escenas")
        print(f"Test: {len(test)} escenas")
        print(f"Total: {len(assigned)} escenas")

        for name, scene_set in [
            ("TRAIN", train),
            ("VALIDACIÓN", val),
            ("TEST", test),
        ]:
            subset = metadata[
                metadata["scene_token"].isin(scene_set)
            ]

            counts = subset["label"].value_counts()

            print(f"\n{name}: {len(subset):,} recortes")

            for label in CLASSES:
                count = int(counts.get(label, 0))
                print(f"  {label}: {count:,}")

                if count == 0:
                    errors.append(
                        f"{name} no contiene ejemplos de {label}."
                    )

    # --------------------------------------------------------
    # 11. VALIDACIÓN CRUZADA
    # --------------------------------------------------------

    print("\n11. VALIDACIÓN CRUZADA")

    try:
        folds = normalize_folds(raw_folds)

        if len(folds) != CV_FOLDS:
            errors.append(
                f"Se esperaban {CV_FOLDS} folds; "
                f"se encontraron {len(folds)}."
            )

        if isinstance(partition, dict) and required_partitions == set(partition):
            development_scenes = (
                set(partition["train"]) | set(partition["val"])
            )

            test_scenes = set(partition["test"])
            validation_scenes_seen = []

            for index, fold in enumerate(folds, start=1):
                fold_train = set(fold["train"])
                fold_val = set(fold["val"])

                print(
                    f"Fold {index}: "
                    f"Train={len(fold_train)}, "
                    f"Val={len(fold_val)}"
                )

                if len(fold_val) != CV_VALIDATION_SCENES:
                    errors.append(
                        f"Fold {index} debe tener "
                        f"{CV_VALIDATION_SCENES} escenas de validación."
                    )

                expected_train_count = (
                    len(development_scenes) - CV_VALIDATION_SCENES
                )

                if len(fold_train) != expected_train_count:
                    errors.append(
                        f"Fold {index} tiene una cantidad incorrecta "
                        "de escenas de entrenamiento."
                    )

                if fold_train & fold_val:
                    errors.append(
                        f"Fold {index} comparte escenas entre train y val."
                    )

                if fold_train & test_scenes or fold_val & test_scenes:
                    errors.append(
                        f"Fold {index} incluye escenas del conjunto test."
                    )

                if fold_train | fold_val != development_scenes:
                    errors.append(
                        f"Fold {index} no cubre exactamente "
                        "las escenas de desarrollo."
                    )

                validation_scenes_seen.extend(fold["val"])

            if len(validation_scenes_seen) != len(set(validation_scenes_seen)):
                errors.append(
                    "Una escena aparece más de una vez como validación."
                )

            if set(validation_scenes_seen) != development_scenes:
                errors.append(
                    "Los folds no cubren exactamente las escenas "
                    "de desarrollo como validación."
                )

    except (ValueError, TypeError, KeyError) as exc:
        errors.append(f"No se pudieron validar los folds: {exc}")

    # --------------------------------------------------------
    # 12. HASHES
    # --------------------------------------------------------

    print("\n12. HASHES SHA-256")

    for path in required_files:
        digest = sha256_file(path)
        print(f"{path.name}: {digest}")

    # --------------------------------------------------------
    # 13. RESULTADO
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("RESULTADO DE LA AUDITORÍA")
    print("=" * 70)

    if errors:
        report_errors(errors)
        print("\nPAQUETE NO APROBADO.")
        return False

    print("[OK] Archivos")
    print("[OK] Dimensiones y tipos")
    print("[OK] Estructura de datos")
    print("[OK] Identificadores")
    print("[OK] Etiquetas")
    print("[OK] Bounding boxes")
    print("[OK] Contenido de recortes")
    print("[OK] Partición oficial")
    print("[OK] Validación cruzada")
    print("[OK] Hashes calculados")

    print("\nAUDITORÍA SUPERADA.")
    print("El paquete cumple las validaciones estructurales.")

    return True


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Validación del paquete de datos nuScenes mini."
    )

    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASET_ROOT,
        help="Directorio del paquete de datos.",
    )

    args = parser.parse_args()

    success = verify_dataset(args.dataset_dir)

    if not success:
        sys.exit(1)


if __name__ == "__main__":
    main()
