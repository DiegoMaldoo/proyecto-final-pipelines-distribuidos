
"""Genera el manifiesto del paquete de datos aprobado."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_prep.config import (
    DATASET_ROOT,
    DATASET_VERSION,
    NUSCENES_VERSION,
    SEED,
    OBJECTS_FILE,
    CROPS_FILE,
    CROP_METADATA_FILE,
    SPLIT_FILE,
    FOLDS_FILE,
    MANIFEST_FILE,
    EXPECTED_CROP_SHAPE,
    CLASSES,
)


def calculate_sha256(path: Path) -> str:
    """Calcula SHA-256 leyendo el archivo por bloques."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def describe_file(path: Path) -> dict:
    """Obtiene tamaño y hash de un archivo."""
    return {
        "filename": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": calculate_sha256(path),
    }


def generate_manifest(dataset_root: Path | str | None = None) -> dict:
    root = Path(dataset_root) if dataset_root is not None else Path(DATASET_ROOT)

    files = {
        "objects": root / OBJECTS_FILE,
        "crops": root / CROPS_FILE,
        "crop_metadata": root / CROP_METADATA_FILE,
        "official_partition": root / SPLIT_FILE,
        "cross_validation_folds": root / FOLDS_FILE,
    }

    # Comprobar que todos los archivos existan.
    for name, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(
                f"No se encontró el archivo {name}: {path}"
            )

    # Cargar datos para obtener estadísticas.
    objects = pd.read_csv(files["objects"])
    metadata = pd.read_csv(files["crop_metadata"])
    crops = np.load(files["crops"], mmap_mode="r")

    with files["official_partition"].open(
        "r", encoding="utf-8"
    ) as file:
        partition = json.load(file)

    with files["cross_validation_folds"].open(
        "r", encoding="utf-8"
    ) as file:
        folds = json.load(file)

    if crops.shape[1:] != EXPECTED_CROP_SHAPE:
        raise ValueError(
            f"Dimensiones inesperadas de recortes: {crops.shape}"
        )

    # Distribución de clases.
    class_distribution = {
        label: int(metadata["label"].eq(label).sum())
        for label in CLASSES
    }

    # Resumen de la partición oficial.
    partition_summary = {}

    for subset in ("train", "val", "test"):
        scenes = partition[subset]
        scene_set = set(scenes)

        subset_metadata = metadata[
            metadata["scene_token"].isin(scene_set)
        ]

        partition_summary[subset] = {
            "scene_count": len(scenes),
            "crop_count": len(subset_metadata),
            "class_distribution": {
                label: int(
                    subset_metadata["label"].eq(label).sum()
                )
                for label in CLASSES
            },
        }

    # Información de los archivos originales.
    file_manifest = {
        name: describe_file(path)
        for name, path in files.items()
    }

    manifest = {
        "manifest_schema_version": "1.0.0",
        "dataset": {
            "id": DATASET_VERSION,
            "source": "nuScenes",
            "source_version": NUSCENES_VERSION,
            "seed": SEED,
        },
        "statistics": {
            "object_count": len(objects),
            "crop_count": int(crops.shape[0]),
            "scene_count": int(
                metadata["scene_token"].nunique()
            ),
            "crop_shape": list(crops.shape),
            "crop_dtype": str(crops.dtype),
            "class_distribution": class_distribution,
        },
        "official_partition": {
            "scene_count": sum(
                len(partition[name])
                for name in ("train", "val", "test")
            ),
            "subsets": partition_summary,
        },
        "cross_validation": {
            "n_splits": folds["n_splits"],
            "seed": folds["seed"],
            "train_scenes_per_fold": len(
                folds["folds"][0]["train"]
            ),
            "validation_scenes_per_fold": len(
                folds["folds"][0]["val"]
            ),
        },
        "files": file_manifest,
    }

    return manifest

def main():
    pass


def write_manifest(dataset_root: Path | str | None = None) -> dict:
    """Genera y escribe el manifiesto del paquete de datos."""
    root = Path(dataset_root) if dataset_root is not None else Path(DATASET_ROOT)
    root.mkdir(parents=True, exist_ok=True)

    manifest_path = root / MANIFEST_FILE
    temporary_path = root / f"{MANIFEST_FILE}.tmp"

    manifest = generate_manifest(root)

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4, ensure_ascii=False)
        file.write("\n")

    temporary_path.replace(manifest_path)

    print("=" * 60)
    print("MANIFIESTO GENERADO")
    print("=" * 60)
    print(f"Dataset: {manifest['dataset']['id']}")
    print(f"Objetos: {manifest['statistics']['object_count']:,}")
    print(f"Recortes: {manifest['statistics']['crop_count']:,}")
    print(f"Escenas: {manifest['statistics']['scene_count']}")
    print(f"Archivos registrados: {len(manifest['files'])}")
    print(f"Ubicación: {manifest_path}")

    return manifest


if __name__ == "__main__":
    write_manifest()