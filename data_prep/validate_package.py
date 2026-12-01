
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from data_prep.config import (
    DATASET_ROOT,
    MANIFEST_FILE,
    OBJECTS_FILE,
    CROPS_FILE,
    CROP_METADATA_FILE,
    SPLIT_FILE,
    FOLDS_FILE,
)

from shared.constants import DATASET_VERSION, DEFAULT_SEED


# ============================================================
# CONFIGURACIÓN
# ============================================================

EXPECTED_FILES = {
    "objects": OBJECTS_FILE,
    "crops": CROPS_FILE,
    "crop_metadata": CROP_METADATA_FILE,
    "official_partition": SPLIT_FILE,
    "cross_validation_folds": FOLDS_FILE,
}

EXPECTED_SCHEMA_VERSION = "1.0.0"
BLOCK_SIZE = 1024 * 1024


# ============================================================
# HASHES
# ============================================================

def calculate_sha256(path: Path) -> str:
    """Calcula SHA-256 leyendo el archivo por bloques."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(BLOCK_SIZE):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# MANIFIESTO
# ============================================================

def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Carga el manifiesto y comprueba su estructura básica."""

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No se encontró el manifiesto: {manifest_path}"
        )

    try:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(
            f"No se pudo interpretar manifest.json: {error}"
        ) from error

    if not isinstance(manifest, dict):
        raise ValueError(
            "La raíz del manifiesto debe ser un objeto JSON."
        )

    schema_version = manifest.get("manifest_schema_version")

    if schema_version != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            "Versión de manifiesto no compatible. "
            f"Esperada: {EXPECTED_SCHEMA_VERSION}; "
            f"recibida: {schema_version!r}."
        )

    if not isinstance(manifest.get("dataset"), dict):
        raise ValueError(
            "El manifiesto no contiene una sección 'dataset' válida."
        )

    if not isinstance(manifest.get("files"), dict):
        raise ValueError(
            "El manifiesto no contiene una sección 'files' válida."
        )

    return manifest


def validate_dataset_identity(
    manifest: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Comprueba que el manifiesto corresponda al dataset esperado."""

    errors = []
    dataset = manifest["dataset"]

    dataset_id = dataset.get("id")
    seed = dataset.get("seed")

    if dataset_id != DATASET_VERSION:
        errors.append(
            "Dataset incorrecto. "
            f"Esperado: {DATASET_VERSION!r}; "
            f"recibido: {dataset_id!r}."
        )

    # bool es una subclase de int; se excluye explícitamente.
    if isinstance(seed, bool) or not isinstance(seed, int):
        errors.append(
            f"La semilla del manifiesto no es un entero válido: {seed!r}."
        )
    elif seed != DEFAULT_SEED:
        errors.append(
            "Semilla incorrecta. "
            f"Esperada: {DEFAULT_SEED}; recibida: {seed}."
        )

    return len(errors) == 0, errors


# ============================================================
# ARCHIVOS
# ============================================================

def validate_file(
    data_root: Path,
    file_key: str,
    expected_filename: str,
    manifest_files: dict[str, Any],
) -> tuple[bool, str]:
    """Comprueba existencia, nombre, tamaño y SHA-256."""

    if file_key not in manifest_files:
        return False, "No está registrado en manifest.json."

    file_info = manifest_files[file_key]

    if not isinstance(file_info, dict):
        return False, "La entrada del archivo no es válida."

    filename = file_info.get("filename")
    expected_size = file_info.get("size_bytes")
    expected_hash = file_info.get("sha256")

    if filename != expected_filename:
        return False, (
            f"Nombre inesperado en el manifiesto: {filename!r}. "
            f"Se esperaba: {expected_filename!r}."
        )

    if (
        not isinstance(expected_size, int)
        or isinstance(expected_size, bool)
        or expected_size < 0
    ):
        return False, "El tamaño registrado no es válido."

    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(
            char not in "0123456789abcdef"
            for char in expected_hash.lower()
        )
    ):
        return False, "El SHA-256 registrado no es válido."

    root = data_root.resolve()
    path = (root / filename).resolve()

    # Evita que una ruta manipulada salga del directorio data/.
    if not path.is_relative_to(root):
        return False, "La ruta del archivo sale del directorio del paquete."

    if not path.is_file():
        return False, f"No se encontró el archivo: {path.name}"

    actual_size = path.stat().st_size

    if actual_size != expected_size:
        return False, (
            f"Tamaño diferente. Esperado: {expected_size:,} bytes; "
            f"recibido: {actual_size:,} bytes."
        )

    actual_hash = calculate_sha256(path)

    if actual_hash.lower() != expected_hash.lower():
        return False, "El SHA-256 no coincide con el manifiesto."

    return True, f"{filename}: tamaño y SHA-256 correctos."


# ============================================================
# VALIDACIÓN DEL PAQUETE
# ============================================================

def validate_package(data_root: Path) -> bool:
    """Valida identidad e integridad sin modificar los archivos."""

    data_root = data_root.resolve()
    manifest_path = data_root / MANIFEST_FILE

    print("=" * 60)
    print("VALIDACIÓN DEL PAQUETE DE DATOS")
    print("=" * 60)
    print(f"Directorio: {data_root}")
    print()

    try:
        manifest = load_manifest(manifest_path)
    except (FileNotFoundError, ValueError) as error:
        print(f"[ERROR] {error}")
        print()
        print("[ERROR] No se puede validar el paquete.")
        return False

    all_valid = True

    print("[OK] Manifiesto cargado.")
    print(
        f"[OK] Versión del esquema: "
        f"{manifest['manifest_schema_version']}"
    )

    # --------------------------------------------------------
    # Identidad del dataset
    # --------------------------------------------------------

    print()
    print("IDENTIDAD DEL DATASET")
    print("-" * 60)

    dataset = manifest["dataset"]

    print(f"[INFO] Dataset: {dataset.get('id', 'No especificado')}")
    print(f"[INFO] Semilla: {dataset.get('seed', 'No especificada')}")

    identity_valid, identity_errors = validate_dataset_identity(
        manifest
    )

    if identity_valid:
        print(f"[OK] Dataset esperado: {DATASET_VERSION}")
        print(f"[OK] Semilla esperada: {DEFAULT_SEED}")
    else:
        all_valid = False

        for error in identity_errors:
            print(f"[ERROR] {error}")

    # --------------------------------------------------------
    # Archivos
    # --------------------------------------------------------

    print()
    print("COMPROBACIÓN DE ARCHIVOS")
    print("-" * 60)

    manifest_files = manifest["files"]

    for file_key, expected_filename in EXPECTED_FILES.items():
        valid, message = validate_file(
            data_root=data_root,
            file_key=file_key,
            expected_filename=expected_filename,
            manifest_files=manifest_files,
        )

        status = "OK" if valid else "ERROR"
        print(f"[{status}] {message}")

        if not valid:
            all_valid = False

    # --------------------------------------------------------
    # Resultado
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("RESULTADO")
    print("=" * 60)

    if all_valid:
        statistics = manifest.get("statistics", {})

        if not isinstance(statistics, dict):
            statistics = {}

        print("[OK] PAQUETE ÍNTEGRO.")
        print("[OK] Identidad del dataset verificada.")
        print("[OK] Todos los archivos coinciden con manifest.json.")
        print("[OK] El paquete está listo para el worker.")

        object_count = statistics.get("object_count", "N/D")
        crop_count = statistics.get("crop_count", "N/D")

        if isinstance(object_count, int) and not isinstance(object_count, bool):
            object_count = f"{object_count:,}"

        if isinstance(crop_count, int) and not isinstance(crop_count, bool):
            crop_count = f"{crop_count:,}"

        print(f"[INFO] Objetos: {object_count}")
        print(f"[INFO] Recortes: {crop_count}")

    else:
        print("[ERROR] PAQUETE NO VÁLIDO.")
        print("[ERROR] No se debe iniciar ningún entrenamiento.")
        print("[INFO] Solicita nuevamente el paquete aprobado.")

    return all_valid


# ============================================================
# CLI
# ============================================================

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Valida la identidad e integridad "
            "de un paquete de datos distribuido."
        )
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(DATASET_ROOT),
        help="Directorio que contiene los archivos del paquete.",
    )

    args = parser.parse_args()

    return 0 if validate_package(args.data_dir) else 1


if __name__ == "__main__":
    sys.exit(main())
