
"""
Orquestador del subsistema Data Preparation.

Modos:
    audit:
        Audita un paquete existente sin modificarlo.

    maintenance:
        Prepara datos, aplica la partición aprobada,
        genera folds, crea el manifiesto y valida el paquete.

La publicación se realiza mediante staging para evitar
sobrescribir un paquete válido durante la preparación.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from data_prep.config import (
    DATA_ROOT,
    DATASET_ROOT,
    OBJECTS_FILE,
    CROP_METADATA_FILE,
    SPLIT_FILE,
    FOLDS_FILE,
    MANIFEST_FILE,
    SEED,
    TRAIN_SCENES,
    VAL_SCENES,
    TEST_SCENES,
    CV_FOLDS,
)

from data_prep.prepare_data import prepare_dataset
from data_prep.split import (
    scene_counts_from_metadata,
    search_best_partition,
    validate_partition,
    generate_official_folds,
    validate_folds,
)
from data_prep.verify_data import verify_dataset
from data_prep.create_manifest import write_manifest
from data_prep.validate_package import (
    EXPECTED_FILES,
    load_manifest,
    validate_dataset_identity,
    validate_file,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

APPROVED_PARTITION_PATH = (
    Path(__file__).resolve().parent
    / "approvals"
    / "approved_partition.json"
)

STAGING_ROOT = DATA_ROOT / ".staging"
BACKUP_ROOT = DATA_ROOT / ".backup"


# ============================================================
# UTILIDADES
# ============================================================

def print_header(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo: {path}")

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"El JSON debe contener un objeto: {path}")

    return data


def write_json_atomic(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )
        file.write("\n")

    temporary_path.replace(path)


def validate_approved_partition(
    approved: dict,
    scene_tokens: list[str],
) -> dict:
    """Comprueba que la partición aprobada sea exactamente 5/3/2."""

    required_keys = {"train", "val", "test"}

    if set(approved.keys()) != required_keys:
        raise ValueError(
            "La partición aprobada debe contener únicamente "
            "'train', 'val' y 'test'."
        )

    expected_sizes = {
        "train": TRAIN_SCENES,
        "val": VAL_SCENES,
        "test": TEST_SCENES,
    }

    for subset, expected_size in expected_sizes.items():
        values = approved[subset]

        if not isinstance(values, list):
            raise ValueError(
                f"La sección {subset} debe ser una lista."
            )

        if len(values) != expected_size:
            raise ValueError(
                f"{subset}: se esperaban {expected_size} escenas; "
                f"se recibieron {len(values)}."
            )

        if len(values) != len(set(values)):
            raise ValueError(
                f"Hay escenas duplicadas en {subset}."
            )

    train = set(approved["train"])
    val = set(approved["val"])
    test = set(approved["test"])

    if train & val or train & test or val & test:
        raise ValueError(
            "La partición contiene escenas compartidas entre conjuntos."
        )

    approved_scenes = train | val | test
    actual_scenes = set(scene_tokens)

    if approved_scenes != actual_scenes:
        missing = actual_scenes - approved_scenes
        unknown = approved_scenes - actual_scenes

        raise ValueError(
            "La partición aprobada no coincide con las escenas reales.\n"
            f"Escenas sin asignar: {sorted(missing)}\n"
            f"Escenas desconocidas: {sorted(unknown)}"
        )

    # Validación adicional del módulo split.py.
        # Validación adicional del módulo split.py.
    validate_partition(
        approved,
        scene_tokens,
        expected_sizes=(
            TRAIN_SCENES,
            VAL_SCENES,
            TEST_SCENES,
        ),
    )

    return {
        "seed": SEED,
        "n_scenes": len(scene_tokens),
        "train": approved["train"],
        "val": approved["val"],
        "test": approved["test"],
    }


def validate_manifest(dataset_root: Path) -> None:
    """Valida identidad, archivos y hashes del manifiesto."""

    manifest_path = dataset_root / MANIFEST_FILE
    manifest = load_manifest(manifest_path)

    identity_ok, identity_errors = validate_dataset_identity(manifest)

    if not identity_ok:
        raise ValueError(
            "Identidad del dataset inválida:\n"
            + "\n".join(identity_errors)
        )

    for file_key, filename in EXPECTED_FILES.items():
        valid, message = validate_file(
            dataset_root,
            file_key,
            filename,
            manifest["files"],
        )

        if not valid:
            raise ValueError(
                f"Archivo inválido ({filename}): {message}"
            )

    print("[OK] Identidad del dataset")
    print("[OK] Archivos registrados en el manifiesto")
    print("[OK] Tamaños y hashes SHA-256")


def validate_complete_package(dataset_root: Path) -> None:
    """Ejecuta las dos capas de validación del paquete."""

    print_header("VALIDACIÓN ESTRUCTURAL")

    if not verify_dataset(dataset_root):
        raise RuntimeError(
            "La auditoría estructural del dataset no fue superada."
        )

    print_header("VALIDACIÓN DEL MANIFIESTO")

    validate_manifest(dataset_root)


# ============================================================
# MODO AUDIT
# ============================================================

def audit_existing_package(dataset_root: Path) -> None:
    """Audita un paquete existente sin modificarlo."""

    print_header("BOOTSTRAP - AUDITORÍA DEL PAQUETE EXISTENTE")

    dataset_root = dataset_root.resolve()

    if not dataset_root.is_dir():
        raise FileNotFoundError(
            f"No existe el directorio del paquete: {dataset_root}"
        )

    validate_complete_package(dataset_root)

    print_header("RESULTADO")
    print("AUDITORÍA COMPLETADA CORRECTAMENTE.")
    print(f"Paquete validado: {dataset_root}")
    print("No se modificó ningún archivo.")


# ============================================================
# MODO MAINTENANCE
# ============================================================

def run_candidate_analysis(metadata_path: Path) -> None:
    """
    Evalúa particiones candidatas.

    Este resultado es informativo. Nunca sustituye la
    partición oficial aprobada.
    """

    print_header("ANÁLISIS INTERNO DE PARTICIONES CANDIDATAS")

    scene_counts = scene_counts_from_metadata(metadata_path)

    result = search_best_partition(
        scene_counts,
        seed=SEED,
    )

    print("Evaluación de candidatos completada.")
    print(
        "El resultado es informativo y no modifica "
        "la partición oficial aprobada."
    )

    # Conservar el resultado en memoria; no se incorpora
    # al paquete distribuible.


def generate_partition_and_folds(
    dataset_root: Path,
    approved_partition_path: Path,
) -> None:
    """Aplica la partición aprobada y genera los folds."""

    print_header("PARTICIÓN OFICIAL APROBADA")

    objects_path = dataset_root / OBJECTS_FILE

    objects = pd.read_csv(objects_path)

    scene_tokens = sorted(
        objects["scene_token"].dropna().astype(str).unique().tolist()
    )

    approved = load_json(approved_partition_path)

    partition = validate_approved_partition(
        approved,
        scene_tokens,
    )

    write_json_atomic(
        partition,
        dataset_root / SPLIT_FILE,
    )

    print("[OK] Partición oficial 5/3/2 aplicada.")
    print(f"Train: {len(partition['train'])} escenas")
    print(f"Validation: {len(partition['val'])} escenas")
    print(f"Test: {len(partition['test'])} escenas")

    print_header("GENERACIÓN DE FOLDS")

        # Las funciones de split.py reciben únicamente
    # las tres secciones de la partición oficial.
    partition_for_folds = {
        "train": partition["train"],
        "val": partition["val"],
        "test": partition["test"],
    }

    folds = generate_official_folds(
        approved_partition=partition_for_folds,
        n_splits=CV_FOLDS,
        seed=SEED,
    )

    validate_folds(
        folds,
        partition_for_folds,
    )

    write_json_atomic(
        folds,
        dataset_root / FOLDS_FILE,
    )

    print(f"[OK] {CV_FOLDS} folds generados y validados.")


def publish_staging(
    staging_root: Path,
    destination: Path,
    replace: bool = False,
) -> None:
    """
    Publica el paquete validado.

    Si el destino ya existe, exige --replace y conserva
    temporalmente una copia de respaldo para rollback.
    """

    if destination.exists() and not replace:
        raise FileExistsError(
            f"El destino ya existe: {destination}\n"
            "No se sobrescribirá. Usa --replace explícitamente "
            "si realmente deseas sustituirlo."
        )

    backup = BACKUP_ROOT / destination.name

    if backup.exists():
        shutil.rmtree(backup)

    destination.parent.mkdir(parents=True, exist_ok=True)

    moved_old = False

    try:
        if destination.exists():
            BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
            destination.rename(backup)
            moved_old = True

        staging_root.rename(destination)

    except Exception:
        if moved_old and backup.exists() and not destination.exists():
            backup.rename(destination)

        raise

    print(f"[OK] Paquete publicado en: {destination}")

    if moved_old:
        print(f"[INFO] Respaldo anterior conservado en: {backup}")


def run_maintenance(
    nuscenes_root: Path,
    approved_partition_path: Path,
    destination: Path,
    replace: bool = False,
) -> None:
    """Ejecuta el mantenimiento completo mediante staging."""

    print_header("BOOTSTRAP - MODO MAINTENANCE")

    nuscenes_root = nuscenes_root.resolve()
    destination = destination.resolve()
    approved_partition_path = approved_partition_path.resolve()

    if not nuscenes_root.is_dir():
        raise FileNotFoundError(
            f"No existe el dataset nuScenes: {nuscenes_root}"
        )

    if not approved_partition_path.is_file():
        raise FileNotFoundError(
            f"No existe la partición aprobada: "
            f"{approved_partition_path}"
        )

    if STAGING_ROOT.exists():
        shutil.rmtree(STAGING_ROOT)

    STAGING_ROOT.mkdir(parents=True, exist_ok=True)

    try:
        print_header("1. PREPARACIÓN DE DATOS")

        prepare_dataset(
            nuscenes_root=str(nuscenes_root),
            output_dir=STAGING_ROOT,
        )

        print_header("2. ANÁLISIS DE CANDIDATOS")

        run_candidate_analysis(
            STAGING_ROOT / CROP_METADATA_FILE,
        )

        print_header("3. PARTICIÓN Y FOLDS")

        generate_partition_and_folds(
            STAGING_ROOT,
            approved_partition_path,
        )

        print_header("4. GENERACIÓN DEL MANIFIESTO")

        write_manifest(STAGING_ROOT)

        print_header("5. AUDITORÍA DEL PAQUETE")

        validate_complete_package(STAGING_ROOT)

        print_header("6. PUBLICACIÓN")

        publish_staging(
            STAGING_ROOT,
            destination,
            replace=replace,
        )

        print_header("MANTENIMIENTO COMPLETADO")
        print(f"Paquete publicado: {destination}")

    except Exception:
        print("\n[ERROR] El mantenimiento no pudo completarse.")
        print(
            "El paquete de destino no se publica si las "
            "validaciones fallan."
        )
        raise

    finally:
        if STAGING_ROOT.exists():
            shutil.rmtree(STAGING_ROOT)


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Orquestador del subsistema Data Preparation."
    )

    subparsers = parser.add_subparsers(
        dest="mode",
        required=True,
    )

    audit_parser = subparsers.add_parser(
        "audit",
        help="Auditar un paquete existente sin modificarlo.",
    )

    audit_parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATA_ROOT,
        help="Directorio del paquete que se auditará.",
    )

    maintenance_parser = subparsers.add_parser(
        "maintenance",
        help="Preparar y publicar una nueva versión del paquete.",
    )

    maintenance_parser.add_argument(
        "--nuscenes-root",
        type=Path,
        required=True,
        help="Directorio de origen de nuScenes mini.",
    )

    maintenance_parser.add_argument(
        "--approved-partition",
        type=Path,
        default=APPROVED_PARTITION_PATH,
        help="JSON con la partición oficial aprobada.",
    )

    maintenance_parser.add_argument(
        "--destination",
        type=Path,
        default=DATASET_ROOT,
        help="Directorio donde se publicará el paquete.",
    )

    maintenance_parser.add_argument(
        "--replace",
        action="store_true",
        help="Permite reemplazar un paquete existente.",
    )

    args = parser.parse_args()

    try:
        if args.mode == "audit":
            audit_existing_package(args.dataset_dir)

        elif args.mode == "maintenance":
            run_maintenance(
                nuscenes_root=args.nuscenes_root,
                approved_partition_path=args.approved_partition,
                destination=args.destination,
                replace=args.replace,
            )

    except Exception as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
