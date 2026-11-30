
"""Configuración del subsistema Data Preparation.

Las constantes generales del proyecto se importan desde shared/constants.py.
Este archivo contiene únicamente parámetros específicos del procesamiento
y las rutas del paquete de datos.
"""

from pathlib import Path

from shared.constants import (
    DATA_DIR,
    DATASET_VERSION,
    DEFAULT_SEED,
    CNN_CLASSES,
)


# ============================================================
# RUTAS
# ============================================================

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = REPOSITORY_ROOT / DATA_DIR

# Directorio definitivo del paquete de datos.
DATASET_ROOT = DATA_ROOT / DATASET_VERSION


# ============================================================
# DATASET
# ============================================================

NUSCENES_VERSION = "v1.0-mini"
SEED = DEFAULT_SEED

CROP_SIZE = 64
CROP_CHANNELS = 3
CROP_DTYPE = "uint8"

CLASSES = tuple(CNN_CLASSES)


# ============================================================
# PARTICIONES
# ============================================================

EXPECTED_SCENE_COUNT = 10

TRAIN_SCENES = 5
VAL_SCENES = 3
TEST_SCENES = 2

CV_FOLDS = 4
CV_VALIDATION_SCENES = 2

CANDIDATE_SPLITS = (
    (5, 3, 2),
    (7, 1, 2),
    (6, 2, 2),
)


# ============================================================
# VALIDACIÓN Y EXPERIMENTACIÓN
# ============================================================

MIN_EXAMPLES_PER_CLASS = 500

CLASS_WEIGHTS = {
    "vehiculo": 0.40,
    "peaton": 0.40,
    "otros": 0.20,
}


# ============================================================
# ARCHIVOS DEL PAQUETE
# ============================================================

OBJECTS_FILE = "objetos.csv"
CROPS_FILE = "recortes.npy"
CROP_METADATA_FILE = "recortes_metadata.csv"
SPLIT_FILE = "particion_escenas.json"
FOLDS_FILE = "folds.json"
MANIFEST_FILE = "manifest.json"


# ============================================================
# ESTRUCTURA ESPERADA DE LOS RECORTES
# ============================================================

EXPECTED_CROP_SHAPE = (
    CROP_SIZE,
    CROP_SIZE,
    CROP_CHANNELS,
)
