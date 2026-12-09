"""Constantes compartidas. Solo Diego M (Lider) modifica este archivo, via Pull Request."""

# --- Datos / reproducibilidad ---
DATASET_VERSION = "nuscenes-mini-v1"
DEFAULT_SEED = 42

# --- Modelos soportados (cualquier otro => INVALID_ARGUMENT) ---
MODEL_LINEAR = "LINEAR"
MODEL_MLP = "MLP"
MODEL_CNN = "CNN"
SUPPORTED_MODELS = (MODEL_LINEAR, MODEL_MLP, MODEL_CNN)

# --- Timeout (plazo maximo por trabajo, en segundos) segun modelo ---
JOB_TIMEOUT_S = {MODEL_LINEAR: 180, MODEL_MLP: 300, MODEL_CNN: 900}

# --- Bulkhead: trabajos simultaneos por worker segun modelo ---
WORKER_CAPACITY = {MODEL_LINEAR: 2, MODEL_MLP: 2, MODEL_CNN: 1}

# --- Heartbeat / health check ---
HEARTBEAT_INTERVAL_S = 2
HEARTBEAT_MISSED_LIMIT = 3          # 3 avisos seguidos perdidos => worker caido

# --- Retry con backoff + jitter ---
RETRY_MAX_ATTEMPTS = 5
RETRY_BASE_DELAY_S = 0.5
RETRY_MAX_DELAY_S = 8.0
RETRY_JITTER = 0.25                 # +/- 25 %
JOB_MAX_ATTEMPTS = 3                # reasignaciones antes de marcar FAILED

# --- Circuit Breaker (patron recomendado) ---
BREAKER_FAILURE_THRESHOLD = 3
BREAKER_RESET_TIMEOUT_S = 30

# --- Red ---
COORDINATOR_PORT = 50051
DASHBOARD_PORT = 8080

# --- Rutas (relativas a la raiz del repo, o montadas en Docker) ---
# El paquete de datos que genera data_prep vive en data/<DATASET_VERSION>/.
DATA_DIR = "data"
DATASET_DIR = f"{DATA_DIR}/{DATASET_VERSION}"
OBJECTS_CSV = f"{DATASET_DIR}/objetos.csv"
CROPS_NPY = f"{DATASET_DIR}/recortes.npy"
CROP_METADATA_CSV = f"{DATASET_DIR}/recortes_metadata.csv"
SPLIT_JSON = f"{DATASET_DIR}/particion_escenas.json"
FOLDS_JSON = f"{DATASET_DIR}/folds.json"
MANIFEST_JSON = f"{DATASET_DIR}/manifest.json"
RESULTS_DIR = "results"             # <job_id>/model.pkl|pt, <job_id>/metrics.json
CHECKPOINTS_DIR = "checkpoints"     # <job_id>/ckpt.pt
STATE_DIR = "state"                 # estado de la cola del coordinador en disco

# --- Tarea propuesta (misma para todos los equipos) ---
TARGET_COLUMN = "num_lidar_pts"
CNN_CLASSES = ("vehiculo", "peaton", "otros")

# --- Criterio para elegir el mejor trabajo de un grid search ---
# (nombre de la metrica en VALIDACION, True si mayor es mejor).
# Los pipelines deben devolver esa clave exacta en "metrics".
BEST_METRIC = {
    MODEL_LINEAR: ("val_rmse", False),
    MODEL_MLP: ("val_rmse", False),
    MODEL_CNN: ("val_balanced_accuracy", True),
}
