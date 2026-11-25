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
JOB_TIMEOUT_S = {MODEL_LINEAR: 60, MODEL_MLP: 300, MODEL_CNN: 900}

# --- Bulkhead: trabajos simultaneos por worker segun modelo ---
WORKER_CAPACITY = {MODEL_LINEAR: 4, MODEL_MLP: 2, MODEL_CNN: 1}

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
DATA_DIR = "data"                   # objetos.csv, recortes.npy, particion_escenas.json
OBJECTS_CSV = "data/objetos.csv"
CROPS_NPY = "data/recortes.npy"
SPLIT_JSON = "data/particion_escenas.json"
RESULTS_DIR = "results"             # <job_id>/model.pkl|pt, <job_id>/metrics.json
CHECKPOINTS_DIR = "checkpoints"     # <job_id>/ckpt.pt
STATE_DIR = "state"                 # estado de la cola del coordinador en disco

# --- Tarea propuesta (misma para todos los equipos) ---
TARGET_COLUMN = "num_lidar_pts"
CNN_CLASSES = ("vehiculo", "peaton", "otros")
