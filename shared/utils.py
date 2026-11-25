"""Utilidades compartidas: job_id determinista (SHA-256) y escritura atomica.

Solo Diego M (Lider) modifica este archivo, via Pull Request.
"""
import hashlib
import json
import os
import random
import tempfile
from typing import Any, Dict


def canonical_json(obj: Any) -> str:
    """JSON canonico: claves ordenadas y sin espacios. Mismo dict => mismo texto."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_job_id(model_type: str, config: Dict[str, Any],
                   dataset_version: str, seed: int) -> str:
    """job_id determinista = SHA-256(tipo de modelo, config, version de datos, semilla).

    El mismo trabajo SIEMPRE produce el mismo job_id (clave de la idempotencia).
    """
    payload = canonical_json({
        "model_type": str(model_type).upper(),
        "config": config,
        "dataset_version": dataset_version,
        "seed": int(seed),
    })
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_write_bytes(path: str, data: bytes) -> None:
    """Escribe a un archivo temporal en la misma carpeta y lo renombra al terminar.

    Nadie puede leer un resultado a medias: os.replace es atomico.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def atomic_write_text(path: str, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, sort_keys=True, indent=2))


def set_global_seed(seed: int) -> None:
    """Fija semillas de random/numpy/torch (si estan instalados) para reproducibilidad."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
