
"""
Baseline secuencial para el benchmark del proyecto.

Ejecuta los trabajos de referencia en un solo proceso, sin gRPC
ni distribución entre workers.

Los resultados y checkpoints se guardan en directorios separados
de los utilizados por el sistema distribuido.
"""

from copy import deepcopy
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from pipelines.base import get_pipeline
from shared.constants import DATASET_VERSION
from shared.utils import compute_job_id

from client.reference_set import reference_jobs


def run_baseline(jobs: list[dict] | None = None) -> dict:
    """
    Ejecuta secuencialmente un conjunto de trabajos.

    Args:
        jobs: trabajos a ejecutar. Si se omite, utiliza los 34
              trabajos definidos en reference_jobs().

    Returns:
        Diccionario con:
            run_id: identificador de esta ejecución.
            nodes: número de procesos de entrenamiento (1).
            total_jobs: trabajos solicitados.
            completed_jobs: trabajos completados.
            elapsed_seconds: tiempo total de pared.
            results: métricas y tiempos individuales.
    """
    if jobs is None:
        jobs = reference_jobs()

    if not jobs:
        raise ValueError("El conjunto de trabajos está vacío.")

    run_id = uuid4().hex

    # Directorios independientes para esta ejecución del baseline.
    results_root = str(Path("results") / "baseline" / run_id)
    checkpoints_root = str(Path("checkpoints") / "baseline" / run_id)

    results = []
    total_start = perf_counter()

    for index, job in enumerate(jobs, start=1):
        model_type = job["model_type"]
        config = deepcopy(job["config"])
        seed = int(job["seed"])

        # Identificador determinista según modelo, configuración,
        # versión del dataset y semilla.
        job_id = compute_job_id(
            model_type,
            config,
            DATASET_VERSION,
            seed,
        )

        # Separar archivos del baseline de los del sistema distribuido.
        config["results_dir"] = results_root
        config["checkpoints_dir"] = checkpoints_root

        print(
            f"[BASELINE] Trabajo {index}/{len(jobs)}: "
            f"{model_type} | job_id={job_id}"
        )

        pipeline_class = get_pipeline(model_type)
        pipeline = pipeline_class(
            config=config,
            seed=seed,
            job_id=job_id,
        )

        job_start = perf_counter()

        try:
            output = pipeline.run()
        except Exception as exc:
            elapsed = perf_counter() - job_start
            raise RuntimeError(
                f"Falló el trabajo {index}/{len(jobs)} "
                f"({model_type}, job_id={job_id}) "
                f"después de {elapsed:.2f} segundos."
            ) from exc

        job_elapsed = perf_counter() - job_start

        results.append({
            "job_id": job_id,
            "model_type": model_type,
            "config": deepcopy(job["config"]),
            "seed": seed,
            "elapsed_seconds": job_elapsed,
            "train_seconds": output.get("train_seconds"),
            "metrics": output.get("metrics", {}),
            "model_path": output.get("model_path"),
        })

        print(
            f"[BASELINE] Completado: {model_type} | "
            f"{job_elapsed:.2f} segundos"
        )

    total_elapsed = perf_counter() - total_start

    return {
        "run_id": run_id,
        "nodes": 1,
        "total_jobs": len(jobs),
        "completed_jobs": len(results),
        "elapsed_seconds": total_elapsed,
        "results": results,
    }
