
"""
Benchmark del sistema distribuido.

Compara el baseline secuencial con la ejecución mediante grids
distribuidos en 1, 2 o 4 workers.

IMPORTANTE:
- Los workers y el coordinador deben estar levantados previamente.
- La limpieza del estado distribuido es responsabilidad del operador.
- No se modifica Docker ni se eliminan directorios automáticamente.
"""

import json
import math
import os
from pathlib import Path
from statistics import mean, stdev, pstdev
from time import perf_counter

from client.api import submit_grid, wait_for_grid
from client.baseline import run_baseline
from client.reference_set import reference_grids
from proto import training_service_pb2 as pb
from shared.constants import BEST_METRIC


# Tolerancia relativa propuesta por el coordinador.
# Pendiente de confirmación con el equipo.
METRIC_RELATIVE_TOLERANCE = 1e-3


def reduction_percent(t_base: float, t_dist: float) -> float:
    """
    Calcula la reducción porcentual del tiempo distribuido
    respecto al baseline secuencial.
    """
    if t_base <= 0:
        raise ValueError("t_base debe ser mayor que cero.")

    if t_dist < 0:
        raise ValueError("t_dist no puede ser negativo.")

    return ((t_base - t_dist) / t_base) * 100.0


def _parse_metrics(metrics_json: str) -> dict:
    """Convierte metrics_json del protobuf a un diccionario."""
    try:
        metrics = json.loads(metrics_json)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"No se pudieron interpretar las métricas: {metrics_json!r}"
        ) from exc

    if not isinstance(metrics, dict):
        raise ValueError("Las métricas deben ser un objeto JSON.")

    return metrics


def _compare_values(reference, distributed, path="metrics") -> list[dict]:
    """
    Compara recursivamente métricas numéricas, incluyendo matrices
    de confusión representadas como listas.

    Devuelve las diferencias encontradas.
    """
    differences = []

    if isinstance(reference, dict) and isinstance(distributed, dict):
        if set(reference) != set(distributed):
            differences.append({
                "metric": path,
                "reason": "different_keys",
                "baseline_keys": sorted(reference),
                "distributed_keys": sorted(distributed),
            })
            return differences

        for key in reference:
            differences.extend(
                _compare_values(
                    reference[key],
                    distributed[key],
                    f"{path}.{key}",
                )
            )

    elif isinstance(reference, list) and isinstance(distributed, list):
        if len(reference) != len(distributed):
            differences.append({
                "metric": path,
                "reason": "different_lengths",
                "baseline_length": len(reference),
                "distributed_length": len(distributed),
            })
            return differences

        for index, (ref_value, dist_value) in enumerate(
            zip(reference, distributed)
        ):
            differences.extend(
                _compare_values(
                    ref_value,
                    dist_value,
                    f"{path}[{index}]",
                )
            )

    elif (
        isinstance(reference, (int, float))
        and not isinstance(reference, bool)
        and isinstance(distributed, (int, float))
        and not isinstance(distributed, bool)
    ):
        ref_value = float(reference)
        dist_value = float(distributed)

        if not math.isfinite(ref_value) or not math.isfinite(dist_value):
            equal = ref_value == dist_value
            relative_error = 0.0 if equal else float("inf")
        else:
            denominator = max(abs(ref_value), 1e-12)
            relative_error = abs(ref_value - dist_value) / denominator
            equal = relative_error <= METRIC_RELATIVE_TOLERANCE

        if not equal:
            differences.append({
                "metric": path,
                "baseline": reference,
                "distributed": distributed,
                "relative_error": relative_error,
                "tolerance": METRIC_RELATIVE_TOLERANCE,
            })

    elif reference != distributed:
        differences.append({
            "metric": path,
            "reason": "different_values",
            "baseline": reference,
            "distributed": distributed,
        })

    return differences


def _compare_results(baseline_results: list[dict],
                     distributed_results: list) -> dict:
    """Compara los resultados por job_id."""
    baseline_by_id = {
        result["job_id"]: result
        for result in baseline_results
    }

    distributed_by_id = {
        result.job_id: result
        for result in distributed_results
    }

    if len(baseline_by_id) != len(baseline_results):
        raise ValueError("El baseline contiene job_id duplicados.")

    if len(distributed_by_id) != len(distributed_results):
        raise ValueError("La ejecución distribuida contiene job_id duplicados.")

    baseline_ids = set(baseline_by_id)
    distributed_ids = set(distributed_by_id)

    missing = sorted(baseline_ids - distributed_ids)
    unexpected = sorted(distributed_ids - baseline_ids)

    if missing or unexpected:
        raise ValueError(
            "Los conjuntos de trabajos no coinciden. "
            f"Faltantes: {missing}; inesperados: {unexpected}"
        )

    comparisons = []
    all_differences = []

    for job_id, baseline in baseline_by_id.items():
        distributed = distributed_by_id[job_id]

        if not distributed.metrics_json:
            raise ValueError(f"El trabajo {job_id} no contiene metrics_json.")

        baseline_metrics = baseline["metrics"]
        distributed_metrics = _parse_metrics(distributed.metrics_json)

        differences = _compare_values(
            baseline_metrics,
            distributed_metrics,
        )

        comparison = {
            "job_id": job_id,
            "model_type": baseline["model_type"],
            "worker_id": distributed.worker_id,
            "baseline_metrics": baseline_metrics,
            "distributed_metrics": distributed_metrics,
            "metrics_match": not differences,
            "differences": differences,
        }

        comparisons.append(comparison)
        all_differences.extend(
            [{"job_id": job_id, **difference} for difference in differences]
        )

    return {
        "total_jobs": len(comparisons),
        "matching_jobs": sum(
            item["metrics_match"] for item in comparisons
        ),
        "mismatching_jobs": sum(
            not item["metrics_match"] for item in comparisons
        ),
        "within_tolerance": not all_differences,
        "tolerance": METRIC_RELATIVE_TOLERANCE,
        "comparisons": comparisons,
        "differences": all_differences,
    }


def _run_distributed(addr: str, nodes: int) -> dict:
    """
    Envía los tres grids y espera su finalización.

    El cronómetro comienza justo antes del primer envío y termina
    cuando el último grid ha finalizado.
    """
    grids = reference_grids()

    grid_ids = []
    grid_results = []

    start = perf_counter()

    for grid in grids:
        grid_id = submit_grid(
            addr=addr,
            model_type=grid["model_type"],
            base_config=grid["base_config"],
            param_grid=grid["param_grid"],
            seed=grid["seed"],
        )
        grid_ids.append(grid_id)

    for grid_id in grid_ids:
        result = wait_for_grid(addr, grid_id)
        grid_results.append(result)

    elapsed = perf_counter() - start

    distributed_results = [
        job_result
        for grid_result in grid_results
        for job_result in grid_result.results
    ]

    if len(distributed_results) != 34:
        raise RuntimeError(
            "La ejecución distribuida no devolvió los 34 resultados. "
            f"Recibidos: {len(distributed_results)}."
        )

    not_done = [
        result.job_id
        for result in distributed_results
        if result.state != pb.DONE
    ]

    if not_done:
        raise RuntimeError(
            f"{len(not_done)} trabajos no terminaron en DONE: "
            f"{sorted(not_done)}"
        )

    workers = sorted({
        result.worker_id
        for result in distributed_results
        if result.worker_id
    })

    if len(workers) < nodes:
        raise RuntimeError(
            f"El escenario solicitaba {nodes} workers, "
            f"pero solo {len(workers)} workers distintos ejecutaron trabajos: "
            f"{workers}"
        )

    return {
        "nodes": nodes,
        "elapsed_seconds": elapsed,
        "grid_ids": grid_ids,
        "total_jobs": len(distributed_results),
        "workers": workers,
        "worker_count": len(workers),
        "results": distributed_results,
    }


def _obtener_baseline(indice: int, baseline_file) -> dict:
    """
    Devuelve la medición de baseline número `indice`.

    Sin baseline_file, la mide. Con baseline_file, reutiliza la guardada
    en el archivo y, si todavía no existe, la mide y la guarda. Así el
    baseline se mide una sola vez y lo comparten los escenarios de 1, 2
    y 4 nodos.
    """
    if baseline_file is None:
        return run_baseline()

    path = Path(baseline_file)
    runs = []
    if path.exists():
        runs = json.loads(path.read_text(encoding="utf-8")).get("runs", [])

    if indice < len(runs):
        print(f"[BENCHMARK] Reutilizando baseline {indice + 1} de {path}")
        return runs[indice]

    baseline = run_baseline()

    # Solo se guarda un baseline completo.
    if baseline["completed_jobs"] == 34:
        runs.append(baseline)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporal = path.with_name(path.name + ".tmp")
        temporal.write_text(
            json.dumps({"runs": runs}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(temporal, path)

    return baseline


def run_benchmark(
    addr: str,
    nodes: int,
    repeats: int = 3,
    reset_hook=None,
    baseline_file=None,
) -> dict:
    """
    Ejecuta y resume las repeticiones del benchmark.

    Args:
        addr: dirección del coordinador, por ejemplo localhost:50051.
        nodes: cantidad de workers esperada (1, 2 o 4).
        repeats: número de repeticiones independientes.
        reset_hook: función sin argumentos que deja el coordinador sin
            trabajos. Se llama antes de cada ejecución distribuida,
            porque la idempotencia haría que un grid ya ejecutado
            devolviera sus resultados guardados sin volver a entrenar.
            Es obligatoria si repeats > 1.
        baseline_file: archivo JSON donde guardar y reutilizar los
            baselines, para medirlos una sola vez entre escenarios.
    """
    if nodes not in (1, 2, 4):
        raise ValueError("nodes debe ser 1, 2 o 4.")

    if repeats < 1:
        raise ValueError("repeats debe ser al menos 1.")

    if not addr:
        raise ValueError("La dirección del coordinador no puede estar vacía.")

    if repeats > 1 and reset_hook is None:
        raise ValueError(
            "Con varias repeticiones se necesita reset_hook (--reset-cmd): "
            "sin limpiar el estado, la idempotencia devuelve los resultados "
            "guardados y el tiempo medido no es real."
        )

    repetitions = []

    for repetition in range(1, repeats + 1):
        print(f"\n[BENCHMARK] Repetición {repetition}/{repeats}")

        # Baseline secuencial.
        print("[BENCHMARK] Ejecutando baseline...")
        baseline = _obtener_baseline(repetition - 1, baseline_file)

        if baseline["completed_jobs"] != 34:
            raise RuntimeError(
                "El baseline no completó los 34 trabajos."
            )

        # Estado limpio: que el coordinador no reutilice resultados.
        if reset_hook is not None:
            print("[BENCHMARK] Limpiando el estado del coordinador...")
            reset_hook()

        # Ejecución distribuida.
        print(f"[BENCHMARK] Ejecutando con {nodes} workers...")
        distributed = _run_distributed(addr, nodes)

        # Comparación de métricas por job_id.
        comparison = _compare_results(
            baseline["results"],
            distributed["results"],
        )

        t_base = baseline["elapsed_seconds"]
        t_dist = distributed["elapsed_seconds"]

        reduction = reduction_percent(t_base, t_dist)

        repetition_result = {
            "repetition": repetition,
            "nodes": nodes,
            "baseline_seconds": t_base,
            "distributed_seconds": t_dist,
            "reduction_percent": reduction,
            "baseline_run_id": baseline["run_id"],
            "grid_ids": distributed["grid_ids"],
            "worker_ids": distributed["workers"],
            "worker_count": distributed["worker_count"],
            "comparison": comparison,
        }

        repetitions.append(repetition_result)

        print(
            f"[BENCHMARK] T_base={t_base:.2f}s | "
            f"T_dist={t_dist:.2f}s | "
            f"Reducción={reduction:.2f}%"
        )

    reductions = [
        result["reduction_percent"]
        for result in repetitions
    ]

    distributed_times = [
        result["distributed_seconds"]
        for result in repetitions
    ]

    baseline_times = [
        result["baseline_seconds"]
        for result in repetitions
    ]

    deviation = stdev if repeats > 1 else pstdev

    return {
        "nodes": nodes,
        "repeats": repeats,
        "average_baseline_seconds": mean(baseline_times),
        "average_distributed_seconds": mean(distributed_times),
        "average_reduction_percent": mean(reductions),
        "std_reduction_percent": deviation(reductions),
        "std_baseline_seconds": deviation(baseline_times),
        "std_distributed_seconds": deviation(distributed_times),
        "all_metrics_within_tolerance": all(
            result["comparison"]["within_tolerance"]
            for result in repetitions
        ),
        "repetitions": repetitions,
    }
