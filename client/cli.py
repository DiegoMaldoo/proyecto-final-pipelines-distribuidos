
"""
Interfaz de línea de comandos para el sistema distribuido.

Comandos:
- submit: enviar un trabajo individual.
- grid: enviar una búsqueda de hiperparámetros.
- status: consultar el estado de un trabajo.
- result: consultar el resultado de un trabajo.
- list: listar los trabajos registrados.
- baseline: medir el baseline secuencial (se ejecuta dentro del contenedor).
- benchmark: medir la reducción de tiempo contra el baseline secuencial.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import grpc
from google.protobuf.json_format import MessageToDict

from client.api import (
    submit_job,
    submit_grid,
    get_job_status,
    get_result,
    list_jobs,
)
from client.benchmark import obtener_baseline, run_benchmark
from shared.constants import COORDINATOR_PORT, DEFAULT_SEED


DEFAULT_ADDR = f"localhost:{COORDINATOR_PORT}"


def _parse_json(value: str) -> dict:
    """Interpreta un objeto JSON recibido como argumento."""
    try:
        data = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f"JSON inválido: {exc}"
        ) from exc

    if not isinstance(data, dict):
        raise argparse.ArgumentTypeError(
            "La configuración debe ser un objeto JSON."
        )

    return data


def _message_to_dict(message) -> dict:
    """Convierte un mensaje protobuf a un diccionario."""
    return MessageToDict(
        message,
        preserving_proto_field_name=True,
    )


def _print_json(data) -> None:
    """Imprime información con formato JSON."""
    print(json.dumps(data, indent=2, ensure_ascii=False))


def _make_reset_hook(reset_cmd, addr, timeout_s=90, poll_s=2):
    """
    Construye la función que limpia el coordinador entre repeticiones.

    Ejecuta reset_cmd, espera a que el coordinador vuelva a responder y
    comprueba que no conserva trabajos. Devuelve None si no hay comando.
    """
    if not reset_cmd:
        return None

    def hook():
        subprocess.run(reset_cmd, shell=True, check=True)

        intentos = max(1, int(timeout_s / poll_s))
        for _ in range(intentos):
            try:
                jobs = list_jobs(addr)
            except grpc.RpcError:
                time.sleep(poll_s)
                continue

            if jobs:
                raise RuntimeError(
                    f"El coordinador no quedó limpio: conserva {len(jobs)} "
                    "trabajos. Revisa que --reset-cmd borre state/."
                )
            return

        raise RuntimeError(
            f"El coordinador no respondió en {timeout_s} s después de "
            "ejecutar --reset-cmd."
        )

    return hook


def build_parser() -> argparse.ArgumentParser:
    """Construye el parser principal y sus subcomandos."""
    parser = argparse.ArgumentParser(
        prog="client",
        description="Cliente CLI del sistema distribuido de entrenamiento.",
    )

    parser.add_argument(
        "--addr",
        default=DEFAULT_ADDR,
        help=f"Dirección del coordinador (default: {DEFAULT_ADDR}).",
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # ---------------------------------------------------------
    # SUBMIT
    # ---------------------------------------------------------
    submit_parser = subparsers.add_parser(
        "submit",
        help="Enviar un trabajo individual.",
    )

    submit_parser.add_argument(
        "--model",
        required=True,
        choices=["LINEAR", "MLP", "CNN"],
        help="Tipo de modelo.",
    )

    submit_parser.add_argument(
        "--config",
        required=True,
        type=_parse_json,
        help='Configuración JSON. Ejemplo: \'{"alpha": 0.1}\'.',
    )

    submit_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semilla de reproducibilidad (default: {DEFAULT_SEED}).",
    )

    # ---------------------------------------------------------
    # GRID
    # ---------------------------------------------------------
    grid_parser = subparsers.add_parser(
        "grid",
        help="Enviar una búsqueda de hiperparámetros.",
    )

    grid_parser.add_argument(
        "--model",
        required=True,
        choices=["LINEAR", "MLP", "CNN"],
        help="Tipo de modelo.",
    )

    grid_parser.add_argument(
        "--base-config",
        required=True,
        type=_parse_json,
        help="Configuración base en JSON.",
    )

    grid_parser.add_argument(
        "--param-grid",
        required=True,
        type=_parse_json,
        help="Parámetros a explorar en formato JSON.",
    )

    grid_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Semilla de reproducibilidad (default: {DEFAULT_SEED}).",
    )

    # ---------------------------------------------------------
    # STATUS
    # ---------------------------------------------------------
    status_parser = subparsers.add_parser(
        "status",
        help="Consultar el estado de un trabajo.",
    )

    status_parser.add_argument(
        "job_id",
        help="Identificador del trabajo.",
    )

    # ---------------------------------------------------------
    # RESULT
    # ---------------------------------------------------------
    result_parser = subparsers.add_parser(
        "result",
        help="Consultar el resultado de un trabajo.",
    )

    result_parser.add_argument(
        "job_id",
        help="Identificador del trabajo.",
    )

    # ---------------------------------------------------------
    # LIST
    # ---------------------------------------------------------
    subparsers.add_parser(
        "list",
        help="Listar todos los trabajos registrados.",
    )

    # ---------------------------------------------------------
    # BASELINE
    # ---------------------------------------------------------
    baseline_parser = subparsers.add_parser(
        "baseline",
        help="Medir el baseline secuencial y guardarlo en un JSON.",
    )

    baseline_parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Mediciones independientes del baseline (default: 3).",
    )

    baseline_parser.add_argument(
        "--output",
        required=True,
        help="JSON donde se guardan las mediciones (se reutiliza con "
             "benchmark --baseline-file). Si ya existe, solo mide las que faltan.",
    )

    # ---------------------------------------------------------
    # BENCHMARK
    # ---------------------------------------------------------
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Medir la reducción de tiempo contra el baseline.",
    )

    benchmark_parser.add_argument(
        "--nodes",
        type=int,
        required=True,
        choices=[1, 2, 4],
        help="Workers conectados durante la medición.",
    )

    benchmark_parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Repeticiones independientes (default: 3).",
    )

    benchmark_parser.add_argument(
        "--reset-cmd",
        default=None,
        help=(
            "Comando de shell que deja el coordinador sin estado. Se ejecuta "
            "antes de cada corrida distribuida. Obligatorio si --repeats > 1."
        ),
    )

    benchmark_parser.add_argument(
        "--output",
        default=None,
        help="Archivo JSON donde guardar el resumen completo.",
    )

    benchmark_parser.add_argument(
        "--baseline-file",
        default=None,
        help=(
            "JSON donde guardar y reutilizar el baseline. La primera vez lo "
            "mide; los escenarios siguientes (otro --nodes) lo reutilizan."
        ),
    )

    return parser


def execute_command(args) -> int:
    """Ejecuta el subcomando seleccionado."""

    if args.command == "submit":
        job_id, already_existed = submit_job(
            addr=args.addr,
            model_type=args.model,
            config=args.config,
            seed=args.seed,
        )

        _print_json({
            "job_id": job_id,
            "already_existed": already_existed,
        })

    elif args.command == "grid":
        grid_id = submit_grid(
            addr=args.addr,
            model_type=args.model,
            base_config=args.base_config,
            param_grid=args.param_grid,
            seed=args.seed,
        )

        _print_json({
            "grid_id": grid_id,
        })

    elif args.command == "status":
        status = get_job_status(args.addr, args.job_id)
        _print_json(_message_to_dict(status))

    elif args.command == "result":
        result = get_result(args.addr, args.job_id)
        _print_json(_message_to_dict(result))

    elif args.command == "list":
        jobs = list_jobs(args.addr)
        _print_json([
            _message_to_dict(job)
            for job in jobs
        ])

    elif args.command == "baseline":
        tiempos = [
            obtener_baseline(indice, args.output)["elapsed_seconds"]
            for indice in range(args.repeats)
        ]

        _print_json({
            "repeats": args.repeats,
            "elapsed_seconds": tiempos,
            "average_seconds": sum(tiempos) / len(tiempos),
            "output": args.output,
        })

    elif args.command == "benchmark":
        summary = run_benchmark(
            addr=args.addr,
            nodes=args.nodes,
            repeats=args.repeats,
            reset_hook=_make_reset_hook(args.reset_cmd, args.addr),
            baseline_file=args.baseline_file,
        )

        if args.output:
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        _print_json({
            key: summary[key]
            for key in (
                "nodes",
                "repeats",
                "average_baseline_seconds",
                "average_distributed_seconds",
                "average_reduction_percent",
                "std_reduction_percent",
                "all_metrics_within_tolerance",
            )
        })

    return 0


def main(argv=None) -> int:
    """Punto de entrada del CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        return execute_command(args)

    except (ValueError, argparse.ArgumentTypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    except (RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    except grpc.RpcError as exc:
        print(
            f"Error de comunicación gRPC: {exc.code().name}: "
            f"{exc.details()}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
