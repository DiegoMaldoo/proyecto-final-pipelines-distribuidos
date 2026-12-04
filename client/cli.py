
"""
Interfaz de línea de comandos para el sistema distribuido.

Comandos:
- submit: enviar un trabajo individual.
- grid: enviar una búsqueda de hiperparámetros.
- status: consultar el estado de un trabajo.
- result: consultar el resultado de un trabajo.
- list: listar los trabajos registrados.
"""

import argparse
import json
import sys

import grpc
from google.protobuf.json_format import MessageToDict

from client.api import (
    submit_job,
    submit_grid,
    get_job_status,
    get_result,
    list_jobs,
)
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

    except grpc.RpcError as exc:
        print(
            f"Error de comunicación gRPC: {exc.code().name}: "
            f"{exc.details()}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
