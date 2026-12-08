
"""
Cliente gRPC para comunicarse con el coordinador.

Responsabilidades:
- Enviar trabajos individuales.
- Enviar grid searches.
- Consultar estados, resultados y trabajos registrados.
- Esperar la finalización de un grid search.
- Reutilizar el retry con backoff y jitter del módulo worker.
"""

import json
import time

import grpc

from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc

from shared.constants import (
    DATASET_VERSION,
    DEFAULT_SEED,
)
from shared.utils import canonical_json
from worker.retry import retry_with_backoff


DEFAULT_RPC_TIMEOUT_S = 30.0


def _model_type_to_enum(model_type: str) -> int:
    """Convierte LINEAR, MLP o CNN al enum protobuf."""
    try:
        return pb.ModelType.Value(str(model_type).upper())
    except ValueError as exc:
        raise ValueError(
            f"Modelo no soportado: {model_type!r}. "
            "Modelos válidos: LINEAR, MLP, CNN."
        ) from exc


def _rpc(addr: str, method_name: str, request, timeout: float = DEFAULT_RPC_TIMEOUT_S):
    """
    Ejecuta una llamada RPC con reintentos para errores transitorios.

    Cada llamada administra su propio canal para evitar mantener
    conexiones abiertas accidentalmente.
    """
    if not addr:
        raise ValueError("La dirección del coordinador no puede estar vacía.")

    channel = grpc.insecure_channel(addr)

    try:
        stub = pb_grpc.CoordinatorStub(channel)
        method = getattr(stub, method_name)

        return retry_with_backoff(
            lambda: method(request, timeout=timeout)
        )
    finally:
        channel.close()


def submit_job(
    addr: str,
    model_type: str,
    config: dict,
    seed: int = DEFAULT_SEED,
) -> tuple[str, bool]:
    """
    Envía un trabajo individual al coordinador.

    Returns:
        (job_id, already_existed)
    """
    if not isinstance(config, dict):
        raise ValueError("config debe ser un diccionario.")

    request = pb.SubmitJobRequest(
        spec=pb.JobSpec(
            model_type=_model_type_to_enum(model_type),
            config_json=canonical_json(config),
            dataset_version=DATASET_VERSION,
            seed=int(seed),
        )
    )

    response = _rpc(addr, "SubmitJob", request)

    return response.job_id, response.already_existed


def submit_grid(
    addr: str,
    model_type: str,
    base_config: dict,
    param_grid: dict,
    seed: int = DEFAULT_SEED,
) -> str:
    """
    Envía un grid search al coordinador.

    Returns:
        grid_id
    """
    if not isinstance(base_config, dict):
        raise ValueError("base_config debe ser un diccionario.")

    if not isinstance(param_grid, dict) or not param_grid:
        raise ValueError("param_grid debe ser un diccionario no vacío.")

    request = pb.GridSearchRequest(
        model_type=_model_type_to_enum(model_type),
        base_config_json=canonical_json(base_config),
        param_grid_json=canonical_json(param_grid),
        dataset_version=DATASET_VERSION,
        seed=int(seed),
    )

    response = _rpc(addr, "SubmitGridSearch", request)

    return response.grid_id


def get_job_status(addr: str, job_id: str):
    """Consulta el estado de un trabajo."""
    if not job_id:
        raise ValueError("job_id no puede estar vacío.")

    request = pb.GetJobStatusRequest(job_id=job_id)
    return _rpc(addr, "GetJobStatus", request)


def get_result(addr: str, job_id: str):
    """Obtiene el resultado de un trabajo."""
    if not job_id:
        raise ValueError("job_id no puede estar vacío.")

    request = pb.GetResultRequest(job_id=job_id)
    return _rpc(addr, "GetResult", request)


def get_grid_result(addr: str, grid_id: str):
    """Consulta el resultado actual de un grid search."""
    if not grid_id:
        raise ValueError("grid_id no puede estar vacío.")

    request = pb.GetGridResultRequest(grid_id=grid_id)
    return _rpc(addr, "GetGridResult", request)


def wait_for_grid(
    addr: str,
    grid_id: str,
    poll_s: float = 2,
):
    """
    Consulta periódicamente un grid hasta que termine.

    Returns:
        Mensaje protobuf GridResult.

    Nota:
        No establece un límite total de espera. Los errores RPC
        no transitorios se propagan al llamador.
    """
    if poll_s <= 0:
        raise ValueError("poll_s debe ser mayor que cero.")

    while True:
        result = get_grid_result(addr, grid_id)

        if result.finished:
            return result

        time.sleep(poll_s)


def list_jobs(addr: str):
    """Devuelve los estados de todos los trabajos registrados."""
    request = pb.ListJobsRequest()
    response = _rpc(addr, "ListJobs", request)

    return list(response.jobs)
