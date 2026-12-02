"""Agente principal del worker: registro, heartbeat en hilo aparte, PullJob y ReportResult."""
import json
import logging
import os
import socket
import threading
import time
from typing import Optional, Set

import grpc

from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc
from shared.constants import HEARTBEAT_INTERVAL_S, WORKER_CAPACITY
from worker.breaker import CircuitBreaker, CircuitBreakerOpenError
from worker.executor import BulkheadPool, execute_job
from worker.retry import is_transient_error, retry_with_backoff

logger = logging.getLogger(__name__)


def _model_names_to_enums(model_names) -> list:
    enums = []
    for name in model_names:
        try:
            enums.append(pb.ModelType.Value(name))
        except ValueError:
            continue
    return enums

def _register_with_coordinator(stub, reg_req, stop_event, wait_s: float = 2.0):
    """Reintenta el registro hasta lograrlo: el worker puede arrancar antes que el coordinador."""
    while not stop_event.is_set():
        try:
            return retry_with_backoff(lambda: stub.RegisterWorker(reg_req, timeout=5.0))
        except grpc.RpcError as exc:
            if not is_transient_error(exc):
                raise
            logger.warning("No se pudo registrar (%s); reintentando en %.0fs",
                           exc.code(), wait_s)
            stop_event.wait(wait_s)
    return None


def _heartbeat_loop(
    stub: pb_grpc.CoordinatorStub,
    worker_id: str,
    interval_s: float,
    ready_event: threading.Event,
    stop_event: threading.Event,
    running_jobs: Set[str],
    jobs_lock: threading.Lock,
    reg_req: Optional[pb.RegisterWorkerRequest] = None,
) -> None:
    while not stop_event.is_set():
        with jobs_lock:
            current_jobs = sorted(running_jobs)
        req = pb.HeartbeatRequest(
            worker_id=worker_id,
            ready=ready_event.is_set(),
            running_job_ids=current_jobs,
            cpu_percent=0.0,
            mem_percent=0.0,
        )
        try:
            resp = stub.Heartbeat(req, timeout=5.0)
            if not resp.ack and reg_req is not None:
                # El coordinador no nos reconoce (nos dio por caidos o se reinicio):
                # hay que registrarse de nuevo o nunca volveremos a recibir trabajo.
                logger.warning("El coordinador no reconoce a %s; registrando de nuevo",
                               worker_id)
                _register_with_coordinator(stub, reg_req, stop_event)
        except grpc.RpcError as exc:
            logger.warning("Heartbeat fallo para %s: %s", worker_id, exc.code())
        stop_event.wait(interval_s)


def _run_assignment(
    stub: pb_grpc.CoordinatorStub,
    worker_id: str,
    assignment: pb.JobAssignment,
    pool: BulkheadPool,
    model_type_name: str,
    running_jobs: Set[str],
    jobs_lock: threading.Lock,
) -> None:
    job_id = assignment.job_id

    def on_progress(epoch: int, total_epochs: int, loss: float) -> None:
        req = pb.ReportProgressRequest(
            job_id=job_id,
            worker_id=worker_id,
            epoch=int(epoch),
            total_epochs=int(total_epochs),
            loss=float(loss),
        )
        try:
            retry_with_backoff(lambda: stub.ReportProgress(req, timeout=5.0))
        except Exception as exc:
            logger.warning("No se pudo reportar avance de %s: %s", job_id, exc)

    try:
        result = execute_job(assignment, on_progress=on_progress)
        report = pb.ReportResultRequest(
            job_id=job_id,
            worker_id=worker_id,
            success=True,
            metrics_json=json.dumps(result.get("metrics", {})),
            model_path=str(result.get("model_path", "")),
            train_seconds=float(result.get("train_seconds", 0.0)),
            error_message="",
        )
    except Exception as exc:
        logger.exception("Error ejecutando trabajo %s", job_id)
        report = pb.ReportResultRequest(
            job_id=job_id,
            worker_id=worker_id,
            success=False,
            metrics_json="{}",
            model_path="",
            train_seconds=0.0,
            error_message=str(exc),
        )
    finally:
        with jobs_lock:
            running_jobs.discard(job_id)
        pool.release(model_type_name)

    try:
        retry_with_backoff(lambda: stub.ReportResult(report, timeout=10.0))
    except Exception as exc:
        logger.error("No se pudo reportar resultado de %s: %s", job_id, exc)


def run_worker(
    coordinator_addr: str,
    worker_id: str,
    stop_event: Optional[threading.Event] = None,
    poll_interval_s: float = 1.0,
) -> None:
    """Bucle completo del nodo worker."""
    if stop_event is None:
        stop_event = threading.Event()

    channel = grpc.insecure_channel(coordinator_addr)
    stub = pb_grpc.CoordinatorStub(channel)
    breaker = CircuitBreaker()
    pool = BulkheadPool(WORKER_CAPACITY)

    ready_event = threading.Event()  # Empieza en False hasta completar el health check
    running_jobs: Set[str] = set()
    jobs_lock = threading.Lock()
    job_threads: list[threading.Thread] = []

    reg_req = pb.RegisterWorkerRequest(
        worker_id=worker_id,
        hostname=socket.gethostname(),
        capacity=dict(WORKER_CAPACITY),
    )
    reg_resp = _register_with_coordinator(stub, reg_req, stop_event)
    if reg_resp is None:
        channel.close()
        return
    hb_interval = float(reg_resp.heartbeat_interval_s or HEARTBEAT_INTERVAL_S)

    hb_thread = threading.Thread(
        target=_heartbeat_loop,
        args=(
            stub,
            worker_id,
            hb_interval,
            ready_event,
            stop_event,
            running_jobs,
            jobs_lock,
            reg_req,
        ),
        daemon=True,
    )
    hb_thread.start()

    # Health check inicial: una vez registrado y listo el entorno, marcamos ready=True
    ready_event.set()
    logger.info("Worker %s listo, conectado a %s", worker_id, coordinator_addr)

    try:
        while not stop_event.is_set():
            available = pool.available_models()
            if not available:
                stop_event.wait(0.5)
                continue

            accepted_enums = _model_names_to_enums(available)
            pull_req = pb.PullJobRequest(worker_id=worker_id, accepted=accepted_enums)

            try:
                pull_resp = breaker.call(
                    lambda: retry_with_backoff(lambda: stub.PullJob(pull_req, timeout=5.0))
                )
            except CircuitBreakerOpenError:
                logger.warning("Circuit breaker abierto hacia el coordinador; esperando...")
                stop_event.wait(poll_interval_s)
                continue
            except grpc.RpcError as exc:
                logger.warning("Error en PullJob: %s", exc.code())
                stop_event.wait(poll_interval_s)
                continue

            if not pull_resp.has_job:
                stop_event.wait(poll_interval_s)
                continue

            assignment = pull_resp.assignment
            model_name = pb.ModelType.Name(assignment.spec.model_type)
            if not pool.acquire(model_name):
                stop_event.wait(0.2)
                continue

            with jobs_lock:
                running_jobs.add(assignment.job_id)

            t = threading.Thread(
                target=_run_assignment,
                args=(
                    stub,
                    worker_id,
                    assignment,
                    pool,
                    model_name,
                    running_jobs,
                    jobs_lock,
                ),
                daemon=True,
            )
            t.start()
            job_threads = [th for th in job_threads if th.is_alive()]
            job_threads.append(t)
    except KeyboardInterrupt:
        logger.info("Worker %s detenido por teclado", worker_id)
    finally:
        ready_event.clear()
        stop_event.set()
        for th in job_threads:
            th.join(timeout=2.0)
        hb_thread.join(timeout=2.0)
        channel.close()
