"""Agente principal del worker: validacion de datos, registro, heartbeat, PullJob y ReportResult."""
import json
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import threading
from typing import Optional, Set, Tuple

import grpc

from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc
from shared.constants import DATASET_DIR, HEARTBEAT_INTERVAL_S, WORKER_CAPACITY
from worker.breaker import CircuitBreaker, CircuitBreakerOpenError
from worker.executor import BulkheadPool, execute_job
from worker.retry import is_transient_error, retry_with_backoff

logger = logging.getLogger(__name__)


def _clamp_percent(value: float) -> float:
    return round(max(0.0, min(100.0, float(value))), 2)


class SystemMetricsSampler:
    """Muestrea CPU y memoria del sistema (Linux/Docker y macOS) sin depender de psutil."""

    def __init__(self) -> None:
        self._prev_cpu_times: Optional[Tuple[int, int]] = None

    @staticmethod
    def _read_proc_stat() -> Optional[Tuple[int, int]]:
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                first_line = f.readline()
        except OSError:
            return None
        parts = first_line.split()
        if not parts or parts[0] != "cpu" or len(parts) < 5:
            return None
        try:
            values = [int(v) for v in parts[1:]]
        except ValueError:
            return None
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        total = sum(values)
        return idle, total

    @staticmethod
    def _read_cgroup_mem_percent() -> Optional[float]:
        # cgroup v2
        for cur_path, max_path in (
            ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.max"),
            ("/sys/fs/cgroup/memory/memory.usage_in_bytes", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
        ):
            try:
                with open(cur_path, "r", encoding="utf-8") as fc, open(max_path, "r", encoding="utf-8") as fm:
                    raw_cur = fc.read().strip()
                    raw_max = fm.read().strip()
                if raw_max == "max":
                    continue
                cur_val = int(raw_cur)
                max_val = int(raw_max)
                # Ignorar limites sinteticos enormes (sin limite real en cgroup v1)
                if max_val <= 0 or max_val >= (1 << 60):
                    continue
                return _clamp_percent((cur_val / max_val) * 100.0)
            except (OSError, ValueError):
                continue
        return None

    @staticmethod
    def _read_proc_meminfo_percent() -> Optional[float]:
        try:
            info = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if ":" not in line:
                        continue
                    key, rest = line.split(":", 1)
                    tokens = rest.strip().split()
                    if tokens:
                        info[key] = int(tokens[0])
            total = info.get("MemTotal", 0)
            if total <= 0:
                return None
            if "MemAvailable" in info:
                avail = info["MemAvailable"]
            else:
                avail = info.get("MemFree", 0) + info.get("Buffers", 0) + info.get("Cached", 0)
            used = max(0, total - avail)
            return _clamp_percent((used / total) * 100.0)
        except (OSError, ValueError):
            return None

    @staticmethod
    def _read_macos_mem_percent() -> Optional[float]:
        try:
            total_bytes = int(
                subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=1.0).strip()
            )
            vm_out = subprocess.check_output(["vm_stat"], text=True, timeout=1.0)
            page_match = re.search(r"page size of (\d+) bytes", vm_out)
            page_size = int(page_match.group(1)) if page_match else 4096
            pages = {}
            for line in vm_out.splitlines():
                m = re.match(r"^\s*Pages\s+([^:]+):\s+(\d+)\.", line)
                if m:
                    pages[m.group(1).strip().lower()] = int(m.group(2))
            used_pages = (
                pages.get("active", 0)
                + pages.get("wired down", 0)
                + pages.get("occupied by compressor", 0)
            )
            if total_bytes > 0 and used_pages > 0:
                return _clamp_percent(((used_pages * page_size) / total_bytes) * 100.0)
        except Exception:
            pass
        return None

    def read_cpu_percent(self) -> float:
        try:
            import psutil  # type: ignore
            return _clamp_percent(psutil.cpu_percent(interval=None))
        except ImportError:
            pass

        sample = self._read_proc_stat()
        if sample is not None:
            idle, total = sample
            if self._prev_cpu_times is not None:
                prev_idle, prev_total = self._prev_cpu_times
                delta_total = total - prev_total
                delta_idle = idle - prev_idle
                self._prev_cpu_times = (idle, total)
                if delta_total > 0:
                    return _clamp_percent(((delta_total - delta_idle) / delta_total) * 100.0)
            self._prev_cpu_times = (idle, total)

        try:
            load1 = os.getloadavg()[0]
            cpus = os.cpu_count() or 1
            return _clamp_percent((load1 / cpus) * 100.0)
        except (AttributeError, OSError):
            return 0.0

    def read_mem_percent(self) -> float:
        try:
            import psutil  # type: ignore
            return _clamp_percent(psutil.virtual_memory().percent)
        except ImportError:
            pass

        cgroup_mem = self._read_cgroup_mem_percent()
        if cgroup_mem is not None:
            return cgroup_mem

        proc_mem = self._read_proc_meminfo_percent()
        if proc_mem is not None:
            return proc_mem

        macos_mem = self._read_macos_mem_percent()
        if macos_mem is not None:
            return macos_mem

        return 0.0

    def sample(self) -> Tuple[float, float]:
        return self.read_cpu_percent(), self.read_mem_percent()


def validate_data_package(data_dir: Optional[str] = None) -> bool:
    """Valida la integridad del paquete de datos usando data_prep.validate_package."""
    resolved = data_dir if data_dir is not None else os.environ.get("WORKER_DATA_DIR", DATASET_DIR)
    data_path = Path(resolved)

    if not data_path.is_dir():
        logger.error(
            "Validacion de datos fallida: el directorio %s no existe. "
            "El worker no se declarara listo.",
            data_path,
        )
        return False

    try:
        from data_prep.validate_package import validate_package
    except ImportError as exc:
        logger.error(
            "No se pudo importar data_prep.validate_package (%s). "
            "El worker no se declarara listo.",
            exc,
        )
        return False

    try:
        is_valid = bool(validate_package(data_path))
    except Exception as exc:
        logger.error(
            "Error inesperado al validar paquete de datos en %s: %s",
            data_path,
            exc,
        )
        return False

    if not is_valid:
        logger.error(
            "El paquete de datos en %s no paso la validacion de integridad. "
            "El worker no se declarara listo ni solicitara trabajos.",
            data_path,
        )
        return False

    logger.info("Paquete de datos validado correctamente en %s", data_path)
    return True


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
            logger.warning(
                "No se pudo registrar (%s); reintentando en %.0fs",
                exc.code(),
                wait_s,
            )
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
    metrics_sampler: Optional[SystemMetricsSampler] = None,
) -> None:
    sampler = metrics_sampler or SystemMetricsSampler()
    while not stop_event.is_set():
        with jobs_lock:
            current_jobs = sorted(running_jobs)
        cpu_pct, mem_pct = sampler.sample()
        req = pb.HeartbeatRequest(
            worker_id=worker_id,
            ready=ready_event.is_set(),
            running_job_ids=current_jobs,
            cpu_percent=cpu_pct,
            mem_percent=mem_pct,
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
    data_dir: Optional[str] = None,
) -> None:
    """Bucle completo del nodo worker."""
    if stop_event is None:
        stop_event = threading.Event()

    if not validate_data_package(data_dir):
        return

    channel = grpc.insecure_channel(coordinator_addr)
    stub = pb_grpc.CoordinatorStub(channel)
    breaker = CircuitBreaker()
    pool = BulkheadPool(WORKER_CAPACITY)

    ready_event = threading.Event()  # Empieza en False hasta completar el registro/health check
    running_jobs: Set[str] = set()
    jobs_lock = threading.Lock()
    job_threads: list[threading.Thread] = []
    sampler = SystemMetricsSampler()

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
            sampler,
        ),
        daemon=True,
    )
    hb_thread.start()

    # Health check inicial: paquete validado y worker registrado -> ready=True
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
