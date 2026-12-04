import json
import os
import logging
import signal
import threading
from concurrent import futures

import grpc

from coordinator.events import EventBus
from coordinator.health import WorkerRegistry
from coordinator.job_queue import JobQueue
from coordinator.state_store import StateStore
from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc
from shared.constants import CHECKPOINTS_DIR, HEARTBEAT_INTERVAL_S, JOB_TIMEOUT_S, COORDINATOR_PORT
from shared.utils import canonical_json

WATCH_POLL_S = 1.0
log = logging.getLogger("coordinator")

def _nombre_modelo(model_type: int) -> str:
    try:
        return pb.ModelType.Name(model_type)
    except ValueError:
        return f"DESCONOCIDO_{model_type}"


def _leer_json(texto: str, nombre: str, context) -> dict:
    try:
        valor = json.loads(texto or "{}")
    except json.JSONDecodeError:
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{nombre} no es JSON válido")
    if not isinstance(valor, dict):
        context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"{nombre} debe ser un objeto JSON")
    return valor


def _estado(job) -> pb.JobStatus:
    return pb.JobStatus(
        job_id=job.job_id,
        model_type=pb.ModelType.Value(job.model_type),
        state=job.state,
        worker_id=job.worker_id,
        attempts=job.attempts,
        epoch=job.epoch,
        total_epochs=job.total_epochs,
        last_loss=job.last_loss,
        error_message=job.error_message,
    )


def _resultado(job) -> pb.JobResult:
    result = job.result or {}
    metrics_json = json.dumps(result["metrics"], sort_keys=True) if "metrics" in result else ""
    return pb.JobResult(
        job_id=job.job_id,
        state=job.state,
        metrics_json=metrics_json,
        model_path=result.get("model_path", ""),
        worker_id=result.get("worker_id", ""),
        train_seconds=result.get("train_seconds", 0.0),
    )

class CoordinatorServicer(pb_grpc.CoordinatorServicer):
    def __init__(self, queue=None, registry=None, bus=None, store=None,
                 checkpoints_dir=CHECKPOINTS_DIR):
        self.queue = queue if queue is not None else JobQueue()
        self.registry = registry if registry is not None else WorkerRegistry()
        self.bus = bus if bus is not None else EventBus()
        self.store = store
        self.checkpoints_dir = checkpoints_dir

    def _persist(self) -> None:
        if self.store is not None:
            self.store.save(self.queue)

    def SubmitJob(self, request, context):
        spec = request.spec
        config = _leer_json(spec.config_json, "config_json", context)
        try:
            job_id, existed = self.queue.submit(
                _nombre_modelo(spec.model_type), config, spec.dataset_version, spec.seed)
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        if not existed:
            self.bus.publish(pb.JOB_SUBMITTED, job_id=job_id, state=pb.PENDING)
            self._persist()
        job = self.queue.get(job_id)
        return pb.SubmitJobResponse(job_id=job_id, state=job.state, already_existed=existed)
    def SubmitGridSearch(self, request, context):
        base = _leer_json(request.base_config_json, "base_config_json", context)
        grid = _leer_json(request.param_grid_json, "param_grid_json", context)
        try:
            grid_id, job_ids = self.queue.submit_grid(
                _nombre_modelo(request.model_type), base, grid,
                request.dataset_version, request.seed)
        except ValueError as error:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        for job_id in job_ids:
            if self.queue.get(job_id).state == pb.PENDING:
                self.bus.publish(pb.JOB_SUBMITTED, job_id=job_id, state=pb.PENDING,
                                 message=f"grid {grid_id[:8]}")
        self._persist()
        return pb.GridSearchResponse(grid_id=grid_id, job_ids=job_ids, total_jobs=len(job_ids))

    def GetJobStatus(self, request, context):
        job = self.queue.get(request.job_id)
        if job is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"trabajo desconocido: {request.job_id}")
        return _estado(job)

    def GetResult(self, request, context):
        job = self.queue.get(request.job_id)
        if job is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"trabajo desconocido: {request.job_id}")
        return _resultado(job)

    def GetGridResult(self, request, context):
        try:
            resumen = self.queue.get_grid_result(request.grid_id)
        except KeyError:
            context.abort(grpc.StatusCode.NOT_FOUND, f"grid desconocido: {request.grid_id}")
        return pb.GridResult(
            grid_id=request.grid_id,
            finished=resumen["finished"],
            metric_name=resumen["metric_name"],
            best_job_id=resumen["best_job_id"],
            results=[_resultado(self.queue.get(item["job_id"])) for item in resumen["jobs"]],
        )

    def ListJobs(self, request, context):
        return pb.ListJobsResponse(jobs=[_estado(job) for job in self.queue.list_jobs()])

        # workers
    def RegisterWorker(self, request, context):
        if not request.worker_id:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "worker_id vacío")
        self.registry.register(request.worker_id, request.hostname, dict(request.capacity))
        self.bus.publish(pb.WORKER_REGISTERED, worker_id=request.worker_id,
                         message=request.hostname)
        huerfanos = self.queue.requeue_worker_jobs(request.worker_id, "worker reiniciado")
        for job_id in huerfanos:
            self._publicar_resultado_de_reintento(job_id, request.worker_id)
        if huerfanos:
            self._persist()
        return pb.RegisterWorkerResponse(ok=True, heartbeat_interval_s=HEARTBEAT_INTERVAL_S)

    def Heartbeat(self, request, context):
        ack = self.registry.heartbeat(
            request.worker_id, request.ready, list(request.running_job_ids),
            request.cpu_percent, request.mem_percent)
        return pb.HeartbeatResponse(ack=ack)

    def PullJob(self, request, context):
        if not self.registry.is_ready(request.worker_id):
            return pb.PullJobResponse(has_job=False)
        accepted = [_nombre_modelo(m) for m in request.accepted]
        job = self.queue.pull(request.worker_id, accepted)
        if job is None:
            return pb.PullJobResponse(has_job=False)
        self.bus.publish(pb.JOB_ASSIGNED, job_id=job.job_id, worker_id=request.worker_id,
                         state=pb.RUNNING)
        self._persist()
        assignment = pb.JobAssignment(
            job_id=job.job_id,
            spec=pb.JobSpec(
                model_type=pb.ModelType.Value(job.model_type),
                config_json=canonical_json(job.config),
                dataset_version=job.dataset_version,
                seed=job.seed,
            ),
            timeout_s=JOB_TIMEOUT_S[job.model_type],
            attempt=job.attempts,
            resume_checkpoint=self._checkpoint_de(job),
        )
        return pb.PullJobResponse(has_job=True, assignment=assignment)
    
    def ReportProgress(self, request, context):
        accepted = self.queue.report_progress(
            request.job_id, request.worker_id, request.epoch,
            request.total_epochs, request.loss)
        if accepted:
            self.bus.publish(pb.JOB_PROGRESS, job_id=request.job_id,
                             worker_id=request.worker_id, state=pb.RUNNING,
                             epoch=request.epoch, loss=request.loss)
        return pb.Ack(accepted=accepted, duplicate=False)

    def ReportResult(self, request, context):
        metrics = {}
        if request.success:
            metrics = _leer_json(request.metrics_json, "metrics_json", context)
        try:
            accepted, duplicate = self.queue.report_result(
                request.job_id, request.worker_id, request.success, metrics=metrics,
                model_path=request.model_path, train_seconds=request.train_seconds,
                error_message=request.error_message)
        except KeyError:
            context.abort(grpc.StatusCode.NOT_FOUND, f"trabajo desconocido: {request.job_id}")
        if accepted:
            if request.success:
                self.bus.publish(pb.JOB_DONE, job_id=request.job_id,
                                 worker_id=request.worker_id, state=pb.DONE)
            else:
                self._publicar_resultado_de_reintento(request.job_id, request.worker_id)
            self._publicar_grids_terminados(request.job_id)
            self._persist()
        return pb.Ack(accepted=accepted, duplicate=duplicate)

    # eventos
    def WatchEvents(self, request, context):
        suscripcion = self.bus.subscribe(replay=True)
        try:
            while context.is_active():
                evento = suscripcion.get(timeout=WATCH_POLL_S)
                if evento is not None:
                    yield evento
        finally:
            suscripcion.close()

    # vigilancia
    def check_health(self, now=None) -> None:
        cambios = False
        for worker_id in self.registry.find_dead(now):
            self.bus.publish(pb.WORKER_DEAD, worker_id=worker_id,
                             message="sin latidos")
            for job_id in self.queue.requeue_worker_jobs(worker_id, "worker caído"):
                self._publicar_resultado_de_reintento(job_id, worker_id)
                self._publicar_grids_terminados(job_id)
                cambios = True
        for job_id in self.queue.requeue_expired(now):
            self._publicar_resultado_de_reintento(job_id, "")
            self._publicar_grids_terminados(job_id)
            cambios = True
        if cambios:
            self._persist()

    # auxiliares
    def _checkpoint_de(self, job) -> str:
        ruta = os.path.join(self.checkpoints_dir, job.job_id, "ckpt.pt")
        if job.attempts > 1 and os.path.exists(ruta):
            return ruta
        return ""

    def _publicar_resultado_de_reintento(self, job_id: str, worker_id: str) -> None:
        job = self.queue.get(job_id)
        tipo = pb.JOB_FAILED if job.state == pb.FAILED else pb.JOB_REASSIGNED
        self.bus.publish(tipo, job_id=job_id, worker_id=worker_id, state=job.state,
                         message=job.error_message)

    def _publicar_grids_terminados(self, job_id: str) -> None:
        job = self.queue.get(job_id)
        if job.state not in (pb.DONE, pb.FAILED):
            return
        for grid_id in self.queue.grid_ids_for_job(job_id):
            if self.queue.get_grid_result(grid_id)["finished"]:
                self.bus.publish(pb.GRID_DONE, message=grid_id)


def iniciar_monitor(servicio, intervalo: float = HEARTBEAT_INTERVAL_S):
    detener = threading.Event()

    def bucle():
        while not detener.is_set():
            try:
                servicio.check_health()
            except Exception:
                log.exception("fallo en la revisión de salud")
            detener.wait(intervalo)

    hilo = threading.Thread(target=bucle, name="monitor-salud", daemon=True)
    hilo.start()
    return hilo, detener


def crear_servidor(servicio, puerto: int = COORDINATOR_PORT, max_workers: int = 32):
    servidor = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    pb_grpc.add_CoordinatorServicer_to_server(servicio, servidor)
    puerto_real = servidor.add_insecure_port(f"0.0.0.0:{puerto}")
    if puerto_real == 0:
        raise RuntimeError(f"No se pudo abrir el puerto {puerto}")
    return servidor, puerto_real


def serve(puerto: int = COORDINATOR_PORT) -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    store = StateStore()
    queue = store.load()
    servicio = CoordinatorServicer(queue=queue, store=store)
    servidor, puerto_real = crear_servidor(servicio, puerto)
    servidor.start()
    hilo, detener = iniciar_monitor(servicio)

    def apagar(*_):
        log.info("Apagando el coordinador...")
        detener.set()
        servidor.stop(grace=2)

    signal.signal(signal.SIGTERM, apagar)
    signal.signal(signal.SIGINT, apagar)
    log.info("Coordinador escuchando en el puerto %d (%d trabajos cargados)",
             puerto_real, len(queue.list_jobs()))
    servidor.wait_for_termination()
    hilo.join(timeout=2.0)
    servicio._persist()


if __name__ == "__main__":
    serve()