import json

import grpc

from coordinator.events import EventBus
from coordinator.health import WorkerRegistry
from coordinator.job_queue import JobQueue
from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc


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
    def __init__(self, queue=None, registry=None, bus=None, store=None):
        self.queue = queue if queue is not None else JobQueue()
        self.registry = registry if registry is not None else WorkerRegistry()
        self.bus = bus if bus is not None else EventBus()
        self.store = store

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