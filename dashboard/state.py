from proto import training_service_pb2 as pb


# Crear el estado inicial del dashboard
def create_state():
    return {
        "workers": {},
        "jobs": {},
        "events": []
    }


# Actualizar el estado a partir de un evento
def apply_event(state: dict, event: pb.ClusterEvent) -> dict:

    event_type = event.type
    worker_id = event.worker_id
    job_id = event.job_id

    workers = state.setdefault("workers", {})
    jobs = state.setdefault("jobs", {})
    events = state.setdefault("events", [])

    # ============================
    # ESTADO DE LOS WORKERS
    # ============================

    if event_type in (
        pb.WORKER_REGISTERED,
        pb.WORKER_ALIVE,
        pb.WORKER_DEAD
    ) and worker_id:

        worker = workers.setdefault(worker_id, {
            "worker_id": worker_id,
            "status": "ALIVE",
            "last_update": 0
        })

        if event_type == pb.WORKER_DEAD:
            worker["status"] = "DEAD"
        else:
            worker["status"] = "ALIVE"

        worker["last_update"] = event.timestamp_ms

    # ============================
    # ESTADO DE LOS TRABAJOS
    # ============================

    job_states = {
        pb.JOB_SUBMITTED: "PENDING",
        pb.JOB_ASSIGNED: "RUNNING",
        pb.JOB_PROGRESS: "RUNNING",
        pb.JOB_DONE: "DONE",
        pb.JOB_FAILED: "FAILED",
        pb.JOB_REASSIGNED: "REASSIGNED"
    }

    if event_type in job_states and job_id:

        job = jobs.setdefault(job_id, {
            "job_id": job_id,
            "worker_id": "",
            "previous_worker_id": "",
            "status": "PENDING",
            "epoch": 0,
            "total_epochs": None,
            "loss": None,
            "metrics": {},
            "message": "",
            "last_update": 0
        })

        job["status"] = job_states[event_type]
        job["last_update"] = event.timestamp_ms
        job["message"] = event.message

        if event_type == pb.JOB_REASSIGNED:
            job["previous_worker_id"] = (
                job["worker_id"]
            )
            job["worker_id"] = ""

        elif worker_id:
            job["worker_id"] = worker_id

        if event_type == pb.JOB_PROGRESS:
            job["epoch"] = event.epoch
            job["loss"] = event.loss

    # ============================
    # HISTORIAL DE EVENTOS
    # ============================

    events.append({
        "timestamp": event.timestamp_ms,
        "type": pb.EventType.Name(event_type),
        "worker_id": worker_id,
        "job_id": job_id,
        "message": event.message
    })

    # Conservar los últimos 100 eventos
    if len(events) > 100:
        del events[:-100]

    return state