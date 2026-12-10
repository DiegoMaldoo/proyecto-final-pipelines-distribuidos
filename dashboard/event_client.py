import grpc
import time
import random
import logging

from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc

from shared.constants import (
    RETRY_BASE_DELAY_S,
    RETRY_MAX_DELAY_S,
    RETRY_JITTER
)

logger = logging.getLogger(__name__)


def watch_events(coordinator_addr, on_event, on_connection=None):

    delay = RETRY_BASE_DELAY_S

    while True:

        try:
            logger.info(
                "Conectando al coordinador: %s",
                coordinator_addr
            )

            with grpc.insecure_channel(coordinator_addr) as channel:

                grpc.channel_ready_future(channel).result(timeout=5)

                stub = pb_grpc.CoordinatorStub(channel)

                if on_connection:
                    on_connection(True)

                logger.info("Coordinador conectado")

                stream = stub.WatchEvents(
                    pb.WatchEventsRequest()
                )

                for event in stream:

                    delay = RETRY_BASE_DELAY_S

                    on_event(event)

        except (grpc.RpcError, grpc.FutureTimeoutError) as error:

            logger.warning(
                "Conexión interrumpida: %s",
                error
            )

        finally:

            if on_connection:
                on_connection(False)

        jitter = random.uniform(
            -RETRY_JITTER,
            RETRY_JITTER
        )

        wait = min(
            delay * (1 + jitter),
            RETRY_MAX_DELAY_S
        )

        logger.info(
            "Reintentando conexión en %.2f segundos",
            wait
        )

        time.sleep(wait)

        delay = min(
            delay * 2,
            RETRY_MAX_DELAY_S
        )
def refresh_job_details(coordinator_addr, get_jobs, on_details):

    import json

    with grpc.insecure_channel(coordinator_addr) as channel:

        stub = pb_grpc.CoordinatorStub(channel)

        while True:

            for job in get_jobs():

                job_id = job["job_id"]
                details = {}

                try:
                    if not job.get("total_epochs"):

                        status = stub.GetJobStatus(
                            pb.GetJobStatusRequest(
                                job_id=job_id
                            ),
                            timeout=3
                        )

                        if status.total_epochs > 0:
                            details["total_epochs"] = status.total_epochs

                    if (
                        job["status"] == "DONE"
                        and not job.get("metrics")
                    ):

                        result = stub.GetResult(
                            pb.GetResultRequest(
                                job_id=job_id
                            ),
                            timeout=3
                        )

                        if result.state == pb.DONE and result.metrics_json:

                            metrics = json.loads(
                                result.metrics_json,
                                parse_constant=lambda value: None
                            )

                            if isinstance(metrics, dict):
                                details["metrics"] = metrics
                                details["train_seconds"] = result.train_seconds
                                details["model_path"] = result.model_path

                except (grpc.RpcError, ValueError) as error:

                    logger.warning(
                        "No se pudo consultar el trabajo %s: %s",
                        job_id,
                        error
                    )

                if details:
                    on_details(job_id, details)

            time.sleep(3)