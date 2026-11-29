"""Punto de entrada del worker: lee variables de entorno y arranca el agente."""
import logging
import os
import socket

from shared.constants import COORDINATOR_PORT
from worker.agent import run_worker


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    coordinator_addr = os.environ.get(
        "COORDINATOR_ADDR", f"localhost:{COORDINATOR_PORT}"
    )
    worker_id = os.environ.get("WORKER_ID", f"worker-{socket.gethostname()}")
    run_worker(coordinator_addr, worker_id)


if __name__ == "__main__":
    main()
