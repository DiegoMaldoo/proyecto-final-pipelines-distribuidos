import os
import json
import logging
import threading
from copy import deepcopy

from flask import Flask, jsonify, Response, render_template

from dashboard.state import create_state, apply_event
from dashboard.event_client import watch_events, refresh_job_details
from shared.constants import DASHBOARD_PORT


def create_app(coordinator_addr=None):

    app = Flask(__name__)

    # Estado compartido del dashboard
    state = create_state()
    state["connected"] = False

    condition = threading.Condition()
    version = 0

    # Actualizar estado cuando llega un evento
    def on_event(event):
        nonlocal version

        with condition:
            apply_event(state, event)
            version += 1
            condition.notify_all()

    # Actualizar estado de la conexión
    def on_connection(connected):
        nonlocal version

        with condition:
            state["connected"] = connected
            version += 1
            condition.notify_all()
        # Obtener trabajos registrados
    def get_jobs():

        with condition:
            return deepcopy(list(state["jobs"].values()))

    # Actualizar métricas y total de épocas
    def on_details(job_id, details):

        nonlocal version

        with condition:

            job = state["jobs"].get(job_id)

            if job is None:
                return

            if any(job.get(k) != v for k, v in details.items()):

                job.update(details)

                version += 1

                condition.notify_all()
    # Página principal
    @app.route("/")
    def index():
        return render_template("index.html")

    # Consultar estado actual
    @app.route("/api/state")
    def get_state():

        with condition:
            snapshot = deepcopy(state)

        return jsonify(snapshot)

    # Enviar actualizaciones en tiempo real
    @app.route("/stream")
    def stream():

        def generate():

            last_version = -1

            while True:

                with condition:

                    changed = condition.wait_for(
                        lambda: version != last_version,
                        timeout=15
                    )

                    if changed:
                        snapshot = deepcopy(state)
                        last_version = version

                if changed:
                    yield f"data: {json.dumps(snapshot)}\n\n"
                else:
                    yield ": keep-alive\n\n"

        return Response(
            generate(),
            mimetype="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no"
            }
        )

    # Ejecutar el cliente gRPC en segundo plano
    if coordinator_addr:

        thread = threading.Thread(
            target=watch_events,
            args=(
                coordinator_addr,
                on_event,
                on_connection
            ),
            daemon=True
        )

        thread.start()
                # Hilo independiente para consultar resultados
        details_thread = threading.Thread(
            target=refresh_job_details,
            args=(
                coordinator_addr,
                get_jobs,
                on_details
            ),
            daemon=True
        )

        details_thread.start()
    return app


def run_dashboard(
    coordinator_addr: str,
    port: int = DASHBOARD_PORT
) -> None:

    logging.basicConfig(level=logging.INFO)

    app = create_app(coordinator_addr)

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        threaded=True,
        use_reloader=False
    )


if __name__ == "__main__":

    coordinator_addr = os.getenv(
        "COORDINATOR_ADDR",
        "localhost:50051"
    )

    port = int(os.getenv(
        "DASHBOARD_PORT",
        DASHBOARD_PORT
    ))

    run_dashboard(coordinator_addr, port)