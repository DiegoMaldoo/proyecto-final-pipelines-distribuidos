// Estados del sistema en español 
const statusLabels = {
    ALIVE: "Activo",
    DEAD: "Caído",
    PENDING: "Pendiente",
    RUNNING: "En ejecución",
    DONE: "Completado",
    FAILED: "Fallido",
    REASSIGNED: "Reasignado"
};

// Crear elementos HTML de forma segura
function element(tag, text = "", className = "") {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = className;
    return node;
}

function setText(id, value) {
    document.getElementById(id).textContent = value;
}

function formatTime(timestamp) {
    if (!timestamp) return "Sin información";

    return new Date(Number(timestamp))
        .toLocaleTimeString("es-MX");
}

function createStatus(status) {
    return element(
        "span",
        statusLabels[status] || status,
        `status ${status.toLowerCase()}`
    );
}

function showEmpty(container, message) {
    container.appendChild(element("p", message, "empty"));
}

// Estado de conexión
function updateConnection(connected) {
    const node = document.getElementById("connection-status");

    node.textContent = connected
        ? "● Conectado"
        : "● Desconectado";

    node.className = connected
        ? "connection connected"
        : "connection disconnected";
}

// Actualizar tarjetas de resumen
function updateStats(workers, jobs) {
    setText("workers-active",
        workers.filter(w => w.status === "ALIVE").length);

    setText("workers-dead",
        workers.filter(w => w.status === "DEAD").length);

    setText("jobs-running",
        jobs.filter(j => j.status === "RUNNING").length);

    setText("jobs-pending",
        jobs.filter(j =>
            ["PENDING", "REASSIGNED"].includes(j.status)
        ).length);

    setText("jobs-done",
        jobs.filter(j => j.status === "DONE").length);

    setText("jobs-failed",
        jobs.filter(j => j.status === "FAILED").length);
}

// Mostrar los workers
function renderWorkers(workers) {
    const container = document.getElementById("workers-list");
    container.replaceChildren();

    if (!workers.length) {
        showEmpty(container, "Esperando workers...");
        return;
    }

    workers.forEach(worker => {
        const card = element(
            "div",
            "",
            `worker-card ${worker.status.toLowerCase()}`
        );

        card.appendChild(element("h3", worker.worker_id));
        card.appendChild(createStatus(worker.status));

        card.appendChild(element(
            "p",
            `Última actualización: ${formatTime(worker.last_update)}`
        ));

        container.appendChild(card);
    });
}

// Crear barra de progreso
function createProgress(job) {
    const container = element("div");

    let percentage = null;

    if (job.status === "DONE") {
        percentage = 100;
    } else if (Number(job.total_epochs) > 0) {
        percentage = Math.min(
            100,
            Math.max(0, job.epoch / job.total_epochs * 100)
        );
    }

    if (percentage === null) {
        container.appendChild(element(
            "span",
            "No disponible",
            "progress-text"
        ));

        return container;
    }

    const bar = element("div", "", "progress-bar");
    const fill = element("div", "", "progress-fill");

    fill.style.width = `${percentage}%`;

    bar.appendChild(fill);
    container.appendChild(bar);

    container.appendChild(element(
        "p",
        `${percentage.toFixed(1)}%`,
        "progress-text"
    ));

    return container;
}

// Mostrar trabajos de entrenamiento
function renderJobs(jobs) {
    const table = document.getElementById("jobs-table");
    table.replaceChildren();

    if (!jobs.length) {
        const row = element("tr");
        const cell = element(
            "td",
            "No hay trabajos registrados",
            "empty"
        );

        cell.colSpan = 6;
        row.appendChild(cell);
        table.appendChild(row);
        return;
    }

    jobs.forEach(job => {
        const row = element("tr");

        row.appendChild(element("td", job.job_id));
        row.appendChild(element("td", job.worker_id || "Sin asignar"));

        const statusCell = element("td");
        statusCell.appendChild(createStatus(job.status));
        row.appendChild(statusCell);

        const epoch = job.total_epochs
            ? `${job.epoch}/${job.total_epochs}`
            : String(job.epoch ?? 0);

        row.appendChild(element("td", epoch));

        const loss = job.loss == null
            ? "—"
            : Number(job.loss).toFixed(4);

        row.appendChild(element("td", loss));

        const progressCell = element("td");
        progressCell.appendChild(createProgress(job));
        row.appendChild(progressCell);

        table.appendChild(row);
    });
}

// Mostrar trabajos que han sido reasignados
function renderReassigned(jobs) {
    const container = document.getElementById("reassigned-jobs");
    container.replaceChildren();

    const reassigned = jobs.filter(job =>
        job.status === "REASSIGNED" ||
        job.previous_worker_id
    );

    if (!reassigned.length) {
        showEmpty(container, "No hay trabajos reasignados");
        return;
    }

    reassigned.forEach(job => {
        const card = element("div", "", "reassigned-card");

        card.appendChild(element("h3", job.job_id));

        card.appendChild(element(
            "p",
            `Worker anterior: ${job.previous_worker_id || "Desconocido"}`
        ));

        card.appendChild(element(
            "p",
            `Worker actual: ${job.worker_id || "Esperando asignación"}`
        ));

        card.appendChild(createStatus(job.status));

        container.appendChild(card);
    });
}

// Mostrar métricas finales
function renderMetrics(jobs) {
    const container = document.getElementById("metrics-list");
    container.replaceChildren();

    const completed = jobs.filter(job =>
        job.status === "DONE" &&
        Object.keys(job.metrics || {}).length > 0
    );

    if (!completed.length) {
        showEmpty(container, "Esperando resultados...");
        return;
    }

    completed.forEach(job => {
        const card = element("div", "", "metrics-card");

        card.appendChild(element("h3", job.job_id));

        Object.entries(job.metrics).forEach(([name, value]) => {
            const row = element("div", "", "metric-row");

            row.appendChild(element("span", name));

           const formatted = typeof value === "number"
                ? value.toFixed(4)
                : typeof value === "object" && value !== null
                    ? JSON.stringify(value)
                    : String(value);

            row.appendChild(element("strong", formatted));

            card.appendChild(row);
        });

        container.appendChild(card);
    });
}

// Mostrar historial de eventos
function renderEvents(events) {
    const container = document.getElementById("events-list");
    container.replaceChildren();

    if (!events.length) {
        showEmpty(container, "Esperando eventos del coordinador...");
        return;
    }

    [...events].reverse().forEach(event => {
        let color = "";

        if (["WORKER_REGISTERED", "WORKER_ALIVE", "JOB_DONE"]
            .includes(event.type)) {
            color = "success";
        }

        if (["WORKER_DEAD", "JOB_FAILED"].includes(event.type)) {
            color = "danger";
        }

        if (event.type === "JOB_REASSIGNED") {
            color = "warning";
        }

        const card = element("div", "", `event ${color}`);

        card.appendChild(element(
            "span",
            formatTime(event.timestamp),
            "event-time"
        ));

        card.appendChild(element("div", event.type));

        if (event.worker_id) {
            card.appendChild(element(
                "div", `Worker: ${event.worker_id}`
            ));
        }

        if (event.job_id) {
            card.appendChild(element(
                "div", `Trabajo: ${event.job_id}`
            ));
        }

        if (event.message) {
            card.appendChild(element("div", event.message));
        }

        container.appendChild(card);
    });
}

// Actualizar todo el dashboard
function updateDashboard(state) {
    const workers = Object.values(state.workers || {});
    const jobs = Object.values(state.jobs || {});
    const events = state.events || [];

    updateConnection(state.connected);
    updateStats(workers, jobs);
    renderWorkers(workers);
    renderJobs(jobs);
    renderReassigned(jobs);
    renderMetrics(jobs);
    renderEvents(events);
}

// Conexión en tiempo real mediante SSE
const eventSource = new EventSource("/stream");

eventSource.onmessage = function (event) {
    try {
        const state = JSON.parse(event.data);
        updateDashboard(state);
    } catch (error) {
        console.error("Error procesando evento:", error);
    }
};

eventSource.onerror = function () {
    updateConnection(false);
    console.warn("Esperando reconexión con el dashboard...");
};