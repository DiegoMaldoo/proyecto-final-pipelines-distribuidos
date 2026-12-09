"""
Reporte de medicion a partir de los JSON del baseline y de los benchmarks.

Lee el archivo de baselines ({"runs": [...]}) y los JSON que escribe
`cli benchmark --output`, y genera el reporte en Markdown: tiempos,
reduccion, reparto por worker y comparacion de metricas contra el baseline.

Solo usa la biblioteca estandar, asi que se puede correr sin gRPC:

    python -m client.reporte \\
        --baseline results/baseline_v2.json \\
        --benchmarks results/benchmark_1nodo.json \\
                     results/benchmark_2nodos.json \\
                     results/benchmark_4nodos.json \\
        --output docs/reporte_medicion.md
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

MODELOS = ("LINEAR", "MLP", "CNN")


def _desviacion(valores):
    return stdev(valores) if len(valores) > 1 else 0.0


def cargar_json(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


def tiempos_baseline_por_modelo(runs):
    """Tiempo total promedio (entre corridas) y numero de trabajos por modelo."""
    totales = defaultdict(list)
    trabajos = {}
    for run in runs:
        por_modelo = defaultdict(float)
        cuenta = Counter()
        for resultado in run["results"]:
            por_modelo[resultado["model_type"]] += resultado["elapsed_seconds"]
            cuenta[resultado["model_type"]] += 1
        for modelo, segundos in por_modelo.items():
            totales[modelo].append(segundos)
            trabajos[modelo] = cuenta[modelo]
    return {
        modelo: {"trabajos": trabajos[modelo], "segundos": mean(totales[modelo])}
        for modelo in totales
    }


def resumen_escenario(bench):
    """Resumen de un escenario (1, 2 o 4 nodos) con speedup y eficiencia."""
    nodos = bench["nodes"]
    t_base = bench["average_baseline_seconds"]
    t_dist = bench["average_distributed_seconds"]
    speedup = t_base / t_dist if t_dist > 0 else float("inf")
    return {
        "nodos": nodos,
        "repeticiones": bench["repeats"],
        "t_base": t_base,
        "std_base": bench.get("std_baseline_seconds", 0.0),
        "t_dist": t_dist,
        "std_dist": bench.get("std_distributed_seconds", 0.0),
        "reduccion": bench["average_reduction_percent"],
        "std_reduccion": bench.get("std_reduction_percent", 0.0),
        "speedup": speedup,
        "eficiencia": speedup / nodos * 100.0,
        "metricas_ok": bench["all_metrics_within_tolerance"],
    }


def reparto_por_worker(bench):
    """Trabajos por worker y modelo en la primera repeticion."""
    reparto = defaultdict(Counter)
    primera = bench["repetitions"][0]
    for comparacion in primera["comparison"]["comparisons"]:
        reparto[comparacion["worker_id"]][comparacion["model_type"]] += 1
    return {worker: dict(cuenta) for worker, cuenta in sorted(reparto.items())}


def _error_relativo_max(referencia, distribuido):
    """Mayor error relativo entre dos estructuras de metricas."""
    if isinstance(referencia, dict) and isinstance(distribuido, dict):
        errores = [
            _error_relativo_max(referencia[k], distribuido[k])
            for k in referencia if k in distribuido
        ]
        return max(errores, default=0.0)
    if isinstance(referencia, list) and isinstance(distribuido, list):
        errores = [_error_relativo_max(a, b) for a, b in zip(referencia, distribuido)]
        return max(errores, default=0.0)
    numeros = (int, float)
    if (isinstance(referencia, numeros) and not isinstance(referencia, bool)
            and isinstance(distribuido, numeros) and not isinstance(distribuido, bool)):
        if referencia == distribuido:
            return 0.0
        return abs(referencia - distribuido) / max(abs(referencia), 1e-12)
    return 0.0 if referencia == distribuido else float("inf")


def comparar_metricas(bench):
    """Por modelo: trabajos comparados, los que coinciden y el error relativo maximo."""
    filas = {
        modelo: {"trabajos": 0, "coinciden": 0, "error_max": 0.0}
        for modelo in MODELOS
    }
    for repeticion in bench["repetitions"]:
        for c in repeticion["comparison"]["comparisons"]:
            fila = filas.setdefault(
                c["model_type"], {"trabajos": 0, "coinciden": 0, "error_max": 0.0}
            )
            fila["trabajos"] += 1
            fila["coinciden"] += 1 if c["metrics_match"] else 0
            fila["error_max"] = max(
                fila["error_max"],
                _error_relativo_max(c["baseline_metrics"], c["distributed_metrics"]),
            )
    return {m: f for m, f in filas.items() if f["trabajos"] > 0}


def _tabla(encabezados, filas):
    lineas = [
        "| " + " | ".join(encabezados) + " |",
        "|" + "|".join("---" for _ in encabezados) + "|",
    ]
    for fila in filas:
        lineas.append("| " + " | ".join(str(x) for x in fila) + " |")
    return "\n".join(lineas)


def _pm(valor, desviacion, decimales=1):
    return f"{valor:.{decimales}f} ± {desviacion:.{decimales}f}"


def _error(valor):
    return "0" if valor == 0 else f"{valor:.2e}"


def generar_reporte(baseline_runs, benchmarks):
    """Devuelve el reporte completo en Markdown."""
    benchmarks = sorted(benchmarks, key=lambda b: b["nodes"])
    resumenes = [resumen_escenario(b) for b in benchmarks]
    s = []

    s.append("# Reporte de medición: reducción de tiempo del sistema distribuido\n")
    s.append(
        "Este reporte mide cuánto se reduce el tiempo de entrenamiento al repartir "
        "el conjunto de referencia (34 trabajos) entre 1, 2 y 4 nodos, frente a "
        "ejecutarlo de forma secuencial en un solo equipo. Las tablas se generan "
        "con `python -m client.reporte` a partir de los JSON que producen "
        "`client.cli baseline` y `client.cli benchmark`.\n"
    )

    s.append("## 1. Entorno y condiciones\n")
    s.append(
        "- **Datos:** nuScenes mini (`nuscenes-mini-v1`), semilla 42 y la misma "
        "partición por escena en todas las mediciones. Los datos están copiados "
        "localmente en cada nodo, por lo que no hay transferencia durante el "
        "entrenamiento.\n"
        "- **Conjunto de referencia:** 34 trabajos (8 LINEAR, 18 MLP, 8 CNN).\n"
        "- **Nodos:** cada worker es un contenedor Docker con 2 CPUs y 3 GB de "
        "memoria, con los hilos de BLAS y OpenMP limitados a 2 para no "
        "sobresuscribir el contenedor.\n"
        "- **Equipos:** coordinador, dashboard y cliente en una MacBook Pro M4 "
        "(10 núcleos, 16 GB); workers en Macs con chip M5 (10 núcleos, 16 GB). "
        "Las mediciones de 1 y 2 nodos usan solo Macs M5; la de 4 nodos añade "
        "el worker de la M4. Red local Wi-Fi.\n"
        "- **Bulkhead y timeouts:** LINEAR 2, MLP 2 y CNN 1 trabajos simultáneos "
        "por worker; plazos de 180 s, 300 s y 900 s respectivamente.\n"
    )

    s.append("## 2. Metodología\n")
    s.append(
        "- **Baseline ($T_{base}$):** los 34 trabajos se ejecutan uno tras otro "
        "dentro del mismo contenedor y con la misma imagen que usan los workers, "
        "sin pasar por el coordinador. Se midieron varias corridas, cada una en "
        "un equipo M5 distinto.\n"
        "- **Distribuido ($T_{dist}$):** el cronómetro arranca justo antes de "
        "enviar el primer grid y se detiene cuando termina el último. Los "
        "workers ya están encendidos; el arranque de los contenedores se mide "
        "aparte (sección 7).\n"
        "- **Repeticiones:** antes de cada repetición se reinicia el coordinador "
        "con el estado vacío. Sin esto, la idempotencia devolvería los "
        "resultados guardados y no se volvería a entrenar. Cada repetición se "
        "compara con una corrida distinta del baseline.\n"
        "- **Reducción:** `(T_base − T_dist) / T_base × 100`. La hoja del "
        "proyecto escribe el `× 100` dentro del denominador; lo interpretamos "
        "como el factor que convierte la fracción en porcentaje. También se "
        "reporta el *speedup* (`T_base / T_dist`) y la eficiencia "
        "(`speedup / nodos`).\n"
        "- **Métricas:** cada trabajo distribuido se compara por `job_id` con su "
        "resultado del baseline, con tolerancia relativa de 1e-3.\n"
    )

    s.append("## 3. Baseline secuencial\n")
    filas = [
        [i + 1, f"{r['elapsed_seconds']:.1f}", f"{r['completed_jobs']}/{r['total_jobs']}"]
        for i, r in enumerate(baseline_runs)
    ]
    tiempos = [r["elapsed_seconds"] for r in baseline_runs]
    filas.append(["**Promedio ± desv.**", _pm(mean(tiempos), _desviacion(tiempos)), ""])
    s.append(_tabla(["Corrida", "Tiempo (s)", "Trabajos completados"], filas))
    s.append("")
    por_modelo = tiempos_baseline_por_modelo(baseline_runs)
    total_modelos = sum(v["segundos"] for v in por_modelo.values()) or 1.0
    filas = [
        [m, por_modelo[m]["trabajos"], f"{por_modelo[m]['segundos']:.1f}",
         f"{por_modelo[m]['segundos'] / total_modelos * 100:.1f} %"]
        for m in MODELOS if m in por_modelo
    ]
    s.append("Tiempo del baseline por modelo (promedio de las corridas):\n")
    s.append(_tabla(["Modelo", "Trabajos", "Tiempo (s)", "% del total"], filas))
    s.append("")

    if resumenes:
        s.append("## 4. Resultados: tiempo y reducción\n")
        filas = [
            [r["nodos"], r["repeticiones"],
             _pm(r["t_base"], r["std_base"]), _pm(r["t_dist"], r["std_dist"]),
             _pm(r["reduccion"], r["std_reduccion"], 2),
             f"{r['speedup']:.2f}×", f"{r['eficiencia']:.0f} %"]
            for r in resumenes
        ]
        s.append(_tabla(
            ["Nodos", "Repeticiones", "T_base (s)", "T_dist (s)",
             "Reducción (%)", "Speedup", "Eficiencia"], filas))
        s.append("")

        s.append("Detalle por repetición:\n")
        filas = []
        for b in benchmarks:
            for rep in b["repetitions"]:
                filas.append([
                    b["nodes"], rep["repetition"],
                    f"{rep['baseline_seconds']:.1f}", f"{rep['distributed_seconds']:.1f}",
                    f"{rep['reduction_percent']:.2f}", ", ".join(rep["worker_ids"]),
                ])
        s.append(_tabla(
            ["Nodos", "Rep.", "T_base (s)", "T_dist (s)", "Reducción (%)", "Workers"], filas))
        s.append("")

        s.append("## 5. Reparto de trabajos entre workers (repetición 1)\n")
        for b in benchmarks:
            reparto = reparto_por_worker(b)
            filas = [
                [w, c.get("LINEAR", 0), c.get("MLP", 0), c.get("CNN", 0), sum(c.values())]
                for w, c in reparto.items()
            ]
            s.append(f"**{b['nodes']} nodo(s)**\n")
            s.append(_tabla(["Worker", "LINEAR", "MLP", "CNN", "Total"], filas))
            s.append("")

        s.append("## 6. Comparación de métricas contra el baseline\n")
        filas = []
        for b in benchmarks:
            for modelo, f in comparar_metricas(b).items():
                filas.append([
                    b["nodes"], modelo, f["trabajos"], f["coinciden"],
                    _error(f["error_max"]),
                ])
        s.append(_tabla(
            ["Nodos", "Modelo", "Trabajos comparados", "Coinciden", "Error relativo máx."],
            filas))
        s.append("")
        if all(r["metricas_ok"] for r in resumenes):
            s.append(
                "Las métricas de todos los trabajos distribuidos coinciden con las "
                "del baseline dentro de la tolerancia relativa de 1e-3, en todas "
                "las repeticiones.\n"
            )
        else:
            s.append(
                "**Atención:** hay trabajos fuera de la tolerancia. Revisa las "
                "diferencias en los JSON de cada escenario.\n"
            )

    s.append("## 7. Arranque de contenedores\n")
    s.append(
        "_Pendiente de completar con la medición aparte del tiempo que tarda un "
        "worker en quedar registrado desde `docker compose up`._\n"
    )

    s.append("## 8. Análisis\n")
    if resumenes:
        cnn_pct = (
            por_modelo["CNN"]["segundos"] / total_modelos * 100
            if "CNN" in por_modelo else 0.0
        )
        s.append(
            f"- En el baseline, los trabajos CNN ocupan el {cnn_pct:.1f} % del tiempo "
            "total. Como cada worker corre una sola CNN a la vez (bulkhead), "
            "la reducción depende sobre todo de cuántos nodos pueden repartirse "
            "esas 8 CNN."
        )
        for r in resumenes:
            s.append(
                f"- Con {r['nodos']} nodo(s) el conjunto tardó {r['t_dist']:.1f} s "
                f"frente a {r['t_base']:.1f} s del baseline: reducción de "
                f"{r['reduccion']:.2f} % (± {r['std_reduccion']:.2f}), speedup de "
                f"{r['speedup']:.2f}× y eficiencia de {r['eficiencia']:.0f} %."
            )
        s.append("")
    s.append(
        "**Limitaciones a tener en cuenta:** la medición de 4 nodos incluye un "
        "equipo con otro chip (M4) que además aloja al coordinador; la red es "
        "Wi-Fi; el tiempo distribuido no incluye el arranque de los contenedores "
        "(sección 7); con un solo nodo no hay ganancia posible, por lo que esa "
        "fila sirve de control del costo del sistema.\n"
    )
    return "\n".join(s)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Genera el reporte de medicion.")
    parser.add_argument("--baseline", required=True, help="JSON con los baselines.")
    parser.add_argument("--benchmarks", nargs="*", default=[],
                        help="JSON de los escenarios de benchmark.")
    parser.add_argument("--output", help="Archivo Markdown de salida.")
    args = parser.parse_args(argv)

    baseline_runs = cargar_json(args.baseline)["runs"]
    benchmarks = [cargar_json(ruta) for ruta in args.benchmarks]
    texto = generar_reporte(baseline_runs, benchmarks)

    if args.output:
        destino = Path(args.output)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="utf-8")
        print(f"Reporte escrito en {destino}")
    else:
        print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
