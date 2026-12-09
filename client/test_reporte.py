"""Pruebas del generador de reporte de medicion (client/reporte.py)."""

import json

import pytest

from client import reporte


def _resultado(job_id, modelo, segundos, metricas=None):
    return {
        "job_id": job_id,
        "model_type": modelo,
        "elapsed_seconds": segundos,
        "metrics": metricas or {"val_rmse": 1.0},
    }


def _baseline_run(total=100.0):
    return {
        "run_id": "r1",
        "total_jobs": 3,
        "completed_jobs": 3,
        "elapsed_seconds": total,
        "results": [
            _resultado("a", "LINEAR", 1.0),
            _resultado("b", "MLP", 9.0),
            _resultado("c", "CNN", 90.0),
        ],
    }


def _comparacion(job_id, modelo, worker, base, dist):
    coincide = base == dist
    return {
        "job_id": job_id,
        "model_type": modelo,
        "worker_id": worker,
        "baseline_metrics": base,
        "distributed_metrics": dist,
        "metrics_match": coincide,
        "differences": [] if coincide else [{"metric": "x"}],
    }


def _bench(nodos, t_base, t_dist, dist_cnn=None):
    cnn_dist = dist_cnn if dist_cnn is not None else {"val_balanced_accuracy": 0.7}
    comparaciones = [
        _comparacion("a", "LINEAR", "w1", {"val_rmse": 1.0}, {"val_rmse": 1.0}),
        _comparacion("b", "MLP", "w1", {"val_rmse": 2.0}, {"val_rmse": 2.0}),
        _comparacion("c", "CNN", "w2", {"val_balanced_accuracy": 0.7}, cnn_dist),
    ]
    dentro = all(c["metrics_match"] for c in comparaciones)
    return {
        "nodes": nodos,
        "repeats": 2,
        "average_baseline_seconds": t_base,
        "average_distributed_seconds": t_dist,
        "average_reduction_percent": (t_base - t_dist) / t_base * 100,
        "std_reduction_percent": 0.5,
        "std_baseline_seconds": 1.0,
        "std_distributed_seconds": 2.0,
        "all_metrics_within_tolerance": dentro,
        "repetitions": [
            {
                "repetition": i,
                "nodes": nodos,
                "baseline_seconds": t_base,
                "distributed_seconds": t_dist,
                "reduction_percent": (t_base - t_dist) / t_base * 100,
                "worker_ids": ["w1", "w2"],
                "comparison": {"comparisons": comparaciones},
            }
            for i in (1, 2)
        ],
    }


def test_resumen_escenario_calcula_speedup_y_eficiencia():
    resumen = reporte.resumen_escenario(_bench(4, 100.0, 25.0))
    assert resumen["speedup"] == pytest.approx(4.0)
    assert resumen["eficiencia"] == pytest.approx(100.0)
    assert resumen["reduccion"] == pytest.approx(75.0)


def test_resumen_escenario_con_un_nodo_sin_ganancia():
    resumen = reporte.resumen_escenario(_bench(1, 100.0, 100.0))
    assert resumen["reduccion"] == pytest.approx(0.0)
    assert resumen["eficiencia"] == pytest.approx(100.0)


def test_tiempos_baseline_por_modelo_promedia_corridas():
    otra = _baseline_run(120.0)
    otra["results"][2]["elapsed_seconds"] = 110.0
    por_modelo = reporte.tiempos_baseline_por_modelo([_baseline_run(), otra])
    assert por_modelo["CNN"]["trabajos"] == 1
    assert por_modelo["CNN"]["segundos"] == pytest.approx(100.0)
    assert por_modelo["LINEAR"]["segundos"] == pytest.approx(1.0)


def test_reparto_por_worker_cuenta_por_modelo():
    reparto = reporte.reparto_por_worker(_bench(2, 100.0, 50.0))
    assert reparto == {"w1": {"LINEAR": 1, "MLP": 1}, "w2": {"CNN": 1}}


def test_error_relativo_max_recorre_dicts_y_listas():
    ref = {"a": 1.0, "m": [[10.0, 20.0], [30.0, 40.0]]}
    dist = {"a": 1.0, "m": [[10.0, 20.0], [30.0, 40.4]]}
    assert reporte._error_relativo_max(ref, ref) == 0.0
    assert reporte._error_relativo_max(ref, dist) == pytest.approx(0.01)


def test_comparar_metricas_detecta_diferencias():
    bench = _bench(2, 100.0, 50.0, dist_cnn={"val_balanced_accuracy": 0.77})
    filas = reporte.comparar_metricas(bench)
    assert filas["LINEAR"]["coinciden"] == 2  # 2 repeticiones
    assert filas["CNN"]["trabajos"] == 2
    assert filas["CNN"]["coinciden"] == 0
    assert filas["CNN"]["error_max"] == pytest.approx(0.1)


def test_generar_reporte_incluye_tablas_y_valores():
    texto = reporte.generar_reporte(
        [_baseline_run(100.0)],
        [_bench(4, 100.0, 25.0), _bench(2, 100.0, 50.0)],
    )
    assert "## 4. Resultados: tiempo y reducción" in texto
    assert "4.00×" in texto and "2.00×" in texto
    assert "75.00" in texto and "50.00" in texto
    # Los escenarios salen ordenados por numero de nodos.
    assert texto.index("| 2 | 2 |") < texto.index("| 4 | 2 |")
    assert "coinciden con las del baseline" in texto


def test_generar_reporte_avisa_si_hay_metricas_fuera_de_tolerancia():
    bench = _bench(2, 100.0, 50.0, dist_cnn={"val_balanced_accuracy": 0.9})
    texto = reporte.generar_reporte([_baseline_run()], [bench])
    assert "hay trabajos fuera de la tolerancia" in texto


def test_generar_reporte_solo_con_baseline():
    texto = reporte.generar_reporte([_baseline_run()], [])
    assert "## 3. Baseline secuencial" in texto
    assert "## 4." not in texto


def test_main_escribe_el_archivo(tmp_path):
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps({"runs": [_baseline_run()]}), encoding="utf-8")
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps(_bench(2, 100.0, 50.0)), encoding="utf-8")
    salida = tmp_path / "docs" / "reporte.md"

    codigo = reporte.main([
        "--baseline", str(baseline),
        "--benchmarks", str(bench),
        "--output", str(salida),
    ])

    assert codigo == 0
    assert "Reporte de medición" in salida.read_text(encoding="utf-8")
