import json
from types import SimpleNamespace

import pytest

from client import benchmark
from proto import training_service_pb2 as pb


def test_reduction_percent():
    assert benchmark.reduction_percent(100, 75) == 25.0


def test_reduction_percent_rejects_zero_baseline():
    with pytest.raises(ValueError):
        benchmark.reduction_percent(0, 50)


def test_reduction_percent_rejects_negative_distributed_time():
    with pytest.raises(ValueError):
        benchmark.reduction_percent(100, -1)


def test_compare_values_accepts_equal_metrics():
    reference = {
        "val_rmse": 0.25,
        "val_r2": 0.90,
        "confusion_matrix": [[10, 2], [1, 12]],
    }

    distributed = {
        "val_rmse": 0.25000001,
        "val_r2": 0.90,
        "confusion_matrix": [[10, 2], [1, 12]],
    }

    differences = benchmark._compare_values(reference, distributed)

    assert differences == []


def test_compare_values_detects_different_metrics():
    reference = {"val_rmse": 0.25}
    distributed = {"val_rmse": 0.30}

    differences = benchmark._compare_values(reference, distributed)

    assert len(differences) == 1
    assert differences[0]["metric"] == "metrics.val_rmse"


def test_compare_values_detects_different_confusion_matrix():
    reference = {"confusion_matrix": [[10, 2], [1, 12]]}
    distributed = {"confusion_matrix": [[9, 3], [1, 12]]}

    differences = benchmark._compare_values(reference, distributed)

    assert len(differences) == 2
    assert differences[0]["metric"] == "metrics.confusion_matrix[0][0]"
    assert differences[1]["metric"] == "metrics.confusion_matrix[0][1]"

def test_compare_values_detects_different_keys():
    reference = {"val_rmse": 0.25}
    distributed = {"val_accuracy": 0.90}

    differences = benchmark._compare_values(reference, distributed)

    assert differences[0]["reason"] == "different_keys"


def test_compare_results_matches_jobs():
    baseline_results = [
        {
            "job_id": "job-1",
            "model_type": "LINEAR",
            "metrics": {"val_rmse": 0.25},
        }
    ]

    distributed_results = [
        SimpleNamespace(
            job_id="job-1",
            metrics_json='{"val_rmse": 0.25}',
            worker_id="worker-1",
        )
    ]

    comparison = benchmark._compare_results(
        baseline_results,
        distributed_results,
    )

    assert comparison["total_jobs"] == 1
    assert comparison["matching_jobs"] == 1
    assert comparison["mismatching_jobs"] == 0
    assert comparison["within_tolerance"] is True


def test_compare_results_rejects_missing_jobs():
    baseline_results = [
        {
            "job_id": "job-1",
            "model_type": "LINEAR",
            "metrics": {"val_rmse": 0.25},
        }
    ]

    with pytest.raises(ValueError, match="conjuntos de trabajos"):
        benchmark._compare_results(baseline_results, [])


def test_run_benchmark_returns_summary(monkeypatch):
    baseline_results = [
        {
            "job_id": f"job-{i}",
            "model_type": "LINEAR",
            "metrics": {"val_rmse": 0.25},
        }
        for i in range(34)
    ]

    distributed_results = [
        SimpleNamespace(
            job_id=f"job-{i}",
            metrics_json='{"val_rmse": 0.25}',
            worker_id="worker-1",
        )
        for i in range(34)
    ]

    def fake_baseline():
        return {
            "completed_jobs": 34,
            "elapsed_seconds": 100.0,
            "run_id": "baseline-test",
            "results": baseline_results,
        }

    def fake_distributed(addr, nodes):
        return {
            "nodes": nodes,
            "elapsed_seconds": 75.0,
            "grid_ids": ["grid-1", "grid-2", "grid-3"],
            "total_jobs": 34,
            "workers": ["worker-1"],
            "worker_count": 1,
            "results": distributed_results,
        }

    monkeypatch.setattr(benchmark, "run_baseline", fake_baseline)
    monkeypatch.setattr(benchmark, "_run_distributed", fake_distributed)

    result = benchmark.run_benchmark(
        addr="localhost:50051",
        nodes=1,
        repeats=2,
        reset_hook=lambda: None,
    )

    assert result["repeats"] == 2
    assert result["average_baseline_seconds"] == 100.0
    assert result["average_distributed_seconds"] == 75.0
    assert result["average_reduction_percent"] == 25.0
    assert result["all_metrics_within_tolerance"] is True
    assert len(result["repetitions"]) == 2


def test_run_benchmark_rejects_invalid_nodes():
    with pytest.raises(ValueError, match="nodes debe ser"):
        benchmark.run_benchmark("localhost:50051", nodes=3)


def test_run_benchmark_rejects_invalid_repeats():
    with pytest.raises(ValueError, match="repeats debe ser"):
        benchmark.run_benchmark("localhost:50051", nodes=1, repeats=0)

# ---------------------------------------------------------------
# Verificación de estado DONE y limpieza entre repeticiones
# ---------------------------------------------------------------

def _resultado(i, state=pb.DONE, worker="w1"):
    return SimpleNamespace(
        job_id=f"job-{i}",
        state=state,
        worker_id=worker,
        metrics_json="{}",
    )


def _parchar_grids(monkeypatch, resultados):
    """Reparte 8 / 18 / 8 resultados entre los tres grids de referencia."""
    tamanos = [8, 18, 8]
    trozos = []
    inicio = 0
    for n in tamanos:
        trozos.append(SimpleNamespace(results=resultados[inicio:inicio + n]))
        inicio += n

    monkeypatch.setattr(benchmark, "submit_grid", lambda **kw: "grid")
    llamadas = iter(trozos)
    monkeypatch.setattr(benchmark, "wait_for_grid",
                        lambda addr, grid_id: next(llamadas))


def test_run_distributed_acepta_trabajos_done(monkeypatch):
    resultados = [_resultado(i, worker="w1" if i % 2 else "w2")
                  for i in range(34)]
    _parchar_grids(monkeypatch, resultados)

    salida = benchmark._run_distributed("localhost:50051", nodes=2)

    assert salida["total_jobs"] == 34
    assert salida["workers"] == ["w1", "w2"]


def test_run_distributed_rechaza_trabajos_que_no_terminaron_en_done(monkeypatch):
    resultados = [_resultado(i) for i in range(34)]
    resultados[5] = _resultado(5, state=pb.FAILED)
    _parchar_grids(monkeypatch, resultados)

    with pytest.raises(RuntimeError, match="DONE"):
        benchmark._run_distributed("localhost:50051", nodes=1)


def test_run_benchmark_limpia_el_estado_antes_de_cada_corrida_distribuida(
        monkeypatch):
    eventos = []

    def baseline_falso():
        eventos.append("baseline")
        return {"completed_jobs": 34, "elapsed_seconds": 100.0,
                "run_id": "b", "results": []}

    def distribuido_falso(addr, nodes):
        eventos.append("distribuido")
        return {"nodes": nodes, "elapsed_seconds": 50.0, "grid_ids": [],
                "total_jobs": 34, "workers": ["w1"], "worker_count": 1,
                "results": []}

    monkeypatch.setattr(benchmark, "run_baseline", baseline_falso)
    monkeypatch.setattr(benchmark, "_run_distributed", distribuido_falso)
    monkeypatch.setattr(
        benchmark, "_compare_results",
        lambda b, d: {"within_tolerance": True})

    benchmark.run_benchmark("localhost:50051", nodes=1, repeats=2,
                            reset_hook=lambda: eventos.append("reset"))

    assert eventos == ["baseline", "reset", "distribuido",
                       "baseline", "reset", "distribuido"]


def test_run_benchmark_exige_reset_si_hay_varias_repeticiones():
    with pytest.raises(ValueError, match="reset"):
        benchmark.run_benchmark("localhost:50051", nodes=1, repeats=2)


# ---------------------------------------------------------------
# Reutilización del baseline entre escenarios (--baseline-file)
# ---------------------------------------------------------------

def _parchar_benchmark(monkeypatch, llamadas_baseline):
    def baseline_falso():
        llamadas_baseline.append(1)
        return {"completed_jobs": 34, "elapsed_seconds": 100.0,
                "run_id": f"b{len(llamadas_baseline)}", "results": []}

    def distribuido_falso(addr, nodes):
        return {"nodes": nodes, "elapsed_seconds": 50.0, "grid_ids": [],
                "total_jobs": 34, "workers": ["w1"], "worker_count": 1,
                "results": []}

    monkeypatch.setattr(benchmark, "run_baseline", baseline_falso)
    monkeypatch.setattr(benchmark, "_run_distributed", distribuido_falso)
    monkeypatch.setattr(benchmark, "_compare_results",
                        lambda b, d: {"within_tolerance": True})


def test_baseline_file_se_crea_y_se_reutiliza(monkeypatch, tmp_path):
    llamadas = []
    _parchar_benchmark(monkeypatch, llamadas)
    archivo = tmp_path / "carpeta" / "baseline.json"

    for nodos in (1, 2):
        benchmark.run_benchmark("h:1", nodes=nodos, repeats=2,
                                reset_hook=lambda: None,
                                baseline_file=str(archivo))

    assert len(llamadas) == 2          # solo se midió en el primer escenario
    assert len(json.loads(archivo.read_text())["runs"]) == 2


def test_baseline_file_completa_las_corridas_que_faltan(monkeypatch, tmp_path):
    llamadas = []
    _parchar_benchmark(monkeypatch, llamadas)
    archivo = tmp_path / "baseline.json"
    archivo.write_text(json.dumps({"runs": [
        {"completed_jobs": 34, "elapsed_seconds": 90.0,
         "run_id": "previo", "results": []}]}))

    resultado = benchmark.run_benchmark(
        "h:1", nodes=1, repeats=3, reset_hook=lambda: None,
        baseline_file=str(archivo))

    assert len(llamadas) == 2
    assert len(json.loads(archivo.read_text())["runs"]) == 3
    assert resultado["repetitions"][0]["baseline_run_id"] == "previo"


def test_baseline_file_rechaza_un_baseline_incompleto(monkeypatch, tmp_path):
    _parchar_benchmark(monkeypatch, [])
    archivo = tmp_path / "baseline.json"
    archivo.write_text(json.dumps({"runs": [
        {"completed_jobs": 10, "elapsed_seconds": 90.0,
         "run_id": "malo", "results": []}]}))

    with pytest.raises(RuntimeError, match="34"):
        benchmark.run_benchmark("h:1", nodes=1, repeats=1,
                                baseline_file=str(archivo))
