"""Envia un experimento al coordinador, espera y guarda los resultados.

Uso (desde la raiz del repo):
    python -m experiments.enviar experiments/cnn_referencia.json [--coordinador host:50051]

El archivo de experimento puede tener dos formas:

  1) Un solo modelo (CNN por defecto):
       {"nombre": ..., "modelo": "CNN", "base_config": {...},
        "param_grid": {...}, "seeds": [42]}

  2) Varios grids, por ejemplo para comparar modelos:
       {"nombre": ..., "grids": [
           {"modelo": "LINEAR", "base_config": {...}, "param_grid": {...}, "seeds": [42]},
           {"modelo": "MLP",    "base_config": {...}, "param_grid": {...}, "seeds": [42]}]}

Se envia un grid search por semilla. Reenviar el mismo archivo no repite trabajos.
"""
import argparse
import json
import time

import grpc

from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc
from shared.constants import COORDINATOR_PORT, DATASET_VERSION

MODELOS = {"LINEAR": pb.LINEAR, "MLP": pb.MLP, "CNN": pb.CNN}


def cargar_grids(exp):
    """Convierte un experimento en una lista de grids {modelo, base_config, param_grid, seed}."""
    if "grids" in exp:
        definiciones = exp["grids"]
    else:
        definiciones = [{
            "modelo": exp.get("modelo", "CNN"),
            "base_config": exp["base_config"],
            "param_grid": exp["param_grid"],
            "seeds": exp["seeds"],
        }]

    grids = []
    for definicion in definiciones:
        modelo = definicion.get("modelo", "CNN")
        if modelo not in MODELOS:
            raise ValueError(f"Modelo desconocido {modelo!r}; usa {sorted(MODELOS)}")
        if not definicion.get("seeds"):
            raise ValueError("El experimento necesita al menos una semilla en seeds")
        for seed in definicion["seeds"]:
            grids.append({
                "modelo": modelo,
                "base_config": definicion["base_config"],
                "param_grid": definicion["param_grid"],
                "seed": seed,
            })
    return grids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experimento")
    parser.add_argument("--coordinador", default=f"localhost:{COORDINATOR_PORT}")
    args = parser.parse_args()
    with open(args.experimento, encoding="utf-8") as f:
        exp = json.load(f)

    stub = pb_grpc.CoordinatorStub(grpc.insecure_channel(args.coordinador))
    enviados = []
    for grid in cargar_grids(exp):
        r = stub.SubmitGridSearch(pb.GridSearchRequest(
            model_type=MODELOS[grid["modelo"]],
            base_config_json=json.dumps(grid["base_config"]),
            param_grid_json=json.dumps(grid["param_grid"]),
            dataset_version=DATASET_VERSION, seed=grid["seed"]), timeout=10)
        enviados.append((grid, r))
        print(f"{grid['modelo']} semilla {grid['seed']}: grid {r.grid_id[:8]}, "
              f"{r.total_jobs} trabajos", flush=True)

    while True:
        res = [stub.GetGridResult(pb.GetGridResultRequest(grid_id=r.grid_id), timeout=10)
               for _, r in enviados]
        if all(x.finished for x in res):
            break
        time.sleep(5)

    # los job_ids vienen en el orden del producto cartesiano (claves ordenadas)
    from coordinator.grid import generate_grid
    filas = []
    for (grid, r), resultado in zip(enviados, res):
        configs = generate_grid(grid["base_config"], grid["param_grid"])
        config_de = dict(zip(r.job_ids, configs))
        for j in resultado.results:
            filas.append({
                "job_id": j.job_id, "grid_id": resultado.grid_id,
                "modelo": grid["modelo"], "seed": grid["seed"],
                "config": config_de[j.job_id], "estado": pb.JobState.Name(j.state),
                "worker_id": j.worker_id, "train_seconds": round(j.train_seconds, 1),
                "metricas": json.loads(j.metrics_json or "{}"),
            })
    salida = f"experiments/resultados/{exp['nombre']}.json"
    with open(salida, "w", encoding="utf-8") as f:
        json.dump(filas, f, indent=2)
    print(f"guardado en {salida}")


if __name__ == "__main__":
    main()
