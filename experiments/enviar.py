"""Envia un experimento CNN al coordinador, espera y guarda los resultados.

Uso (desde la raiz del repo):
    python -m experiments.enviar experiments/cnn_referencia.json [--coordinador host:50051]

Se envia un grid search por semilla. Reenviar el mismo archivo no repite trabajos.
"""
import argparse
import json
import time

import grpc

from proto import training_service_pb2 as pb
from proto import training_service_pb2_grpc as pb_grpc
from shared.constants import COORDINATOR_PORT, DATASET_VERSION


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experimento")
    parser.add_argument("--coordinador", default=f"localhost:{COORDINATOR_PORT}")
    args = parser.parse_args()
    with open(args.experimento, encoding="utf-8") as f:
        exp = json.load(f)

    stub = pb_grpc.CoordinatorStub(grpc.insecure_channel(args.coordinador))
    grids = {}
    for seed in exp["seeds"]:
        r = stub.SubmitGridSearch(pb.GridSearchRequest(
            model_type=pb.CNN,
            base_config_json=json.dumps(exp["base_config"]),
            param_grid_json=json.dumps(exp["param_grid"]),
            dataset_version=DATASET_VERSION, seed=seed), timeout=10)
        grids[seed] = r
        print(f"semilla {seed}: grid {r.grid_id[:8]}, {r.total_jobs} trabajos", flush=True)

    while True:
        res = {s: stub.GetGridResult(pb.GetGridResultRequest(grid_id=g.grid_id), timeout=10)
               for s, g in grids.items()}
        if all(r.finished for r in res.values()):
            break
        time.sleep(5)

    # los job_ids vienen en el orden del producto cartesiano (claves ordenadas)
    from coordinator.grid import generate_grid
    configs = generate_grid(exp["base_config"], exp["param_grid"])
    filas = []
    for seed, r in res.items():
        config_de = dict(zip(grids[seed].job_ids, configs))
        for j in r.results:
            filas.append({
                "job_id": j.job_id, "grid_id": r.grid_id, "seed": seed,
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
