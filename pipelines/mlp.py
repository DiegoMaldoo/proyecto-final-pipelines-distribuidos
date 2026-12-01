"""Pipeline MLP (PyTorch, solo CPU). Asignado a: Diego L.

Misma tarea que el lineal (predecir num_lidar_pts), pero con una red neuronal.

Config: {"hidden_layers": [64, 32] (o un entero), "learning_rate": float, "epochs": int,
         "batch_size": int (opcional, 64), "num_threads": int (opcional, 1)}
Metricas: val_rmse, val_r2, test_rmse, test_r2

- Cada epoca llama on_progress(epoca, total_epocas, loss) y guarda un checkpoint en
  checkpoints/<job_id>/ckpt.pt (escritura atomica).
- Con resume_checkpoint=<ruta al ckpt.pt> continua desde la ultima epoca guardada y
  produce EXACTAMENTE las mismas metricas que un entrenamiento sin interrupciones.
"""
import io
import os
import time

import torch
from torch import nn

from pipelines.base import BasePipeline
from shared.utils import atomic_write_bytes, set_global_seed

CKPT_NAME = "ckpt.pt"


def _parse_hidden_layers(value):
    """Acepta 32, [64, 32] o "64,32" y devuelve una lista de enteros positivos."""
    if isinstance(value, str):
        value = [v for v in value.replace(" ", "").split(",") if v]
    if isinstance(value, (int, float)):
        value = [value]
    layers = [int(v) for v in value]
    if not layers or any(v <= 0 for v in layers):
        raise ValueError(f"hidden_layers invalido: {value!r}")
    return layers


def _build_network(n_inputs, hidden_layers):
    layers, prev = [], n_inputs
    for width in hidden_layers:
        layers += [nn.Linear(prev, width), nn.ReLU()]
        prev = width
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def _torch_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


class MLPPipeline(BasePipeline):
    def run(self, on_progress=None, resume_checkpoint=None):
        cfg = self.config
        hidden = _parse_hidden_layers(cfg.get("hidden_layers", [64, 32]))
        lr = float(cfg.get("learning_rate", 1e-3))
        epochs = int(cfg.get("epochs", 50))
        batch_size = int(cfg.get("batch_size", 64))
        if epochs < 1 or batch_size < 1 or lr <= 0:
            raise ValueError("epochs, batch_size y learning_rate deben ser positivos")

        # 1 hilo = resultados identicos entre corridas y entre maquinas del mismo tipo.
        torch.set_num_threads(int(cfg.get("num_threads", 1)))
        set_global_seed(self.seed)
        data = self.load_tabular_data()

        # Estandarizar con estadisticas SOLO de entrenamiento (tambien el objetivo).
        X_train = torch.tensor(data.X_train, dtype=torch.float32)
        y_train = torch.tensor(data.y_train, dtype=torch.float32).unsqueeze(1)
        x_mean, x_std = X_train.mean(0), X_train.std(0, unbiased=False)
        x_std = torch.where(x_std < 1e-8, torch.ones_like(x_std), x_std)
        y_mean, y_std = y_train.mean(), y_train.std(unbiased=False)
        y_std = torch.where(y_std < 1e-8, torch.ones_like(y_std), y_std)
        Xn = (X_train - x_mean) / x_std
        yn = (y_train - y_mean) / y_std

        model = _build_network(Xn.shape[1], hidden)   # pesos iniciales fijados por la semilla
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        shuffle_gen = torch.Generator().manual_seed(self.seed)  # orden de los lotes

        start_epoch, elapsed_before = 0, 0.0
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            ckpt = torch.load(resume_checkpoint, weights_only=True)
            if ckpt["hidden_layers"] != hidden or ckpt["n_inputs"] != Xn.shape[1]:
                raise ValueError("El checkpoint no corresponde a esta configuracion")
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            shuffle_gen.set_state(ckpt["generator_state"])
            start_epoch = int(ckpt["epoch"])
            elapsed_before = float(ckpt["elapsed_seconds"])

        ckpt_path = os.path.join(self.checkpoint_dir, CKPT_NAME)
        n = Xn.shape[0]
        t0 = time.perf_counter()
        for epoch in range(start_epoch + 1, epochs + 1):
            model.train()
            order = torch.randperm(n, generator=shuffle_gen)
            total_loss = 0.0
            for i in range(0, n, batch_size):
                idx = order[i:i + batch_size]
                optimizer.zero_grad()
                loss = loss_fn(model(Xn[idx]), yn[idx])
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * len(idx)
            epoch_loss = total_loss / n

            atomic_write_bytes(ckpt_path, _torch_bytes({
                "epoch": epoch,
                "hidden_layers": hidden,
                "n_inputs": Xn.shape[1],
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "generator_state": shuffle_gen.get_state(),
                "elapsed_seconds": elapsed_before + (time.perf_counter() - t0),
            }))
            if on_progress is not None:
                on_progress(epoch, epochs, float(epoch_loss))
        train_seconds = elapsed_before + (time.perf_counter() - t0)

        model.eval()

        def predict(X):
            with torch.no_grad():
                Xt = (torch.tensor(X, dtype=torch.float32) - x_mean) / x_std
                return (model(Xt) * y_std + y_mean).squeeze(1).numpy()

        metrics = {}
        metrics.update(self.regression_metrics(data.y_val, predict(data.X_val), "val"))
        metrics.update(self.regression_metrics(data.y_test, predict(data.X_test), "test"))

        model_path = os.path.join(self.results_dir, "model.pt")
        atomic_write_bytes(model_path, _torch_bytes({
            "model_state": model.state_dict(),
            "hidden_layers": hidden,
            "feature_names": data.feature_names,
            "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std,
        }))
        self.save_metrics(metrics)

        return {"metrics": metrics, "model_path": model_path, "train_seconds": train_seconds}
