"""Pipeline de Regresion Lineal (Ridge/Lasso). Asignado a: Diego L.

Config: {"model": "ridge"|"lasso", "alpha": float, "normalize": bool}
Metricas: val_rmse, val_r2, test_rmse, test_r2
"""
import os
import pickle
import time

from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pipelines.base import BasePipeline
from shared.utils import atomic_write_bytes, set_global_seed


class LinearPipeline(BasePipeline):
    def run(self, on_progress=None, resume_checkpoint=None):
        # La regresion lineal tarda segundos: no tiene epocas ni checkpoints,
        # asi que on_progress y resume_checkpoint no se usan.
        kind = str(self.config.get("model", "ridge")).lower()
        if kind not in ("ridge", "lasso"):
            raise ValueError(f"model debe ser 'ridge' o 'lasso', no {kind!r}")
        alpha = float(self.config.get("alpha", 1.0))
        normalize = bool(self.config.get("normalize", True))

        set_global_seed(self.seed)
        data = self.load_tabular_data()

        if kind == "ridge":
            estimator = Ridge(alpha=alpha)
        else:
            estimator = Lasso(alpha=alpha, max_iter=10000, random_state=self.seed)
        steps = [("scaler", StandardScaler())] if normalize else []
        model = Pipeline(steps + [("reg", estimator)])

        t0 = time.perf_counter()
        model.fit(data.X_train, data.y_train)
        train_seconds = time.perf_counter() - t0

        metrics = {}
        metrics.update(self.regression_metrics(data.y_val, model.predict(data.X_val), "val"))
        metrics.update(self.regression_metrics(data.y_test, model.predict(data.X_test), "test"))

        model_path = os.path.join(self.results_dir, "model.pkl")
        atomic_write_bytes(model_path, pickle.dumps(
            {"model": model, "feature_names": data.feature_names}))
        self.save_metrics(metrics)

        return {"metrics": metrics, "model_path": model_path, "train_seconds": train_seconds}
