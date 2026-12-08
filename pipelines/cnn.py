"""Pipeline CNN (PyTorch, solo CPU). Asignado a: Isaac.

Clasifica recortes de imagen (nuScenes mini) en CNN_CLASSES = vehiculo / peaton / otros.

Config: {"filters": int (16), "learning_rate": float (1e-3), "epochs": int (10),
         "image_size": int (64), "batch_size": int (opcional, 64),
         "num_threads": int (opcional, 1), "class_weights": bool (opcional, True)}
class_weights=False entrena con la perdida sin ponderar (experimento de desbalance).
Rutas sobrescribibles por config (para pruebas): "crops_npy", "crops_csv", "split_json",
         "results_dir", "checkpoints_dir".
Metricas: val_accuracy, val_balanced_accuracy, val_confusion_matrix,
          test_accuracy, test_balanced_accuracy, test_confusion_matrix

- Particion POR ESCENA (particion_escenas.json), nunca aleatoria.
- Media/desviacion de normalizacion y pesos de clase se calculan SOLO con entrenamiento.
- Los recortes se mantienen en uint8; se pasan a float32 y se normalizan POR LOTE.
- Cada epoca guarda checkpoints/<job_id>/ckpt.pt (atomico) y luego llama a
  on_progress(epoca, total_epocas, loss).
- Con resume_checkpoint=<ruta al ckpt.pt> continua desde la ultima epoca guardada y
  produce EXACTAMENTE las mismas metricas que un entrenamiento sin interrupciones.
"""
import io
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from pipelines.base import SCENE_COLUMN, BasePipeline
from shared.constants import CNN_CLASSES, CROP_METADATA_CSV, CROPS_NPY, SPLIT_JSON
from shared.utils import atomic_write_bytes, set_global_seed

CKPT_NAME = "ckpt.pt"
LABEL_COLUMN = "label"
INDEX_COLUMN = "crop_index"
MIN_IMAGE_SIZE = 8          # con 3 MaxPool de 2x2 hace falta al menos 8x8
EVAL_BATCH = 256
DEFAULTS = {"filters": 16, "learning_rate": 1e-3, "epochs": 10, "image_size": 64, "batch_size": 64}


# ------------------------------------------------------------------ config
def _entero_positivo(cfg, nombre):
    valor = cfg.get(nombre, DEFAULTS[nombre])
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or valor != int(valor):
        raise ValueError(f"{nombre} debe ser un entero positivo, se recibio {valor!r}")
    if valor < 1:
        raise ValueError(f"{nombre} debe ser un entero positivo (>= 1), se recibio {valor!r}")
    return int(valor)


def _validar_config(cfg):
    """Devuelve la config ya limpia (tipos correctos) o lanza ValueError en espanol."""
    lr = cfg.get("learning_rate", DEFAULTS["learning_rate"])
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not lr > 0:
        raise ValueError(f"learning_rate debe ser un numero mayor que 0, se recibio {lr!r}")
    limpia = {
        "filters": _entero_positivo(cfg, "filters"),
        "learning_rate": float(lr),
        "epochs": _entero_positivo(cfg, "epochs"),
        "image_size": _entero_positivo(cfg, "image_size"),
        "batch_size": _entero_positivo(cfg, "batch_size"),
        "num_threads": int(cfg.get("num_threads", 1)),
        "class_weights": cfg.get("class_weights", True),
    }
    if not isinstance(limpia["class_weights"], bool):
        raise ValueError(f"class_weights debe ser true o false, "
                         f"se recibio {limpia['class_weights']!r}")
    if limpia["image_size"] < MIN_IMAGE_SIZE:
        raise ValueError(f"image_size debe ser al menos {MIN_IMAGE_SIZE} "
                         f"(la red reduce la imagen a la mitad 3 veces), "
                         f"se recibio {limpia['image_size']}")
    if limpia["num_threads"] < 1:
        raise ValueError(f"num_threads debe ser >= 1, se recibio {limpia['num_threads']}")
    return limpia


# ------------------------------------------------------------------- datos
def _cargar_datos(cfg):
    """Lee recortes + metadatos y devuelve {'train'|'val'|'test': (imagenes uint8, etiquetas)}."""
    import pandas as pd

    npy_path = cfg.get("crops_npy", CROPS_NPY)
    csv_path = cfg.get("crops_csv", CROP_METADATA_CSV)
    split_path = cfg.get("split_json", SPLIT_JSON)
    for ruta, quien in ((npy_path, "los recortes"), (csv_path, "los metadatos de recortes"),
                        (split_path, "la particion")):
        if not os.path.exists(ruta):
            raise FileNotFoundError(f"No existe {ruta}. Pidele {quien} a Enrique.")

    df = pd.read_csv(csv_path)
    for col in (INDEX_COLUMN, LABEL_COLUMN, SCENE_COLUMN):
        if col not in df.columns:
            raise ValueError(f"Falta la columna '{col}' en {csv_path}")
    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    # mmap: no sube los ~230 MB a RAM; solo se copian las filas que se usan.
    crops = np.load(npy_path, mmap_mode="r")
    if crops.ndim != 4 or crops.dtype != np.uint8:
        raise ValueError(f"recortes.npy debe ser (N, alto, ancho, canales) uint8; "
                         f"llego {crops.shape} {crops.dtype}")
    indices = df[INDEX_COLUMN].to_numpy()
    if indices.min() < 0 or indices.max() >= crops.shape[0]:
        raise ValueError(f"crop_index fuera de rango: el .npy tiene {crops.shape[0]} recortes")

    desconocidas = sorted(set(df[LABEL_COLUMN]) - set(CNN_CLASSES))
    if desconocidas:
        raise ValueError(f"Etiquetas desconocidas en el CSV: {desconocidas}. "
                         f"Validas: {list(CNN_CLASSES)}")
    clase_de = {nombre: i for i, nombre in enumerate(CNN_CLASSES)}
    etiquetas = df[LABEL_COLUMN].map(clase_de).to_numpy(dtype=np.int64)

    datos = {}
    for nombre in ("train", "val", "test"):
        if nombre not in split:
            raise ValueError(f"La particion no trae la clave '{nombre}'")
        mascara = df[SCENE_COLUMN].isin(split[nombre]).to_numpy()
        if not mascara.any():
            raise ValueError(f"La particion '{nombre}' no tiene recortes en {csv_path}: "
                             f"ninguna de sus escenas aparece en el CSV")
        filas = indices[mascara]
        orden = np.argsort(filas, kind="stable")          # lectura en orden = mas rapida con mmap
        imgs = np.empty((len(filas),) + crops.shape[1:], dtype=np.uint8)
        imgs[orden] = crops[filas[orden]]
        datos[nombre] = (imgs, etiquetas[mascara])
    return datos


def _estadisticas_train(imagenes, etiquetas):
    """Media y desviacion por canal (escala 0-1) y pesos de clase, SOLO con entrenamiento."""
    n_canales = imagenes.shape[-1]
    suma = np.zeros(n_canales, dtype=np.float64)
    suma_cuad = np.zeros(n_canales, dtype=np.float64)
    por_canal = imagenes.shape[0] * imagenes.shape[1] * imagenes.shape[2]
    for i in range(0, imagenes.shape[0], 512):                # por trozos: no float32 de todo
        trozo = imagenes[i:i + 512].astype(np.float64) / 255.0
        suma += trozo.sum(axis=(0, 1, 2))
        suma_cuad += (trozo ** 2).sum(axis=(0, 1, 2))
    media = suma / por_canal
    std = np.sqrt(np.maximum(suma_cuad / por_canal - media ** 2, 0.0))
    std = np.where(std < 1e-8, 1.0, std)

    cuentas = np.bincount(etiquetas, minlength=len(CNN_CLASSES))
    vacias = [CNN_CLASSES[i] for i, c in enumerate(cuentas) if c == 0]
    if vacias:
        raise ValueError(f"La particion 'train' no tiene recortes de la(s) clase(s): {vacias}")
    pesos = len(etiquetas) / (len(CNN_CLASSES) * cuentas)      # clases raras pesan mas
    return (torch.tensor(media, dtype=torch.float32), torch.tensor(std, dtype=torch.float32),
            torch.tensor(pesos, dtype=torch.float32))


def _preparar_lote(imagenes, idx, image_size, media, std):
    """uint8 (N,H,W,C) -> float32 (n,C,s,s) normalizado. Solo convierte las filas del lote."""
    x = torch.from_numpy(imagenes[idx]).permute(0, 3, 1, 2).float().div_(255.0)
    if x.shape[-1] != image_size or x.shape[-2] != image_size:
        x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
    return (x - media.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


# ------------------------------------------------------------------- modelo
def _construir_red(filters, n_canales=3):
    """3 bloques Conv-ReLU-MaxPool (f, 2f, 4f filtros) + promedio global + capa lineal."""
    capas, previo = [], n_canales
    for ancho in (filters, 2 * filters, 4 * filters):
        capas += [nn.Conv2d(previo, ancho, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]
        previo = ancho
    capas += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(previo, len(CNN_CLASSES))]
    return nn.Sequential(*capas)


def _torch_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _evaluar(modelo, imagenes, etiquetas, image_size, media, std, prefijo):
    """Metricas de una particion: accuracy, balanced_accuracy y matriz de confusion 3x3."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    modelo.eval()
    predicciones = []
    with torch.no_grad():
        for i in range(0, len(imagenes), EVAL_BATCH):
            idx = np.arange(i, min(i + EVAL_BATCH, len(imagenes)))
            x = _preparar_lote(imagenes, idx, image_size, media, std)
            predicciones.append(modelo(x).argmax(dim=1).numpy())
    pred = np.concatenate(predicciones)
    clases = list(range(len(CNN_CLASSES)))
    return {
        f"{prefijo}_accuracy": float(accuracy_score(etiquetas, pred)),
        f"{prefijo}_balanced_accuracy": float(balanced_accuracy_score(etiquetas, pred)),
        f"{prefijo}_confusion_matrix": confusion_matrix(etiquetas, pred, labels=clases).tolist(),
    }


class CNNPipeline(BasePipeline):
    def run(self, on_progress=None, resume_checkpoint=None):
        cfg = _validar_config(self.config)          # antes de leer datos: falla rapido
        epochs, batch_size = cfg["epochs"], cfg["batch_size"]
        image_size = cfg["image_size"]

        # 1 hilo = resultados identicos entre corridas y entre maquinas del mismo tipo.
        torch.set_num_threads(cfg["num_threads"])
        set_global_seed(self.seed)
        datos = _cargar_datos(self.config)
        X_train, y_train = datos["train"]
        media, std, pesos = _estadisticas_train(X_train, y_train)
        y_train_t = torch.from_numpy(y_train)

        modelo = _construir_red(cfg["filters"], X_train.shape[-1])  # pesos iniciales: semilla
        optimizador = torch.optim.Adam(modelo.parameters(), lr=cfg["learning_rate"])
        perdida_fn = nn.CrossEntropyLoss(weight=pesos if cfg["class_weights"] else None)
        gen_lotes = torch.Generator().manual_seed(self.seed)        # orden de los lotes

        # Lo que debe coincidir para poder reanudar (epochs NO: se puede alargar el entrenamiento).
        firma = {"filters": cfg["filters"], "image_size": image_size,
                 "learning_rate": cfg["learning_rate"], "batch_size": batch_size,
                 "n_canales": int(X_train.shape[-1]), "clases": list(CNN_CLASSES),
                 "class_weights": cfg["class_weights"]}

        epoca_inicial, segundos_previos = 0, 0.0
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            ckpt = torch.load(resume_checkpoint, weights_only=True)
            if ckpt.get("firma") != firma:
                raise ValueError("El checkpoint no corresponde a esta configuracion "
                                 f"(checkpoint: {ckpt.get('firma')}, actual: {firma})")
            modelo.load_state_dict(ckpt["model_state"])
            optimizador.load_state_dict(ckpt["optimizer_state"])
            gen_lotes.set_state(ckpt["generator_state"])
            epoca_inicial = int(ckpt["epoch"])
            segundos_previos = float(ckpt["elapsed_seconds"])

        ckpt_path = os.path.join(self.checkpoint_dir, CKPT_NAME)
        n = len(X_train)
        t0 = time.perf_counter()
        for epoca in range(epoca_inicial + 1, epochs + 1):
            modelo.train()
            orden = torch.randperm(n, generator=gen_lotes)
            perdida_total = 0.0
            for i in range(0, n, batch_size):
                idx = orden[i:i + batch_size]
                x = _preparar_lote(X_train, idx.numpy(), image_size, media, std)
                optimizador.zero_grad()
                perdida = perdida_fn(modelo(x), y_train_t[idx])
                perdida.backward()
                optimizador.step()
                perdida_total += perdida.item() * len(idx)
            perdida_epoca = perdida_total / n

            atomic_write_bytes(ckpt_path, _torch_bytes({
                "epoch": epoca,
                "firma": firma,
                "model_state": modelo.state_dict(),
                "optimizer_state": optimizador.state_dict(),
                "generator_state": gen_lotes.get_state(),
                "elapsed_seconds": segundos_previos + (time.perf_counter() - t0),
            }))
            if on_progress is not None:
                on_progress(epoca, epochs, float(perdida_epoca))
        train_seconds = segundos_previos + (time.perf_counter() - t0)

        metricas = {}
        for nombre, prefijo in (("val", "val"), ("test", "test")):
            imgs, etiquetas = datos[nombre]
            metricas.update(_evaluar(modelo, imgs, etiquetas, image_size, media, std, prefijo))

        model_path = os.path.join(self.results_dir, "model.pt")
        atomic_write_bytes(model_path, _torch_bytes({
            "model_state": modelo.state_dict(),
            "filters": cfg["filters"], "image_size": image_size,
            "classes": list(CNN_CLASSES), "mean": media, "std": std,
        }))
        self.save_metrics(metricas)

        return {"metrics": metricas, "model_path": model_path, "train_seconds": train_seconds}
