from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data/")

objects_path = DATA_DIR / "objetos.csv"
crops_path = DATA_DIR / "recortes.npy"
metadata_path = DATA_DIR / "recortes_metadata.csv"

# 1. Validar objetos.csv
objects = pd.read_csv(objects_path)

print("\n=== OBJETOS ===")
print("Filas:", len(objects))
print("Columnas:", len(objects.columns))
print("Escenas:", objects["scene_token"].nunique())
print("Columnas:", objects.columns.tolist())

# 2. Validar recortes_metadata.csv
metadata = pd.read_csv(metadata_path)

print("\n=== METADATOS ===")
print("Filas:", len(metadata))
print("Escenas:", metadata["scene_token"].nunique())
print("Índices consecutivos:",
      metadata["crop_index"].tolist() == list(range(len(metadata))))
print("\nDistribución de clases:")
print(metadata["label"].value_counts())

# 3. Validar recortes.npy sin cargarlo completo en RAM
crops = np.load(crops_path, mmap_mode="r")

print("\n=== RECORTES ===")
print("Forma:", crops.shape)
print("Tipo:", crops.dtype)
print("Dimensiones esperadas:",
      crops.ndim == 4 and crops.shape[1:] == (64, 64, 3))
print("Tipo esperado:", crops.dtype == np.uint8)

# 4. Comprobar correspondencia entre imágenes y metadatos
print("\n=== CONSISTENCIA ===")
print("Mismo número de recortes y metadatos:",
      crops.shape[0] == len(metadata))
print("Anotaciones únicas en metadatos:",
      metadata["annotation_token"].nunique())
print("Valores de píxeles:", int(crops.min()), int(crops.max()))

print("\nValidación terminada.")
