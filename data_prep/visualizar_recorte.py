
import matplotlib.pyplot as plt
from PIL import Image
from nuscenes.nuscenes import NuScenes

from data_prep.prepare_data import (
    _project_annotation,
    _make_square_crop,
    map_category,
)

NUSCENES_PATH = "/Users/enrique/datasets/nuscenes"
MUESTRAS_POR_CLASE = 3

nusc = NuScenes(
    version="v1.0-mini",
    dataroot=NUSCENES_PATH,
    verbose=False,
)

seleccionados = {
    "vehiculo": [],
    "peaton": [],
    "otros": [],
}

# Buscar anotaciones de las tres clases
for sample in nusc.sample:
    for annotation_token in sample["anns"]:

        annotation = nusc.get(
            "sample_annotation",
            annotation_token,
        )

        instance = nusc.get(
            "instance",
            annotation["instance_token"],
        )

        category = nusc.get(
            "category",
            instance["category_token"],
        )["name"]

        label = map_category(category)

        if len(seleccionados[label]) >= MUESTRAS_POR_CLASE:
            continue

        projection = _project_annotation(
            nusc,
            annotation_token,
            sample,
        )

        if projection is None:
            continue

        image = Image.open(
            projection["image_path"]
        ).convert("RGB")

        crop = _make_square_crop(
            image,
            projection["bbox"],
            size=64,
        )

        seleccionados[label].append({
            "crop": crop,
            "category": category,
            "channel": projection["channel"],
            "bbox": projection["bbox"],
        })

    if all(
        len(items) >= MUESTRAS_POR_CLASE
        for items in seleccionados.values()
    ):
        break

# Mostrar resultados
fig, axes = plt.subplots(3, 3, figsize=(9, 9))

for row, (label, items) in enumerate(seleccionados.items()):
    for col in range(MUESTRAS_POR_CLASE):
        ax = axes[row, col]

        if col < len(items):
            item = items[col]
            ax.imshow(item["crop"])
            ax.set_title(
                f"{label}\n{item['category']}\n{item['channel']}",
                fontsize=8,
            )
        else:
            ax.set_title("Sin muestra válida")

        ax.axis("off")

plt.tight_layout()
plt.show()

for label, items in seleccionados.items():
    print(f"{label}: {len(items)} recortes")
