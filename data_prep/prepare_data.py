
"""
Construcción de datos tabulares y recortes de imágenes
a partir de nuScenes mini.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import argparse
import os
import tempfile

from data_prep.config import (
    NUSCENES_VERSION,
    CROP_SIZE,
    OBJECTS_FILE,
    CROPS_FILE,
    CROP_METADATA_FILE,
)

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import BoxVisibility, view_points


# ============================================================
# CONFIGURACIÓN
# ============================================================


CAMERA_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


OBJECT_COLUMNS = [
    "annotation_token",
    "sample_token",
    "scene_token",
    "category",
    "width",
    "length",
    "height",
    "distance",
    "visibility", #Agregar visibility level 
    "visibility_level",
    "num_lidar_pts",
    "num_radar_pts",
    "velocity_x",
    "velocity_y",
    "velocity",
]


CROP_METADATA_COLUMNS = [
    "crop_index",
    "annotation_token",
    "sample_token",
    "scene_token",
    "category_original",
    "label",
    "camera_channel",
    "bbox_x_min",
    "bbox_y_min",
    "bbox_x_max",
    "bbox_y_max",
]


# ============================================================
# CARGA DEL DATASET
# ============================================================

def _load_nuscenes(nuscenes_root: str) -> NuScenes:
    """Carga nuScenes mini y comprueba que exista el directorio."""

    root = Path(nuscenes_root)

    if not root.exists():
        raise FileNotFoundError(
            f"No se encontró el directorio del dataset: {root}"
        )

    return NuScenes(
        version=NUSCENES_VERSION,
        dataroot=str(root),
        verbose=False,
    )


# ============================================================
# 1. EXTRACCIÓN TABULAR
# ============================================================

def build_objects_table(nuscenes_root: str, out_csv: str) -> None:
    """Genera objetos.csv con una fila por anotación de nuScenes."""

    nusc = _load_nuscenes(nuscenes_root)

    # Cachés para evitar consultas repetidas.
    sample_cache = {}
    ego_position_cache = {}
    category_cache = {}
    visibility_cache = {}

    rows = []

    annotations = sorted(
        nusc.sample_annotation,
        key=lambda annotation: annotation["token"],
    )

    for annotation in annotations:
        annotation_token = annotation["token"]
        sample_token = annotation["sample_token"]

        # Obtener muestra.
        if sample_token not in sample_cache:
            sample_cache[sample_token] = nusc.get(
                "sample", sample_token
            )

        sample = sample_cache[sample_token]

        # Obtener posición del vehículo ego.
        if sample_token not in ego_position_cache:
            lidar_token = sample["data"]["LIDAR_TOP"]

            lidar_record = nusc.get(
                "sample_data", lidar_token
            )

            ego_pose = nusc.get(
                "ego_pose", lidar_record["ego_pose_token"]
            )

            ego_position_cache[sample_token] = np.asarray(
                ego_pose["translation"],
                dtype=float,
            )

        ego_position = ego_position_cache[sample_token]

        # Obtener categoría original.
        instance_token = annotation["instance_token"]
        instance = nusc.get("instance", instance_token)
        category_token = instance["category_token"]

        if category_token not in category_cache:
            category_cache[category_token] = nusc.get(
                "category", category_token
            )["name"]

        category = category_cache[category_token]

        # Obtener visibilidad.
        visibility_token = annotation["visibility_token"]

        if visibility_token not in visibility_cache:
            visibility_cache[visibility_token] = nusc.get(
                "visibility", visibility_token
            )

        visibility_record = visibility_cache[visibility_token]
        visibility = visibility_record["description"]
        visibility_level = int(visibility_record["token"])

        # Dimensiones: width, length, height.
        width, length, height = annotation["size"]

        # Distancia del objeto respecto al vehículo ego.
        object_position = np.asarray(
            annotation["translation"],
            dtype=float,
        )

        distance = float(
            np.linalg.norm(object_position - ego_position)
        )

        # Velocidad estimada en coordenadas globales.
        velocity = np.asarray(
            nusc.box_velocity(annotation_token),
            dtype=float,
        )

        velocity_x = float(velocity[0])
        velocity_y = float(velocity[1])

        if np.isfinite(velocity_x) and np.isfinite(velocity_y):
            velocity_magnitude = float(
                np.hypot(velocity_x, velocity_y)
            )
        else:
            velocity_magnitude = np.nan

        rows.append({
            "annotation_token": annotation_token,
            "sample_token": sample_token,
            "scene_token": sample["scene_token"],
            "category": category,
            "width": float(width),
            "length": float(length),
            "height": float(height),
            "distance": distance,
            "visibility": visibility,
            "visibility_level": visibility_level,
            "num_lidar_pts": annotation["num_lidar_pts"],
            "num_radar_pts": annotation["num_radar_pts"],
            "velocity_x": velocity_x,
            "velocity_y": velocity_y,
            "velocity": velocity_magnitude,
        })

    df = pd.DataFrame(rows, columns=OBJECT_COLUMNS)

    output_path = Path(out_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("\nExtracción tabular completada.")
    print(f"Anotaciones procesadas: {len(df)}")
    print(f"Escenas: {df['scene_token'].nunique()}")
    print(f"Archivo generado: {output_path}")


# ============================================================
# 2. CLASIFICACIÓN DE CATEGORÍAS PARA CNN
# ============================================================

def map_category(category: str) -> str:
    """Agrupa categorías originales en tres clases."""

    if category.startswith("vehicle."):
        return "vehiculo"

    if category.startswith("human.pedestrian."):
        return "peaton"

    return "otros"


# ============================================================
# 3. PROYECCIÓN DE ANOTACIONES 3D SOBRE CÁMARAS
# ============================================================

def _project_annotation(
    nusc: NuScenes,
    annotation_token: str,
    sample: dict,
) -> dict | None:
    """Busca la proyección válida de mayor área entre las cámaras."""

    best_projection = None

    for channel in CAMERA_CHANNELS:
        sample_data_token = sample["data"].get(channel)

        if sample_data_token is None:
            continue

        image_path, boxes, intrinsic = nusc.get_sample_data(
            sample_data_token,
            box_vis_level=BoxVisibility.ANY,
            selected_anntokens=[annotation_token],
        )

        if not boxes or intrinsic is None:
            continue

        box = boxes[0]
        corners = box.corners()

        # Considerar esquinas delante del plano de la cámara.
        in_front = corners[2, :] > 1e-3

        if not np.any(in_front):
            continue

        projected = view_points(
            corners[:, in_front],
            intrinsic,
            normalize=True,
        )

        x_min = float(np.min(projected[0]))
        y_min = float(np.min(projected[1]))
        x_max = float(np.max(projected[0]))
        y_max = float(np.max(projected[1]))

        # Obtener dimensiones originales de la imagen.
        sample_data = nusc.get(
            "sample_data", sample_data_token
        )

        image_width = sample_data["width"]
        image_height = sample_data["height"]

        # Limitar coordenadas a la imagen.
        x_min = max(0.0, min(x_min, image_width))
        y_min = max(0.0, min(y_min, image_height))
        x_max = max(0.0, min(x_max, image_width))
        y_max = max(0.0, min(y_max, image_height))

        left = int(np.floor(x_min))
        top = int(np.floor(y_min))
        right = int(np.ceil(x_max))
        bottom = int(np.ceil(y_max))

        crop_width = right - left
        crop_height = bottom - top

        # Descartar recortes inválidos o demasiado pequeños.
        if crop_width < 2 or crop_height < 2:
            continue

        area = crop_width * crop_height

        if (
            best_projection is None
            or area > best_projection["area"]
        ):
            best_projection = {
                "image_path": image_path,
                "channel": channel,
                "bbox": (left, top, right, bottom),
                "area": area,
            }

    return best_projection


# ============================================================
# 4. GENERACIÓN DE RECORTES CUADRADOS
# ============================================================

def _make_square_crop(
    image: Image.Image,
    bbox: tuple[int, int, int, int],
    size: int,
) -> np.ndarray:
    """Extrae, conserva proporciones y redimensiona un recorte."""

    left, top, right, bottom = bbox

    crop = image.crop((left, top, right, bottom))

    width, height = crop.size
    side = max(width, height)

    # Crear lienzo cuadrado con relleno negro.
    square = Image.new(
        "RGB",
        (side, side),
        (0, 0, 0),
    )

    paste_x = (side - width) // 2
    paste_y = (side - height) // 2

    square.paste(crop, (paste_x, paste_y))

    resized = square.resize(
        (size, size),
        Image.Resampling.LANCZOS,
    )

    return np.asarray(resized, dtype=np.uint8)


# ============================================================
# 5. EXTRACCIÓN DE RECORTES Y METADATOS
# ============================================================


def build_crops(
    nuscenes_root: str,
    out_npy: str,
    size: int = CROP_SIZE,
) -> None:
    """
    Genera recortes RGB y metadatos desde nuScenes mini.

    Utiliza dos pasadas:
    1. Identifica proyecciones válidas.
    2. Genera los recortes directamente en un archivo NPY
       mediante memoria mapeada.

    No genera ni modifica particiones de escenas.
    """

    if size <= 0:
        raise ValueError("El tamaño del recorte debe ser positivo.")

    nusc = _load_nuscenes(nuscenes_root)

    output_path = Path(out_npy)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    metadata_path = output_path.with_name(
        CROP_METADATA_FILE
    )

    # --------------------------------------------------------
    # Preparar archivos temporales
    # --------------------------------------------------------

    npy_fd, temporary_npy_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}_",
        suffix=".npy",
        dir=output_path.parent,
    )
    os.close(npy_fd)

    csv_fd, temporary_csv_name = tempfile.mkstemp(
        prefix=f".{metadata_path.stem}_",
        suffix=".csv",
        dir=metadata_path.parent,
    )
    os.close(csv_fd)

    temporary_npy = Path(temporary_npy_name)
    temporary_csv = Path(temporary_csv_name)

    try:
        # Orden determinista de las muestras.
        samples = sorted(
            nusc.sample,
            key=lambda sample: sample["token"],
        )

        # ----------------------------------------------------
        # PASADA 1: identificar proyecciones válidas
        # ----------------------------------------------------

        projection_rows = []

        processed_annotations = 0
        discarded_annotations = 0

        for sample in samples:

            annotation_tokens = sorted(sample["anns"])

            for annotation_token in annotation_tokens:

                processed_annotations += 1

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

                projection = _project_annotation(
                    nusc,
                    annotation_token,
                    sample,
                )

                if projection is None:
                    discarded_annotations += 1
                    continue

                projection_rows.append({
                    "annotation_token": annotation_token,
                    "sample_token": sample["token"],
                    "scene_token": sample["scene_token"],
                    "category_original": category,
                    "label": map_category(category),
                    "image_path": str(projection["image_path"]),
                    "camera_channel": projection["channel"],
                    "bbox": projection["bbox"],
                })

        crop_count = len(projection_rows)

        # ----------------------------------------------------
        # PASADA 2: generar recortes en memoria mapeada
        # ----------------------------------------------------

        images = np.lib.format.open_memmap(
            temporary_npy,
            mode="w+",
            dtype=np.uint8,
            shape=(crop_count, size, size, 3),
        )

        metadata_rows = []

        current_sample_token = None
        image_cache = {}

        for crop_index, row in enumerate(projection_rows):

            # Liberar imágenes al cambiar de muestra.
            if row["sample_token"] != current_sample_token:
                image_cache.clear()
                current_sample_token = row["sample_token"]

            image_path = row["image_path"]

            if image_path not in image_cache:
                with Image.open(image_path) as source:
                    image_cache[image_path] = source.convert("RGB")

            crop = _make_square_crop(
                image_cache[image_path],
                row["bbox"],
                size,
            )

            images[crop_index] = crop

            left, top, right, bottom = row["bbox"]

            metadata_rows.append({
                "crop_index": crop_index,
                "annotation_token": row["annotation_token"],
                "sample_token": row["sample_token"],
                "scene_token": row["scene_token"],
                "category_original": row["category_original"],
                "label": row["label"],
                "camera_channel": row["camera_channel"],
                "bbox_x_min": left,
                "bbox_y_min": top,
                "bbox_x_max": right,
                "bbox_y_max": bottom,
            })

        # Asegurar que los datos se escriban en disco.
        images.flush()
        del images
        image_cache.clear()

        # ----------------------------------------------------
        # Guardar metadatos
        # ----------------------------------------------------

        metadata = pd.DataFrame(
            metadata_rows,
            columns=CROP_METADATA_COLUMNS,
        )

        metadata.to_csv(
            temporary_csv,
            index=False,
        )

        # ----------------------------------------------------
        # Publicar los dos resultados
        # ----------------------------------------------------

        os.replace(temporary_npy, output_path)
        os.replace(temporary_csv, metadata_path)

        # ----------------------------------------------------
        # Resumen
        # ----------------------------------------------------

        print("\nExtracción de recortes completada.")
        print(f"Anotaciones procesadas: {processed_annotations}")
        print(f"Recortes generados: {crop_count}")
        print(f"Anotaciones descartadas: {discarded_annotations}")
        print(
            f"Dimensiones: "
            f"({crop_count}, {size}, {size}, 3)"
        )
        print("Tipo de dato: uint8")
        print(f"Archivo de imágenes: {output_path}")
        print(f"Archivo de metadatos: {metadata_path}")

        if not metadata.empty:
            print("\nDistribución de clases:")
            print(metadata["label"].value_counts())

    finally:
        # Limpiar temporales si ocurre un error.
        if temporary_npy.exists():
            temporary_npy.unlink()

        if temporary_csv.exists():
            temporary_csv.unlink()


# ============================================================
# EJECUCIÓN DESDE CLI
# ============================================================


def prepare_dataset(
    nuscenes_root: str,
    output_dir: str | Path,
    objects_only: bool = False,
    crops_only: bool = False,
) -> None:
    """
    Ejecuta la preparación del dataset.

    Genera objetos.csv, recortes.npy y recortes_metadata.csv
    según las opciones seleccionadas.
    """

    if objects_only and crops_only:
        raise ValueError(
            "objects_only y crops_only son opciones incompatibles."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not crops_only:
        build_objects_table(
            nuscenes_root=nuscenes_root,
            out_csv=str(output_dir / OBJECTS_FILE),
        )

    if not objects_only:
        build_crops(
            nuscenes_root=nuscenes_root,
            out_npy=str(output_dir / CROPS_FILE),
            size=CROP_SIZE,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Preparación de datos de nuScenes mini."
    )

    parser.add_argument(
        "--nuscenes-root",
        required=True,
        help="Directorio donde se encuentra nuScenes mini.",
    )

    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directorio donde se guardarán los datos procesados.",
    )

    parser.add_argument(
        "--objects-only",
        action="store_true",
        help="Generar únicamente objetos.csv.",
    )

    parser.add_argument(
        "--crops-only",
        action="store_true",
        help="Generar únicamente recortes y metadatos.",
    )

    args = parser.parse_args()

    from data_prep.config import DATASET_ROOT

    output_dir = args.output_dir or str(DATASET_ROOT)

    prepare_dataset(
        nuscenes_root=args.nuscenes_root,
        output_dir=output_dir,
        objects_only=args.objects_only,
        crops_only=args.crops_only,
    )


if __name__ == "__main__":
    main()
