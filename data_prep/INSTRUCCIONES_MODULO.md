# Módulo `data_prep/` — Responsable: **Enrique**

## ¿Qué hace?
Convierte nuScenes (mini, 10 escenas) en archivos listos para entrenar, **una sola vez**. Ningún worker lee nuScenes crudo.

## Archivos que debes crear (solo en `data_prep/`)
| Archivo | Contenido |
|---|---|
| `prepare_data.py` | Script principal (CLI) que genera los 3 archivos de salida |
| `split.py` | Partición por escena (train / val / test) |
| `verify_data.py` | Revisa forma, nulos y que la partición no mezcle escenas |

## Salidas (se guardan en `data/`, que NO se sube a GitHub)
1. `data/objetos.csv` — una fila por objeto: categoría, ancho, largo, alto, distancia al vehículo, visibilidad, `num_lidar_pts`, `num_radar_pts`, velocidad, `scene_token`.
2. `data/recortes.npy` — recortes de imagen 64×64 (RGB) + etiqueta agrupada (`vehiculo`, `peaton`, `otros`; ver `CNN_CLASSES`).
3. `data/particion_escenas.json` — `{"train": [scene_token...], "val": [...], "test": [...]}`. **Partición por escena**, no aleatoria. Misma para todo el equipo.

## Funciones exactas
- `build_objects_table(nuscenes_root: str, out_csv: str) -> None`
- `build_crops(nuscenes_root: str, out_npy: str, size: int = 64) -> None`
- `make_scene_split(scene_tokens: list[str], seed: int = DEFAULT_SEED) -> dict`
- `verify(data_dir: str) -> bool`

## Cómo compartir los datos
Los archivos pesan; **no van a GitHub**. Compártelos por Drive/USB y que cada quien los ponga en su carpeta `data/`.
Dependencia extra: `pip install -r requirements-dataprep.txt` (nuscenes-devkit).

## Reglas
- Rama: `feature/data-prep`.
