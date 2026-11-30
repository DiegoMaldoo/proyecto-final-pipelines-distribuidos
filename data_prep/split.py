
"""
Partición de escenas y validación cruzada.

IMPORTANTE:
- La búsqueda de particiones es exclusiva del mantenimiento del dataset.
- El worker nunca debe ejecutar la búsqueda.
- La partición oficial debe aprobarse explícitamente.
- Las escenas de test nunca participan en los folds.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any
import hashlib

import pandas as pd

from shared.constants import DEFAULT_SEED

from data_prep.config import (
    CLASSES,
    CLASS_WEIGHTS,
    CANDIDATE_SPLITS,
    CV_FOLDS,
    CV_VALIDATION_SCENES,
    EXPECTED_SCENE_COUNT,
    MIN_EXAMPLES_PER_CLASS,
    TRAIN_SCENES,
    VAL_SCENES,
    TEST_SCENES,
)


# ============================================================
# VALIDACIONES BÁSICAS
# ============================================================

def _validate_scene_tokens(scene_tokens: list[str]) -> list[str]:
    """Valida y normaliza una colección de identificadores de escena."""

    if isinstance(scene_tokens, (str, bytes)):
        raise TypeError(
            "scene_tokens debe ser una colección de identificadores, "
            "no una cadena individual."
        )

    tokens = list(scene_tokens)

    if not tokens:
        raise ValueError("No se recibieron escenas.")

    if any(
        not isinstance(token, str) or not token.strip()
        for token in tokens
    ):
        raise ValueError("Se encontraron scene_tokens vacíos o inválidos.")

    if len(tokens) != len(set(tokens)):
        raise ValueError("Se encontraron scene_tokens duplicados.")

    return tokens


def _deterministic_order(
    scene_tokens: list[str],
    seed: int = DEFAULT_SEED,
) -> list[str]:
    """
    Orden determinista de escenas.

    No utiliza random.shuffle(), por lo que el resultado no depende
    del estado global del generador aleatorio.
    """

    return sorted(
        scene_tokens,
        key=lambda token: hashlib.sha256(
            f"{seed}:{token}".encode("utf-8")
        ).hexdigest(),
    )


# ============================================================
# CONTEO DE CLASES POR ESCENA
# ============================================================

def scene_counts_from_metadata(
    metadata_path: str,
) -> dict[str, dict[str, int]]:
    """
    Obtiene el número de recortes por clase y escena.

    Retorna:
    {
        "scene_token_1": {
            "vehiculo": 100,
            "peaton": 50,
            "otros": 20
        },
        ...
    }
    """

    metadata = pd.read_csv(metadata_path)

    required_columns = {
        "scene_token",
        "label",
    }

    missing = required_columns - set(metadata.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas en los metadatos: {missing}"
        )

    if metadata.empty:
        raise ValueError("El archivo de metadatos está vacío.")

    if metadata["scene_token"].isna().any():
        raise ValueError("Hay scene_tokens nulos.")

    if metadata["label"].isna().any():
        raise ValueError("Hay etiquetas nulas.")

    unknown_classes = set(metadata["label"].unique()) - set(CLASSES)

    if unknown_classes:
        raise ValueError(
            f"Se encontraron clases desconocidas: {unknown_classes}"
        )

    counts = pd.crosstab(
        metadata["scene_token"],
        metadata["label"],
    )

    # Garantizar que todas las clases aparezcan como columnas.
    counts = counts.reindex(
        columns=CLASSES,
        fill_value=0,
    )

    result = {}

    for scene_token, row in counts.iterrows():
        result[str(scene_token)] = {
            class_name: int(row[class_name])
            for class_name in CLASSES
        }

    return result


# ============================================================
# VALIDACIÓN DE PARTICIONES
# ============================================================

def validate_partition(
    partition: dict[str, list[str]],
    scene_tokens: list[str],
    expected_sizes: tuple[int, int, int] | None = None,
) -> bool:
    """
    Comprueba que una partición:
    - Contenga train, val y test.
    - No tenga escenas repetidas.
    - No tenga escenas faltantes.
    - Respete los tamaños esperados.
    """

    scene_tokens = _validate_scene_tokens(scene_tokens)

    required_keys = {"train", "val", "test"}

    if set(partition.keys()) != required_keys:
        raise ValueError(
            "La partición debe contener exactamente "
            "'train', 'val' y 'test'."
        )

    train = _validate_scene_tokens(partition["train"])
    val = _validate_scene_tokens(partition["val"])
    test = _validate_scene_tokens(partition["test"])

    if expected_sizes is not None:
        actual_sizes = (
            len(train),
            len(val),
            len(test),
        )

        if actual_sizes != expected_sizes:
            raise ValueError(
                f"Tamaños incorrectos: {actual_sizes}. "
                f"Se esperaba: {expected_sizes}."
            )

    all_scenes = train + val + test

    if len(all_scenes) != len(set(all_scenes)):
        raise ValueError(
            "Hay escenas repetidas entre train, val y test."
        )

    if set(all_scenes) != set(scene_tokens):
        missing = set(scene_tokens) - set(all_scenes)
        extra = set(all_scenes) - set(scene_tokens)

        raise ValueError(
            f"La partición no coincide con las escenas disponibles. "
            f"Faltantes: {missing}. Extra: {extra}."
        )

    return True


# ============================================================
# EVALUACIÓN DEL BALANCE
# ============================================================

def _evaluate_partition(
    partition: dict[str, list[str]],
    scene_class_counts: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """
    Evalúa qué tan similares son las proporciones de clases
    de train, val y test respecto al conjunto completo.

    El score menor representa un mejor balance.
    """

    global_counts = {
        class_name: sum(
            scene_class_counts[scene][class_name]
            for scene in scene_class_counts
        )
        for class_name in CLASSES
    }

    global_total = sum(global_counts.values())

    if global_total == 0:
        raise ValueError("No existen ejemplos para evaluar.")

    global_proportions = {
        class_name: global_counts[class_name] / global_total
        for class_name in CLASSES
    }

    partition_results = {}
    partition_scores = []

    for partition_name in ("train", "val", "test"):

        scenes = partition[partition_name]

        class_counts = {
            class_name: sum(
                scene_class_counts[scene][class_name]
                for scene in scenes
            )
            for class_name in CLASSES
        }

        total = sum(class_counts.values())

        if total == 0:
            raise ValueError(
                f"La partición {partition_name} está vacía."
            )

        proportions = {
            class_name: class_counts[class_name] / total
            for class_name in CLASSES
        }

        class_errors = {
            class_name: abs(
                proportions[class_name]
                - global_proportions[class_name]
            )
            for class_name in CLASSES
        }

        weighted_error = sum(
            CLASS_WEIGHTS[class_name]
            * class_errors[class_name]
            for class_name in CLASSES
        )

        partition_scores.append(weighted_error)

        partition_results[partition_name] = {
            "scene_count": len(scenes),
            "example_count": total,
            "class_counts": class_counts,
            "class_proportions": proportions,
            "class_errors": class_errors,
            "weighted_error": weighted_error,
        }

    global_score = sum(partition_scores) / len(partition_scores)

    return {
        "score": global_score,
        "global_class_counts": global_counts,
        "global_class_proportions": global_proportions,
        "partitions": partition_results,
    }


# ============================================================
# BÚSQUEDA EXPERIMENTAL DE PARTICIONES
# ============================================================

def search_best_partition(
    scene_class_counts: dict[str, dict[str, int]],
    seed: int = DEFAULT_SEED,
    min_examples_per_class: int = MIN_EXAMPLES_PER_CLASS,
) -> dict[str, Any]:
    """
    Busca la mejor partición entre las estrategias configuradas.

    Esta función es exclusiva del mantenimiento del dataset.

    No debe ejecutarse automáticamente durante el arranque
    de los workers.
    """

    scene_tokens = _validate_scene_tokens(
        list(scene_class_counts.keys())
    )

    if len(scene_tokens) != EXPECTED_SCENE_COUNT:
        raise ValueError(
            f"Se esperaban {EXPECTED_SCENE_COUNT} escenas, "
            f"pero se recibieron {len(scene_tokens)}."
        )

    # Validar que cada escena tenga todas las clases.
    for scene, counts in scene_class_counts.items():

        missing_classes = set(CLASSES) - set(counts)

        if missing_classes:
            raise ValueError(
                f"La escena {scene} no contiene conteos para: "
                f"{missing_classes}"
            )

        if any(
            not isinstance(counts[class_name], int)
            or counts[class_name] < 0
            for class_name in CLASSES
        ):
            raise ValueError(
                f"Conteos inválidos en la escena {scene}."
            )

    ordered_scenes = _deterministic_order(
        scene_tokens,
        seed,
    )

    search_summary = {}
    candidates = []

    for sizes in CANDIDATE_SPLITS:

        train_size, val_size, test_size = sizes

        if train_size + val_size + test_size != len(scene_tokens):
            raise ValueError(
                f"La estrategia {sizes} no cubre todas las escenas."
            )

        best_candidate = None
        total_candidates = 0
        valid_candidates = 0

        for train in combinations(ordered_scenes, train_size):

            remaining = [
                scene
                for scene in ordered_scenes
                if scene not in train
            ]

            for val in combinations(remaining, val_size):

                test = [
                    scene
                    for scene in remaining
                    if scene not in val
                ]

                partition = {
                    "train": list(train),
                    "val": list(val),
                    "test": test,
                }

                total_candidates += 1

                evaluation = _evaluate_partition(
                    partition,
                    scene_class_counts,
                )

                # Exigir presencia mínima de cada clase
                # en cada partición.
                meets_minimum = all(
                    evaluation["partitions"][part]["class_counts"][class_name]
                    >= min_examples_per_class
                    for part in ("train", "val", "test")
                    for class_name in CLASSES
                )

                if not meets_minimum:
                    continue

                valid_candidates += 1

                candidate = {
                    "sizes": sizes,
                    "partition": partition,
                    "evaluation": evaluation,
                }

                if best_candidate is None:
                    best_candidate = candidate

                elif evaluation["score"] < best_candidate["evaluation"]["score"]:
                    best_candidate = candidate

        search_summary["/".join(map(str, sizes))] = {
            "total_candidates": total_candidates,
            "valid_candidates": valid_candidates,
            "best_score": (
                best_candidate["evaluation"]["score"]
                if best_candidate is not None
                else None
            ),
        }

        if best_candidate is not None:
            candidates.append(best_candidate)

    if not candidates:
        raise ValueError(
            "No se encontró ninguna partición que cumpla "
            "el mínimo de ejemplos por clase."
        )

    # Elegir la estrategia con menor score.
    selected = min(
        candidates,
        key=lambda candidate: candidate["evaluation"]["score"],
    )

    validate_partition(
        selected["partition"],
        scene_tokens,
        expected_sizes=selected["sizes"],
    )

    return {
        "seed": seed,
        "min_examples_per_class": min_examples_per_class,
        "selected_sizes": selected["sizes"],
        "selected_partition": selected["partition"],
        "selected_evaluation": selected["evaluation"],
        "internal_search_summary": search_summary,
    }


# ============================================================
# GENERACIÓN DE GROUP K-FOLD
# ============================================================

def generate_official_folds(
    approved_partition: dict[str, list[str]],
    n_splits: int = CV_FOLDS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Genera Group K-Fold sobre train + val.

    Para el protocolo actual:
    - 8 escenas de desarrollo.
    - 6 escenas de entrenamiento por fold.
    - 2 escenas de validación por fold.
    - 2 escenas de test completamente excluidas.

    Cada escena de desarrollo aparece exactamente una vez
    como validación.
    """

    if n_splits != CV_FOLDS:
        raise ValueError(
            f"El protocolo exige exactamente {CV_FOLDS} folds."
        )

    if set(approved_partition) != {"train", "val", "test"}:
        raise ValueError("La partición oficial tiene estructura inválida.")

    development_scenes = (
        list(approved_partition["train"])
        + list(approved_partition["val"])
    )

    test_scenes = set(approved_partition["test"])

    development_scenes = _validate_scene_tokens(
        development_scenes
    )

    if len(development_scenes) != TRAIN_SCENES + VAL_SCENES:
        raise ValueError(
            "Se requieren exactamente 8 escenas de desarrollo."
        )

    if len(test_scenes) != TEST_SCENES:
        raise ValueError(
            "Se requieren exactamente 2 escenas de test."
        )

    if set(development_scenes) & test_scenes:
        raise ValueError(
            "Hay escenas de test dentro del conjunto de desarrollo."
        )

    ordered_scenes = _deterministic_order(
        development_scenes,
        seed,
    )

    folds = []

    for fold_index in range(n_splits):

        start = fold_index * CV_VALIDATION_SCENES
        end = start + CV_VALIDATION_SCENES

        validation_scenes = ordered_scenes[start:end]

        validation_set = set(validation_scenes)

        training_scenes = [
            scene
            for scene in ordered_scenes
            if scene not in validation_set
        ]

        folds.append({
            "fold": fold_index + 1,
            "train": training_scenes,
            "val": validation_scenes,
        })

    result = {
        "seed": seed,
        "n_splits": n_splits,
        "folds": folds,
    }

    validate_folds(
        result,
        approved_partition,
    )

    return result


# ============================================================
# VALIDACIÓN DE FOLDS
# ============================================================

def validate_folds(
    folds_document: dict[str, Any],
    approved_partition: dict[str, list[str]],
) -> bool:
    """
    Comprueba que los folds:
    - Tengan la cantidad correcta.
    - No mezclen train y val.
    - No incluyan escenas de test.
    - Cubran las 8 escenas de desarrollo.
    - Utilicen cada escena exactamente una vez como validación.
    """

    folds = folds_document.get("folds", [])

    if folds_document.get("n_splits") != CV_FOLDS:
        raise ValueError(
            f"Se esperaban {CV_FOLDS} folds."
        )

    if len(folds) != CV_FOLDS:
        raise ValueError(
            f"Se encontraron {len(folds)} folds."
        )

    development_scenes = (
        set(approved_partition["train"])
        | set(approved_partition["val"])
    )

    test_scenes = set(approved_partition["test"])

    validation_occurrences = []

    for expected_index, fold in enumerate(folds, start=1):

        if fold.get("fold") != expected_index:
            raise ValueError(
                f"Identificador incorrecto en fold {expected_index}."
            )

        train = set(fold["train"])
        val = set(fold["val"])

        if len(train) != TRAIN_SCENES + VAL_SCENES - CV_VALIDATION_SCENES:
            raise ValueError(
                f"Cantidad incorrecta de escenas train en fold {expected_index}."
            )

        if len(val) != CV_VALIDATION_SCENES:
            raise ValueError(
                f"Cantidad incorrecta de escenas val en fold {expected_index}."
            )

        if train & val:
            raise ValueError(
                f"Hay fuga entre train y val en fold {expected_index}."
            )

        if (train | val) != development_scenes:
            raise ValueError(
                f"El fold {expected_index} no cubre las escenas de desarrollo."
            )

        if (train | val) & test_scenes:
            raise ValueError(
                f"El fold {expected_index} incluye escenas de test."
            )

        validation_occurrences.extend(val)

    if len(validation_occurrences) != len(development_scenes):
        raise ValueError(
            "Las escenas no aparecen exactamente una vez como validación."
        )

    if set(validation_occurrences) != development_scenes:
        raise ValueError(
            "La validación cruzada no cubre todas las escenas de desarrollo."
        )

    if len(validation_occurrences) != len(set(validation_occurrences)):
        raise ValueError(
            "Una escena aparece más de una vez como validación."
        )

    return True
