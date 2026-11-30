
"""Analiza particiones 6/2/2 por escena sin modificar los datos.

Evalúa todas las combinaciones posibles:
- 2 escenas para test.
- 2 de las restantes para validation.
- Las 6 restantes para train.

Prioriza que las tres clases estén representadas y que sus
proporciones sean similares a las del dataset completo.
"""

from itertools import combinations
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
METADATA_PATH = ROOT / "data" / "recortes_metadata.csv"

LABELS = ["vehiculo", "peaton", "otros"]

CURRENT_SPLIT = {
    "train": [
        "fcbccedd61424f1b85dcbf8f897f9754",
        "6f83169d067343658251f72e1dd17dbc",
        "d25718445d89453381c659b9c8734939",
        "c5224b9b454b4ded9b5d2d2634bbda8a",
        "2fc3753772e241f2ab2cd16a784cc680",
        "325cef682f064c55a255f2625c533b75",
    ],
    "val": [
        "cc8c0bf57f984915a77078b10eb33198",
        "bebf5f5b2a674631ab5c88fd1aa9e87a",
    ],
    "test": [
        "de7d80a1f5fb4c3e82ce8a4f213b450a",
        "e233467e827140efa4b42d2b4c435855",
    ],
}


def load_scene_counts():
    metadata = pd.read_csv(METADATA_PATH)

    required = {"scene_token", "label"}
    missing = required - set(metadata.columns)

    if missing:
        raise ValueError(f"Faltan columnas: {sorted(missing)}")

    unexpected = set(metadata["label"].dropna().unique()) - set(LABELS)

    if unexpected:
        raise ValueError(f"Etiquetas inesperadas: {unexpected}")

    counts = (
        metadata.groupby(["scene_token", "label"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=LABELS, fill_value=0)
    )

    return counts.astype(int)


def distribution(scene_counts, scenes):
    selected = scene_counts.loc[list(scenes)]
    class_counts = selected.sum(axis=0)
    total = int(class_counts.sum())

    percentages = (
        class_counts / total * 100
        if total
        else class_counts * 0
    )

    return {
        "scenes": len(scenes),
        "crops": total,
        "counts": class_counts.to_dict(),
        "percentages": percentages.to_dict(),
    }


def calculate_score(distributions, global_percentages):
    """Menor score = proporciones más parecidas al dataset completo."""

    errors = []

    for split_name in ["train", "val", "test"]:
        split_percentages = distributions[split_name]["percentages"]

        for label in LABELS:
            difference = (
                split_percentages[label] - global_percentages[label]
            )
            errors.append(difference ** 2)

    return sum(errors) / len(errors)


def analyze():
    scene_counts = load_scene_counts()
    scenes = sorted(scene_counts.index.tolist())

    if len(scenes) != 10:
        raise ValueError(
            f"Se esperaban 10 escenas, se encontraron {len(scenes)}."
        )

    global_counts = scene_counts.sum(axis=0)
    global_percentages = (
        global_counts / global_counts.sum() * 100
    ).to_dict()

    print("\nDISTRIBUCIÓN GLOBAL")
    print(f"Escenas: {len(scenes)}")
    print(f"Recortes: {int(global_counts.sum())}")

    for label in LABELS:
        print(
            f"  {label:10s}: {global_counts[label]:5d} "
            f"({global_percentages[label]:6.2f}%)"
        )

    candidates = []

    # Elegir las dos escenas de test.
    for test_scenes in combinations(scenes, 2):
        remaining = [s for s in scenes if s not in test_scenes]

        # Elegir dos de las ocho restantes para validation.
        for val_scenes in combinations(remaining, 2):
            train_scenes = [
                s for s in remaining if s not in val_scenes
            ]

            splits = {
                "train": train_scenes,
                "val": list(val_scenes),
                "test": list(test_scenes),
            }

            distributions = {
                name: distribution(scene_counts, selected)
                for name, selected in splits.items()
            }

            # Las tres clases deben aparecer en cada conjunto.
            all_classes_present = all(
                all(
                    distributions[name]["counts"][label] > 0
                    for label in LABELS
                )
                for name in splits
            )

            score = calculate_score(
                distributions,
                global_percentages,
            )

            candidates.append({
                "score": score,
                "valid": all_classes_present,
                "splits": splits,
                "distributions": distributions,
            })

    # Menor score primero; las particiones completas tienen prioridad.
    candidates.sort(
        key=lambda candidate: (
            not candidate["valid"],
            candidate["score"],
        )
    )

    
    valid_candidates = [
        candidate for candidate in candidates if candidate["valid"]
    ]


    # Tercera evaluación: mínimo de 500 ejemplos por clase
    # en train, validation y test.
    MIN_CLASS_COUNT = 500

    robust_candidates = [
        candidate
        for candidate in valid_candidates
        if all(
            candidate["distributions"][split_name]["counts"][label]
            >= MIN_CLASS_COUNT
            for split_name in ["train", "val", "test"]
            for label in LABELS
        )
    ]

    # Error de distribución de test y validation.
    # Se prioriza test porque es la evaluación final.
    def evaluation_score(candidate):
        test_error = sum(
            (
                candidate["distributions"]["test"]["percentages"][label]
                - global_percentages[label]
            ) ** 2
            for label in LABELS
        )

        val_error = sum(
            (
                candidate["distributions"]["val"]["percentages"][label]
                - global_percentages[label]
            ) ** 2
            for label in LABELS
        )

        train_error = sum(
            (
                candidate["distributions"]["train"]["percentages"][label]
                - global_percentages[label]
            ) ** 2
            for label in LABELS
        )

        return 0.50 * test_error + 0.30 * val_error + 0.20 * train_error

    robust_candidates.sort(key=evaluation_score)

    print("\nTERCERA EVALUACIÓN")
    print(
        "Candidatos con al menos",
        MIN_CLASS_COUNT,
        "ejemplos de cada clase en train, val y test:",
        len(robust_candidates),
    )

    if not robust_candidates:
        print("Ninguna partición cumple todos los mínimos.")
    else:
        for rank, candidate in enumerate(
            robust_candidates[:10], start=1
        ):
            print("\n" + "=" * 60)
            print(
                f"CANDIDATO #{rank} | "
                f"Score ponderado: {evaluation_score(candidate):.4f}"
            )

            for split_name in ["train", "val", "test"]:
                info = candidate["distributions"][split_name]

                print(f"\n{split_name.upper()}:")
                print("Escenas:", candidate["splits"][split_name])

                for label in LABELS:
                    print(
                        f"{label}: {info['counts'][label]} "
                        f"({info['percentages'][label]:.2f}%)"
                    )


    print("\nRESUMEN DE BÚSQUEDA")
    print(f"Combinaciones evaluadas: {len(candidates)}")
    print(f"Con las 3 clases en train/val/test: {len(valid_candidates)}")

    # Calcular score de la partición actual.
    current_distributions = {
        name: distribution(scene_counts, selected)
        for name, selected in CURRENT_SPLIT.items()
    }

    current_score = calculate_score(
        current_distributions,
        global_percentages,
    )

    print(f"\nScore de la partición actual: {current_score:.4f}")

    print("\nTOP 10 PARTICIONES")
    for rank, candidate in enumerate(candidates[:10], start=1):
        print("\n" + "=" * 65)
        print(
            f"#{rank} | Score: {candidate['score']:.4f} | "
            f"Clases completas: {candidate['valid']}"
        )

        for split_name in ["train", "val", "test"]:
            info = candidate["distributions"][split_name]

            print(
                f"\n{split_name.upper()} "
                f"({info['scenes']} escenas, {info['crops']} recortes)"
            )
            print("  Escenas:", candidate["splits"][split_name])

            for label in LABELS:
                print(
                    f"  {label:10s}: "
                    f"{info['counts'][label]:5d} "
                    f"({info['percentages'][label]:6.2f}%)"
                )

    print("\nANÁLISIS TERMINADO. No se modificó ningún archivo.")


if __name__ == "__main__":
    analyze()

