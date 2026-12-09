"""
Conjunto de referencia de trabajos para el benchmark distribuido.

ADVERTENCIA:
La configuración de MLP es PROVISIONAL. Debe confirmarse con Diego L
antes del benchmark oficial.

CNN: alineada con el grid de referencia de Isaac (docs/bitacora_cnn.md).
"""

from itertools import product

from shared.constants import (
    DEFAULT_SEED,
    MODEL_LINEAR,
    MODEL_MLP,
    MODEL_CNN,
)


# =============================================================
# VALORES DEL CONJUNTO DE REFERENCIA
# Modificar aquí cuando los responsables confirmen los valores.
# =============================================================

REFERENCE_SEED = DEFAULT_SEED

# LINEAR: 2 modelos x 4 alphas = 8 trabajos
LINEAR_MODELS = ("ridge", "lasso")
LINEAR_ALPHAS = (0.01, 0.1, 1.0, 10.0)
LINEAR_NORMALIZE = True

# MLP: 3 arquitecturas x 3 tasas x 2 épocas = 18 trabajos
# PROVISIONAL: confirmar con Diego L.
MLP_HIDDEN_LAYERS = (
    (32,),
    (64, 32),
    (128, 64),
)
MLP_LEARNING_RATES = (0.01, 0.001, 0.0001)
MLP_EPOCHS = (20, 50)

# CNN: 2 filtros x 2 tasas x 2 tamaños = 8 trabajos
# Mismos valores que el grid de referencia de Isaac (docs/bitacora_cnn.md):
# cada trabajo dura entre 99 y 467 s, por encima del mínimo de 60 s.
CNN_FILTERS = (8, 16)
CNN_LEARNING_RATES = (0.0003, 0.001)
CNN_IMAGE_SIZES = (32, 64)
CNN_EPOCHS = 25
CNN_BATCH_SIZE = 64


def reference_grids() -> list[dict]:
    """
    Devuelve los tres grids que se enviarán al coordinador.

    Cada elemento contiene:
        model_type: tipo de modelo.
        base_config: configuración común.
        param_grid: hiperparámetros que variarán.
        seed: semilla reproducible.
    """
    return [
        {
            "model_type": MODEL_LINEAR,
            "base_config": {
                "normalize": LINEAR_NORMALIZE,
            },
            "param_grid": {
                "model": list(LINEAR_MODELS),
                "alpha": list(LINEAR_ALPHAS),
            },
            "seed": REFERENCE_SEED,
        },
        {
            "model_type": MODEL_MLP,
            "base_config": {},
            "param_grid": {
                "hidden_layers": [list(layers) for layers in MLP_HIDDEN_LAYERS],
                "learning_rate": list(MLP_LEARNING_RATES),
                "epochs": list(MLP_EPOCHS),
            },
            "seed": REFERENCE_SEED,
        },
        {
            "model_type": MODEL_CNN,
            "base_config": {
                "epochs": CNN_EPOCHS,
                "batch_size": CNN_BATCH_SIZE,
            },
            "param_grid": {
                "filters": list(CNN_FILTERS),
                "learning_rate": list(CNN_LEARNING_RATES),
                "image_size": list(CNN_IMAGE_SIZES),
            },
            "seed": REFERENCE_SEED,
        },
    ]


def reference_jobs() -> list[dict]:
    """
    Genera los 34 trabajos del conjunto de referencia.

    Cada elemento contiene:
        model_type: tipo de modelo.
        config: configuración limpia del pipeline.
        seed: semilla reproducible.
    """
    jobs = []

    for model, alpha in product(LINEAR_MODELS, LINEAR_ALPHAS):
        jobs.append({
            "model_type": MODEL_LINEAR,
            "config": {
                "model": model,
                "alpha": alpha,
                "normalize": LINEAR_NORMALIZE,
            },
            "seed": REFERENCE_SEED,
        })

    for hidden_layers, learning_rate, epochs in product(
        MLP_HIDDEN_LAYERS,
        MLP_LEARNING_RATES,
        MLP_EPOCHS,
    ):
        jobs.append({
            "model_type": MODEL_MLP,
            "config": {
                "hidden_layers": list(hidden_layers),
                "learning_rate": learning_rate,
                "epochs": epochs,
            },
            "seed": REFERENCE_SEED,
        })

    for filters, learning_rate, image_size in product(
        CNN_FILTERS,
        CNN_LEARNING_RATES,
        CNN_IMAGE_SIZES,
    ):
        jobs.append({
            "model_type": MODEL_CNN,
            "config": {
                "filters": filters,
                "learning_rate": learning_rate,
                "image_size": image_size,
                "epochs": CNN_EPOCHS,
                "batch_size": CNN_BATCH_SIZE,
            },
            "seed": REFERENCE_SEED,
        })

    return jobs