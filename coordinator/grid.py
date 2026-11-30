import copy
from itertools import product


def generate_grid(base_config: dict, param_grid: dict) -> list:
    for name, values in param_grid.items():
        if not isinstance(values, (list, tuple)) or len(values) == 0:
            raise ValueError(f"El hiperparámetro '{name}' debe ser una lista no vacía")

    names = sorted(param_grid)
    combos = product(*(param_grid[n] for n in names))

    return [
        copy.deepcopy({**base_config, **dict(zip(names, combo))})
        for combo in combos
    ]
