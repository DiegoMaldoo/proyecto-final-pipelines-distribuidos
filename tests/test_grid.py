import pytest

from coordinator.grid import generate_grid


def test_linear_de_referencia_son_8():
    grid = {"model": ["ridge", "lasso"], "alpha": [0.01, 0.1, 1, 10]}
    assert len(generate_grid({}, grid)) == 8


def test_mlp_de_referencia_son_18():
    grid = {
        "hidden_layers": [[32], [64], [64, 32]],
        "learning_rate": [0.001, 0.01, 0.1],
        "epochs": [20, 50],
    }
    assert len(generate_grid({}, grid)) == 18


def test_cnn_de_referencia_son_8():
    grid = {
        "filters": [8, 16],
        "learning_rate": [0.001, 0.01],
        "image_size": [32, 64],
    }
    assert len(generate_grid({}, grid)) == 8


def test_mezcla_con_la_config_base_y_no_la_modifica():
    base = {"epochs": 5}
    result = generate_grid(base, {"alpha": [1, 2]})
    assert result == [{"epochs": 5, "alpha": 1}, {"epochs": 5, "alpha": 2}]
    assert base == {"epochs": 5}


def test_grid_vacio_devuelve_la_config_base():
    assert generate_grid({"alpha": 1}, {}) == [{"alpha": 1}]


def test_el_orden_no_depende_del_orden_de_las_claves():
    a = generate_grid({}, {"b": [1, 2], "a": [3, 4]})
    b = generate_grid({}, {"a": [3, 4], "b": [1, 2]})
    assert a == b


def test_lista_vacia_es_error():
    with pytest.raises(ValueError):
        generate_grid({}, {"alpha": []})