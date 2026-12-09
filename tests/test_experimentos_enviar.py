"""Pruebas de la lectura de archivos de experimento (experiments/enviar.py)."""
import pytest

from experiments.enviar import cargar_grids


def test_formato_con_un_solo_modelo_usa_cnn_por_defecto():
    exp = {"nombre": "x", "base_config": {"epochs": 5},
           "param_grid": {"filters": [8, 16]}, "seeds": [42, 43]}

    grids = cargar_grids(exp)

    assert [g["seed"] for g in grids] == [42, 43]
    assert all(g["modelo"] == "CNN" for g in grids)
    assert grids[0]["base_config"] == {"epochs": 5}
    assert grids[0]["param_grid"] == {"filters": [8, 16]}


def test_formato_con_modelo_explicito():
    exp = {"nombre": "x", "modelo": "LINEAR", "base_config": {},
           "param_grid": {"alpha": [1.0]}, "seeds": [42]}

    assert cargar_grids(exp)[0]["modelo"] == "LINEAR"


def test_formato_con_varios_grids_combina_modelos_y_semillas():
    exp = {"nombre": "x", "grids": [
        {"modelo": "LINEAR", "base_config": {}, "param_grid": {"alpha": [1.0]},
         "seeds": [42, 43]},
        {"modelo": "MLP", "base_config": {"epochs": 5},
         "param_grid": {"hidden_layers": [[32]]}, "seeds": [42]},
    ]}

    grids = cargar_grids(exp)

    assert [(g["modelo"], g["seed"]) for g in grids] == [
        ("LINEAR", 42), ("LINEAR", 43), ("MLP", 42)]


def test_modelo_desconocido_falla():
    exp = {"nombre": "x", "modelo": "SVM", "base_config": {},
           "param_grid": {"a": [1]}, "seeds": [42]}

    with pytest.raises(ValueError, match="SVM"):
        cargar_grids(exp)


def test_sin_semillas_falla():
    exp = {"nombre": "x", "modelo": "CNN", "base_config": {},
           "param_grid": {"a": [1]}, "seeds": []}

    with pytest.raises(ValueError, match="seeds"):
        cargar_grids(exp)
