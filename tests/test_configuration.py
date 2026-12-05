from captus.three_body_capture.configurations.configuration import Configuration
from pathlib import Path

import pytest


def test_configuration_import():
    assert Configuration is not None


@pytest.mark.parametrize(
    ("name", "grid_size"),
    [
        ("Sun_Jupiter", 10),
        ("CygnusX1", 20),
        ("Intermediate", 20),
        ("OmegaCenturi", 10),
        ("BetaPictoris", 10),
    ],
)
def test_loads_packaged_system_configuration(name, grid_size):
    configuration = Configuration(name=name, seed=3)

    assert configuration.system_param_dict["name"] == name
    assert len(configuration.simulation_param_dict["v_inf_grid"]) == grid_size


def test_sun_pbh_variants_select_their_system_parameters():
    light_pbh = Configuration(name="Sun_Jupiter_lightPBH", seed=3)
    massive_pbh = Configuration(name="Sun_Jupiter_massivePBH", seed=3)

    assert light_pbh.system_param_dict["mC"] < massive_pbh.system_param_dict["mC"]


def test_unknown_system_requires_a_configuration_file():
    with pytest.raises(ValueError, match="supply config_file"):
        Configuration(name="UnknownSystem", seed=3)


@pytest.mark.parametrize('period_type', [float, pytest.param('float32', id='float32'), pytest.param('float64', id='float64')])
def test_preview_reuses_seconds_per_day(period_type, monkeypatch, capsys):
    import numpy as np
    from unittest.mock import Mock
    from captus.three_body_capture.configurations import configuration as module
    from tdpy.astro import seconds_per_day

    period_type = getattr(np, period_type) if isinstance(period_type, str) else period_type
    period = period_type(123456.75)  # [s]
    configuration = Configuration.__new__(Configuration)
    configuration.name, configuration.seed = 'test', 3
    configuration.system_param_dict = {'mA': 1e30, 'mB': 1e27, 'mC': 1e20, 'aB': 1e11,
                                       'rB': 1e8, 'eB': .05, 'vB': 13000., 'epsilon': .1}
    monkeypatch.setattr(module.calc, 'orbital_period', lambda *args: period)
    monkeypatch.setattr(module.calc, 'hill_radius', lambda *args: 1e9)
    monkeypatch.setattr(module.calc, 'v_esc', lambda *args: 60000.)
    monkeypatch.setattr(module.calc, 'r_close', lambda *args: 1e8)
    monkeypatch.setattr(module.calc, 'schwarzchild_radius', lambda *args: 1.)
    monkeypatch.setattr(module, 'seconds_per_day', lambda: float(3600 * 24))
    configuration.print_preview()
    expected = capsys.readouterr().out
    shared = Mock(wraps=seconds_per_day)
    monkeypatch.setattr(module, 'seconds_per_day', shared)
    configuration.print_preview()
    actual = capsys.readouterr().out
    assert actual == expected
    assert f'Orbital period of B: {period / (3600 * 24)} days' in actual
    shared.assert_called_once_with()


def test_loads_custom_configuration_file():
    config_file = (
        Path(__file__).parents[1]
        / "src/captus/three_body_capture/configurations/SunJupiter.yaml"
    )
    configuration = Configuration(name="CustomSystem", seed=3, config_file=config_file)

    assert configuration.system_param_dict["name"] == "CustomSystem"
    assert len(configuration.simulation_param_dict["v_inf_grid"]) == 10


def test_save_directories_create_defaults_and_overrides(monkeypatch, tmp_path):
    repository_root = tmp_path / "captus"
    repository_root.mkdir()
    monkeypatch.chdir(repository_root)
    configuration = Configuration.__new__(Configuration)
    configuration.name = "test_run"

    configuration.set_save_dir(mc_dir="custom/mc", plots_dir="custom/plots")

    expected_paths = {
        "save_dir_mc": tmp_path / "custom/mc",
        "save_dir_rebound": tmp_path / "runs/test_run/Rebound_Simulation_Results",
        "save_dir_plots": tmp_path / "custom/plots",
    }
    for attribute, expected_path in expected_paths.items():
        actual_path = Path(getattr(configuration, attribute)).resolve()
        assert actual_path == expected_path.resolve()
        assert actual_path.is_dir()