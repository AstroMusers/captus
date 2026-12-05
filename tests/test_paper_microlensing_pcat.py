import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest


NOTEBOOK_PATH = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "paper_microlensing_pcat.ipynb"
)
NOTEBOOK = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
CODE_CELLS = [
    "".join(cell["source"])
    for cell in NOTEBOOK["cells"]
    if cell["cell_type"] == "code"
]
example = ModuleType("captus_paper_microlensing_pcat")
for source in CODE_CELLS[:3]:
    exec(compile(source, str(NOTEBOOK_PATH), "exec"), example.__dict__)


class FakeMagnificationModel:
    def __init__(self, parameters):
        self.parameters = parameters

    def get_magnification(self, time):
        amplitude = 1.5 if "q" in self.parameters else 1.0
        return np.full(time.shape, amplitude)


class FakeMulensModel:
    Model = FakeMagnificationModel


@pytest.mark.parametrize('implementation', ['notebook', 'script'])
def test_microlensing_cadence_reuses_minutes_per_day(implementation, monkeypatch):
    import importlib.util
    from unittest.mock import Mock
    import tdpy.time_units as time_units

    shared = Mock(wraps=time_units.minutes_per_day)
    monkeypatch.setattr(time_units, 'minutes_per_day', shared)
    if implementation == 'notebook':
        module = ModuleType('captus_paper_microlensing_cadence')
        exec(compile(CODE_CELLS[0], str(NOTEBOOK_PATH), 'exec'), module.__dict__)
        simulate = module.simulate_data
    else:
        source = NOTEBOOK_PATH.with_suffix('.py')
        specification = importlib.util.spec_from_file_location('captus_paper_microlensing_cadence', source)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        simulate = module._simulate_data

    shared.assert_called_once_with()
    assert module.ROMAN_CADENCE == 15.0 / 1440.0
    assert type(module.ROMAN_CADENCE) is float
    times = np.arange(0., module.SURVEY_DURATION, module.ROMAN_CADENCE)
    reference_times = np.arange(0., module.SURVEY_DURATION, 15.0 / 1440.0)
    np.testing.assert_array_equal(times, reference_times)
    data, uncertainty = simulate(FakeMulensModel, times)
    reference_data, reference_uncertainty = simulate(FakeMulensModel, reference_times)
    for key in data:
        np.testing.assert_array_equal(data[key], reference_data[key])
        np.testing.assert_array_equal(uncertainty[key], reference_uncertainty[key])


@pytest.mark.parametrize('implementation', ['notebook', 'script'])
@pytest.mark.parametrize('model_result', ['valid', 'nonfinite', 'error'])
def test_microlensing_likelihood_reuses_shared_gaussian(implementation, model_result, monkeypatch):
    import importlib.util
    from unittest.mock import Mock
    from pcat.likelihood import gaussian_log_likelihood

    if implementation == 'notebook':
        module = example
        predict_name = 'predict_flux'
        likelihood = module.log_likelihood
    else:
        source = NOTEBOOK_PATH.with_suffix('.py')
        specification = importlib.util.spec_from_file_location('captus_paper_microlensing_script', source)
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        monkeypatch.setattr(module, '_mulens_model_module', lambda: FakeMulensModel)
        predict_name = '_predict_flux'
        likelihood = module._log_likelihood
    assert module.gaussian_log_likelihood is gaussian_log_likelihood
    shared = Mock(wraps=gaussian_log_likelihood)
    monkeypatch.setattr(module, 'gaussian_log_likelihood', shared)
    time = np.array([0., 1., 2.])  # [day]
    flux = np.array([1.2, 0.9, 1.1])
    uncertainty = np.array([0.1, 0.2, 0.3])
    parameters = np.array([35., 0.2, 20., 1., 0.])
    state = {'time': time, 'flux': flux, 'uncertainty': uncertainty,
             'binary': False, 'mulens_model': FakeMulensModel}
    if model_result == 'nonfinite':
        monkeypatch.setattr(module, predict_name, lambda *args: np.full(time.shape, np.nan))
    elif model_result == 'error':
        def fail(*args):
            raise ValueError('invalid model')
        monkeypatch.setattr(module, predict_name, fail)

    actual = likelihood(parameters, state)

    if model_result == 'valid':
        model = np.ones(time.shape)
        expected = float(-0.5 * np.sum(((flux - model) / uncertainty)**2))
        assert actual == expected and type(actual) is float
        shared.assert_called_once()
        for argument, reference in zip(shared.call_args.args, (flux, model, uncertainty)):
            np.testing.assert_array_equal(argument, reference)
    else:
        assert actual == -np.inf
        shared.assert_not_called()


def test_predict_flux_fits_shared_event_and_binary_parameters():
    time = np.linspace(0.0, example.SURVEY_DURATION, 7)  # [day]
    values = np.array([35.0, 0.2, 20.0, 0.8, 0.1, -3.0, 1.21, 68.0])  # [day, unitless, day, relative flux, relative flux, log10(q), unitless squared separation, deg]

    flux = example.predict_flux(FakeMulensModel, time, values, binary=True)

    np.testing.assert_allclose(flux, np.full(time.shape, 1.3), rtol=0.0, atol=1e-14)


def test_synthetic_noise_is_heteroscedastic_and_paired():
    time = np.linspace(0.0, example.SURVEY_DURATION, 7)  # [day]

    data, uncertainties = example.simulate_data(FakeMulensModel, time)

    assert set(uncertainties) == {"binary injection", "single-lens null"}
    assert np.all(uncertainties["binary injection"] > uncertainties["single-lens null"])
    binary_residual = (data["binary injection"] - 1.5) / uncertainties["binary injection"]
    single_residual = (data["single-lens null"] - 1.0) / uncertainties["single-lens null"]
    np.testing.assert_allclose(binary_residual, single_residual, rtol=0.0, atol=1e-14)


def test_scaled_likelihood_maps_unit_cube_to_physical_parameters(monkeypatch):
    captured = {}

    def likelihood(parameters, state):
        captured["parameters"] = parameters
        captured["state"] = state
        return -1.0

    monkeypatch.setattr(example, "log_likelihood", likelihood)
    minima = np.array([30.0, 0.04, 12.0, 0.7, -0.2])
    spans = np.array([12.0, 0.46, 33.0, 0.6, 0.4])
    values = np.array([0.5, 0.25, 0.5, 0.5, 0.5])
    state = {"parameter_minima": minima, "parameter_spans": spans, "binary": False}

    result = example.scaled_log_likelihood(values, state)

    assert result == -1.0
    np.testing.assert_allclose(captured["parameters"], minima + values * spans)


def test_binary_fit_uses_normalized_area_prior_and_reports_chain_diagnostics(monkeypatch):
    captured = {}

    def sample_fixed_chains(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        chain = np.full((2, 3, 8), 0.5)
        return chain, np.zeros((2, 3)), {"log_evidence": 0.0}, object()

    def posterior_convergence(state):
        return {
            "converged": True,
            "max_rhat": 1.0,
            "min_effective_sample_size": 300.0,
            "rhat": np.ones(8),
            "effective_sample_size": np.full(8, 300.0),
        }

    monkeypatch.setattr(example, "sample_fixed_chains", sample_fixed_chains)
    monkeypatch.setattr(example, "posterior_convergence", posterior_convergence)
    result = example.fit_model(
        FakeMulensModel,
        np.linspace(0.0, example.SURVEY_DURATION, 7),
        np.ones(7),
        np.full(7, 0.01),
        binary=True,
        chains=2,
        samples=3,
        burn=1,
        evidence_samples=10,
        seed=17,
    )

    np.testing.assert_array_equal(captured["args"][5], np.zeros(8))
    np.testing.assert_array_equal(captured["args"][6], np.ones(8))
    physical_minima = np.concatenate((example.BASE_BOUNDS[:, 0], example.COMPANION_BOUNDS[:, 0]))
    physical_maxima = np.concatenate((example.BASE_BOUNDS[:, 1], example.COMPANION_BOUNDS[:, 1]))
    injected_parameters = np.concatenate((example.INJECTED_BASE, example.INJECTED_BINARY_PARAMETERS))
    expected_initial = (injected_parameters - physical_minima) / (physical_maxima - physical_minima)
    np.testing.assert_allclose(captured["args"][9], np.repeat(
        expected_initial[None, :],
        2,
        axis=0,
    ), rtol=0.0, atol=1e-14)
    assert captured["kwargs"]["proposal_blocks"] == ((3, 4),)
    assert result["convergence"]["converged"] is True
    assert result["convergence"]["rhat_by_parameter"]["separation_squared"] == 1.0
    assert result["chain"].shape == (2, 3, 8)