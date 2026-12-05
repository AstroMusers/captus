import importlib
import importlib.util

import pytest


def test_import():
    assert importlib.import_module('captus') is not None

def test_utils_import():
    assert importlib.import_module('captus.utils') is not None


def test_gw_capture_import():
    assert importlib.import_module('captus.gw_capture') is not None


def test_three_body_capture_import():
    assert importlib.import_module('captus.three_body_capture') is not None


def test_optional_pcat_likelihood_import():
    if importlib.util.find_spec('pcat') is None:
        pytest.skip('PCAT inference extra is not installed')
    from pcat.likelihood import poisson_log_likelihood

    assert poisson_log_likelihood(0, 0.0, include_constant=True) == 0.0