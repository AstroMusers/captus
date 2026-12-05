import numpy as np
import pytest
from astropy import constants as const
from astropy import units as u

from captus.gw_capture.simulation import GWCapture
from captus.gw_capture.calculations import (
    coalescence_time,
    orbital_momentum,
    orbital_period as gw_orbital_period,
)
from captus.utils.calculations import orbital_period as shared_orbital_period
import captus.gw_capture.simulation as gw_sim


def _make_config(gridsize=3):
    return {
        "name": "test_capture",
        "R_star": 11e3,
        "M_star": 1.4 * 1.98847e30,
        "gridsize": gridsize,
        "M_pbh_values": np.logspace(-8, -6, gridsize) * 1.98847e30,
        "v_inf_values": np.logspace(3, 4, gridsize),
        "r": 8,
        "bmax_limit": 1e5,
    }


def test_minimum_impact_parameter_includes_pbh_horizon():
    stellar_mass = 1.4 * const.M_sun.value  # [kg]
    pbh_mass = 10.0 * const.M_sun.value  # [kg]
    stellar_radius = 11e3  # [m]
    velocity = 100e3  # [m s^-1]
    collision_radius = stellar_radius + 2 * const.G.value * pbh_mass / const.c.value**2  # [m]
    expected = np.sqrt(
        collision_radius**2
        + 2 * const.G.value * (stellar_mass + pbh_mass) * collision_radius / velocity**2
    )  # [m]
    from captus.gw_capture.calculations import b_minimum

    assert b_minimum(stellar_mass, pbh_mass, stellar_radius, velocity) == pytest.approx(expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
@pytest.mark.parametrize('gravity', [const.G.value, 1.e-10])
def test_minimum_impact_parameter_reuses_horizon_without_changing_arithmetic(dtype, scalar, gravity, monkeypatch):
    from unittest.mock import Mock
    import captus.gw_capture.calculations as calculations
    from captus.utils.calculations import schwarzchild_radius

    stellar_mass = np.array([1.e30, 2.e30], dtype=dtype)  # [kg]
    pbh_mass = np.array([1.e29, 1.e30], dtype=dtype)  # [kg]
    radius = np.array([1.e4, 2.e4], dtype=dtype)  # [m]
    velocity = np.array([1.e5, 2.e5], dtype=dtype)  # [m / s]
    if scalar:
        stellar_mass, pbh_mass, radius, velocity = (value[0] for value in (stellar_mass, pbh_mass, radius, velocity))
    collision = radius + 2 * gravity * pbh_mass / const.c.value**2
    expected = np.sqrt(collision**2 + (2 * gravity * (stellar_mass + pbh_mass) * collision) / velocity**2)
    assert calculations.schwarzchild_radius is schwarzchild_radius
    shared = Mock(wraps=schwarzchild_radius)
    monkeypatch.setattr(calculations, 'G', gravity)
    monkeypatch.setattr(calculations, 'schwarzchild_radius', shared)
    actual = calculations.b_minimum(stellar_mass, pbh_mass, radius, velocity)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    shared.assert_called_once_with(pbh_mass, gravitational_constant=gravity)


def test_schwarzchild_radius_uses_module_constant_or_explicit_override(monkeypatch):
    import captus.utils.calculations as calculations

    mass = 1.e30  # [kg]
    gravity = 2.e-10  # [m^3 / (kg s^2)]
    monkeypatch.setattr(calculations, 'G', gravity)
    assert calculations.schwarzchild_radius(mass) == 2 * gravity * mass / const.c.value**2
    assert calculations.schwarzchild_radius(mass, gravitational_constant=const.G.value) == (
        2 * const.G.value * mass / const.c.value**2
    )


@pytest.mark.parametrize('custom', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_capture_initialization_reuses_solar_mass_conversions(custom, dtype, monkeypatch):
    from unittest.mock import Mock
    from tdpy.stellar import kilograms_to_solar_masses, solar_masses_to_kilograms

    config = {'gridsize': 3}
    if custom:
        config.update(M_star=dtype(3.e30), M_pbh_values=np.array([1.e28, 2.e28, 3.e28], dtype=dtype))
    original = config.get('M_pbh_values')
    original = None if original is None else original.copy()
    to_kg = Mock(wraps=solar_masses_to_kilograms)
    to_solar = Mock(wraps=kilograms_to_solar_masses)
    assert gw_sim.solar_masses_to_kilograms is solar_masses_to_kilograms
    assert gw_sim.kilograms_to_solar_masses is kilograms_to_solar_masses
    monkeypatch.setattr(gw_sim, 'solar_masses_to_kilograms', to_kg)
    monkeypatch.setattr(gw_sim, 'kilograms_to_solar_masses', to_solar)
    capture = GWCapture(config)
    expected_star = config.get('M_star', 1.4 * const.M_sun.value)
    expected_pbh = config.get('M_pbh_values', np.logspace(-8, 1, 3) * const.M_sun.value)
    assert capture.Ms == expected_star and type(capture.Ms) is type(expected_star)
    np.testing.assert_array_equal(capture.M_pbh_values, expected_pbh)
    np.testing.assert_array_equal(capture.m_pbh_values_in_Msun, expected_pbh / const.M_sun.value)
    assert capture.m_pbh_values_in_Msun.dtype == (expected_pbh / const.M_sun.value).dtype
    assert to_kg.call_count == 2
    to_solar.assert_called_once_with(capture.M_pbh_values)
    if custom:
        np.testing.assert_array_equal(config['M_pbh_values'], original)


@pytest.mark.parametrize('values', [
    [[0., 1.], [np.nan, 3.]],
    [[0., -1.], [np.nan, np.inf]],
    [[2., 2.], [2., 2.]],
])
def test_gw_positive_grid_reuses_shared_mask(values, monkeypatch):
    import importlib.util
    from pathlib import Path
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from tdpy.statistics import finite_positive_mask
    from tdpy.verbosity import print

    source = Path(__file__).resolve().parents[1] / 'examples' / 'paper_gw_capture.py'
    print(f'Reading from {source}...')
    specification = importlib.util.spec_from_file_location('paper_gw_positive_grid_test', source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    original = np.array(values, dtype=float)

    def render():
        figure, axis = plt.subplots()
        example._plot_positive_grid(axis, np.array([1., 2.]), np.array([1., 2.]), original, 'Value')
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba()).copy()
        plt.close(figure)
        return pixels

    assert example.finite_positive_mask is finite_positive_mask
    monkeypatch.setattr(example, 'finite_positive_mask', lambda array: np.isfinite(array) & (array > 0))
    expected = render()
    shared = Mock(wraps=finite_positive_mask)
    monkeypatch.setattr(example, 'finite_positive_mask', shared)
    actual = render()
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_equal(original, values)
    assert np.any(actual[:, :, :3] != actual[0, 0, :3])
    shared.assert_called_once()


def test_gw_example_passes_astropy_solar_mass_values(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path
    from unittest.mock import Mock
    from tdpy.stellar import solar_masses_to_kilograms
    from tdpy.verbosity import print

    source = Path(__file__).resolve().parents[1] / 'examples' / 'paper_gw_capture.py'
    print(f'Reading from {source}...')
    specification = importlib.util.spec_from_file_location('paper_gw_capture_test', source)
    example = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(example)
    assert example.solar_masses_to_kilograms is solar_masses_to_kilograms
    shared = Mock(wraps=solar_masses_to_kilograms)
    monkeypatch.setattr(example, 'solar_masses_to_kilograms', shared)
    configurations = []

    class Capture:
        def __init__(self, config):
            configurations.append(config)

        def get_capture_cross_section(self):
            return np.ones((3, 3))

        def get_coalescence_time(self):
            return np.ones((3, 3))

    monkeypatch.setattr(example, 'GWCapture', Capture)
    monkeypatch.delenv('PBHBOUNDS_PATH', raising=False)
    output = tmp_path / 'capture.png'
    monkeypatch.setattr('sys.argv', ['paper_gw_capture.py', '--grid-size', '3', '--output', str(output)])
    example.main()
    assert output.is_file()
    assert len(configurations) == 1
    assert configurations[0]['M_star'] == 1.4 * const.M_sun.value
    np.testing.assert_array_equal(configurations[0]['M_pbh_values'], np.logspace(-8, 2, 3) * const.M_sun.value)
    assert shared.call_count == 2
    assert shared.call_args_list[0].args == (1.4,)
    np.testing.assert_array_equal(shared.call_args_list[1].args[0], np.logspace(-8, 2, 3))


def test_initialization_builds_grids():
    capture = GWCapture(_make_config(gridsize=4))

    assert capture.name == "test_capture"
    assert capture.M_grid.shape == (4, 4)
    assert capture.V_grid.shape == (4, 4)
    assert capture.v_inf_values_kms[0] > 0
    assert capture.m_pbh_values_in_Msun.shape == (4,)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_si_semimajor_axis_uses_upstream_kernel_without_changing_arithmetic(dtype, scalar, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.exoplanet import semimajor_axis_from_gravitational_parameter

    period = np.array([100., 500.], dtype=dtype)  # [s]
    mass1 = np.array([1e20, 2e20], dtype=dtype)  # [kg]
    mass2 = np.array([.5e20, 1e20], dtype=dtype)  # [kg]
    if scalar:
        period, mass1, mass2 = period[0], mass1[0], mass2[0]
    assert calculations.semimajor_axis_from_gravitational_parameter is semimajor_axis_from_gravitational_parameter
    shared = Mock(wraps=semimajor_axis_from_gravitational_parameter)
    monkeypatch.setattr(calculations, 'semimajor_axis_from_gravitational_parameter', shared)
    expected = (const.G.value * (mass1 + mass2) * (period / (2 * np.pi))**2)**(1 / 3)
    actual = calculations.semimajor_axis(period, mass1, mass2)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    shared.assert_called_once()
    assert shared.call_args.kwargs == {'period_divisor_first': True}


@pytest.mark.parametrize('kind', ['python', 'large_integer', 'float32', 'float64', 'quantity', 'masked'])
def test_hill_radius_uses_upstream_kernel_without_changing_arithmetic(kind, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.dynamics import pericenter_distance
    from tdpy.exoplanet import retr_radihill

    axis, mass1, mass2, eccentricity = 1.25, 5., 2., 0.2
    if kind == 'large_integer':
        mass1, mass2 = 2**53 + 3, 2**53 + 1
    elif kind in ('float32', 'float64'):
        dtype = getattr(np, kind)
        axis = np.array([1., 2.], dtype=dtype)
        mass1, mass2, eccentricity = dtype(mass1), dtype(mass2), dtype(eccentricity)
    elif kind == 'quantity':
        axis, mass1, mass2 = axis * u.au, mass1 * u.M_sun, mass2 * u.M_earth
    elif kind == 'masked':
        axis = np.ma.array([1., 2.], mask=[False, True])
    assert calculations.retr_radihill is retr_radihill
    assert calculations.pericenter_distance is pericenter_distance
    shared = Mock(wraps=retr_radihill)
    pericenter = Mock(wraps=pericenter_distance)
    monkeypatch.setattr(calculations, 'retr_radihill', shared)
    monkeypatch.setattr(calculations, 'pericenter_distance', pericenter)
    expected = axis * (1 - eccentricity) * (mass2 / (3 * (mass1 + mass2)))**(1 / 3)
    actual = calculations.hill_radius(axis, mass1, mass2, eccentricity)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    if kind == 'masked':
        np.testing.assert_array_equal(actual.mask, expected.mask)
    if kind == 'quantity':
        assert actual.unit == expected.unit
    shared.assert_called_once()
    assert shared.call_args.kwargs == {'preserve_input': True}
    assert pericenter.call_args.args[0] is axis and pericenter.call_args.args[1] is eccentricity
    pericenter.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_si_orbital_period_uses_upstream_kernel_without_changing_arithmetic(dtype, scalar, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.exoplanet import orbital_period_from_gravitational_parameter

    axis = np.array([1e5, 2e5], dtype=dtype)  # [m]
    mass1 = np.array([1e20, 2e20], dtype=dtype)  # [kg]
    mass2 = np.array([.5e20, 1e20], dtype=dtype)  # [kg]
    if scalar:
        axis, mass1, mass2 = axis[0], mass1[0], mass2[0]
    assert calculations.orbital_period_from_gravitational_parameter is orbital_period_from_gravitational_parameter
    shared = Mock(wraps=orbital_period_from_gravitational_parameter)
    monkeypatch.setattr(calculations, 'orbital_period_from_gravitational_parameter', shared)
    expected = 2 * np.pi * np.sqrt(axis**3 / (const.G.value * (mass1 + mass2)))
    actual = calculations.orbital_period(axis, mass1, mass2)
    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    shared.assert_called_once()
    assert shared.call_args.kwargs == {'factor_outside_root': True}


def test_gw_orbital_period_matches_shared_kepler_utility():
    semimajor_axes_au = np.array([0.2, 1.0, 3.0])  # [au]
    mass_pbh_kg = 2.0 * const.M_sun.value  # [kg]
    mass_star_kg = 1.4 * const.M_sun.value  # [kg]
    shared_period = shared_orbital_period(
        (semimajor_axes_au * u.au).to_value(u.m),
        mass_pbh_kg,
        mass_star_kg,
    )  # [s]
    expected_period_years = (shared_period * u.s).to_value(u.yr)  # [yr]

    actual_period_years = gw_orbital_period(
        mass_pbh_kg,
        mass_star_kg,
        semimajor_axes_au,
    )  # [yr]

    np.testing.assert_allclose(actual_period_years, expected_period_years)


def test_hyperbolic_asymptote_preserves_angular_momentum():
    angular_momentum, radius = orbital_momentum(  # [kg m^2/s], [m]
        mu=3.0,  # [kg]
        b=4.0,  # [m]
        v_inf=5.0,  # [m/s]
    )

    assert angular_momentum == pytest.approx(60.0)
    assert radius == np.inf


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('impact_ratio', [0., .2, .99, 1.])
def test_coalescence_time_reuses_solar_mass_conversion(dtype, impact_ratio, monkeypatch):
    from unittest.mock import Mock
    import captus.gw_capture.calculations as calculations
    from tdpy.stellar import kilograms_to_solar_masses

    mass_pbh = dtype(1.e29)  # [kg]
    mass_star = dtype(2.e30)  # [kg]
    impact = dtype(impact_ratio)
    maximum = dtype(1.)
    velocity = dtype(1.e5)  # [m / s]
    shared = Mock(wraps=kilograms_to_solar_masses)
    assert calculations.kilograms_to_solar_masses is kilograms_to_solar_masses
    monkeypatch.setattr(calculations, 'kilograms_to_solar_masses', shared)
    actual = calculations.coalescence_time(velocity, impact, maximum, mass_pbh, mass_star)
    if impact_ratio == 1.:
        assert actual == np.inf
        shared.assert_not_called()
    else:
        ratio = impact / maximum
        expected = ((1.08 * u.day).to(u.s).value * ((mass_pbh + mass_star) / const.M_sun.value)
                    * ((velocity / 1e5)**-3) * np.sqrt(ratio**21 / (1 - ratio**7)))
        np.testing.assert_equal(actual, expected)
        assert type(actual) is type(expected)
        shared.assert_called_once_with(mass_pbh + mass_star)


def test_coalescence_time_handles_capture_boundary_explicitly():
    arguments = dict(v_inf=1e5, b=2.0, b_max=2.0, M_pbh=1e30, M_star=2e30)
    assert coalescence_time(**arguments) == np.inf

    with pytest.raises(ValueError, match="b_max > 0"):
        coalescence_time(**{**arguments, "b_max": 0.0})
    with pytest.raises(ValueError, match="b <= b_max"):
        coalescence_time(**{**arguments, "b": 3.0})


def test_capture_cross_section_getter_caches_result(monkeypatch):
    called = {}
    monkeypatch.setattr(
        gw_sim,
        "plot_capture_cross_section",
        lambda *args, **kwargs: called.setdefault("plot_capture_cross_section", True),
    )

    capture = GWCapture(_make_config(gridsize=3))
    grid = capture.get_capture_cross_section(plot=True)

    assert grid.shape == (3, 3)
    assert hasattr(capture, "cross_section_grid")
    assert hasattr(capture, "b_min_values")
    assert hasattr(capture, "b_max_values")
    assert called.get("plot_capture_cross_section") is True
    assert np.all(np.isfinite(grid))


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_capture_orbit_and_coalescence_reuse_impact_midpoints(dtype, monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint

    assert gw_sim.arithmetic_midpoint is arithmetic_midpoint
    capture = GWCapture(_make_config(gridsize=3))
    capture.b_min_values = np.array([[1., 2., 1.], [1., 3., 1.], [2., 1., 1.]], dtype=dtype)
    capture.b_max_values = np.array([[3., 2., np.nan], [0., 5., 4.], [6., 3., 2.]], dtype=dtype)
    original_min, original_max = capture.b_min_values.copy(), capture.b_max_values.copy()
    monkeypatch.setattr(gw_sim, 'compute_semimajor_axis', lambda impact, *args: (impact, .5))
    monkeypatch.setattr(gw_sim, 'orbital_period', lambda first, second, axis: axis)
    monkeypatch.setattr(gw_sim, 'coalescence_time', lambda velocity, impact, maximum, first, second: impact)
    monkeypatch.setattr(gw_sim, 'arithmetic_midpoint', lambda lower, upper, *, divide: (lower + upper) / 2)
    capture._orbital_parameters()
    capture._coalescence_time()
    expected = tuple(getattr(capture, name).copy() for name in
                     ('semimajor_axis_grid', 'eccentricity_grid', 'orbital_period_grid', 'coalescence_time'))
    shared = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(gw_sim, 'arithmetic_midpoint', shared)
    capture._orbital_parameters()
    capture._coalescence_time()
    for name, reference in zip(('semimajor_axis_grid', 'eccentricity_grid', 'orbital_period_grid', 'coalescence_time'), expected):
        actual = getattr(capture, name)
        np.testing.assert_array_equal(actual, reference)
        assert actual.dtype == reference.dtype
    assert shared.call_count == 18
    assert all(call.kwargs == {'divide': True} for call in shared.call_args_list)
    np.testing.assert_array_equal(capture.b_min_values, original_min)
    np.testing.assert_array_equal(capture.b_max_values, original_max)
    assert np.isnan(capture.coalescence_time[0, 1])
    assert np.isnan(capture.coalescence_time[0, 2])
    assert np.isnan(capture.coalescence_time[1, 0])


def test_orbital_parameters_and_coalescence_time(monkeypatch):
    from unittest.mock import Mock
    from tdpy.numerics import arithmetic_midpoint

    monkeypatch.setattr(
        gw_sim,
        "plot_coalescence_time",
        lambda *args, **kwargs: None,
    )

    capture = GWCapture(_make_config(gridsize=3))
    capture.get_capture_cross_section()

    monkeypatch.setattr(gw_sim, 'arithmetic_midpoint', lambda lower, upper, *, divide: (lower + upper) / 2)
    expected_orbits = tuple(value.copy() for value in capture.get_orbital_parameters())
    expected_coalescence = capture.get_coalescence_time().copy()
    shared = Mock(wraps=arithmetic_midpoint)
    monkeypatch.setattr(gw_sim, 'arithmetic_midpoint', shared)
    capture._orbital_parameters()
    capture._coalescence_time()
    a_grid, e_grid, p_grid = capture.get_orbital_parameters()
    t_grid = capture.get_coalescence_time(plot=True)
    for actual, expected in zip((a_grid, e_grid, p_grid), expected_orbits):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(t_grid, expected_coalescence)
    assert shared.call_count == 18

    assert a_grid.shape == (3, 3)
    assert e_grid.shape == (3, 3)
    assert p_grid.shape == (3, 3)
    assert t_grid.shape == (3, 3)
    assert np.all(np.isfinite(a_grid) | np.isnan(a_grid))
    assert np.all(np.isfinite(e_grid) | np.isnan(e_grid))
    assert np.all(np.isfinite(p_grid) | np.isnan(p_grid))


def test_systems_in_eq_and_all_plots(monkeypatch):
    monkeypatch.setattr(
        gw_sim,
        "plot_n_eqs",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        gw_sim,
        "plot_all_grids",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        gw_sim,
        "neq_r_f",
        lambda *args, **kwargs: {"Neq_pbh_f_bound": 1.0},
    )

    capture = GWCapture(_make_config(gridsize=3))
    capture.get_capture_cross_section()
    capture.get_coalescence_time()

    n_eqs = capture.get_systems_in_eq(plot=True)
    n_eqs_per_pbh = capture.get_systems_in_eq_per_pbh()

    assert n_eqs.shape == (3, 3)
    assert len(n_eqs_per_pbh) == 3
    assert np.all(np.isfinite(n_eqs) | np.isnan(n_eqs))

    capture.get_all_plots()


def test_zero_capture_cross_section_contributes_zero_systems(monkeypatch):
    capture = GWCapture(_make_config(gridsize=3))
    capture.cross_section_grid = np.zeros_like(capture.M_grid)
    capture.coalescence_time = np.full_like(capture.M_grid, np.nan)
    neq_inputs = []

    monkeypatch.setattr(gw_sim, "galactic_dm_maxwell_dist", lambda **kwargs: 1.0)

    def record_neq(mass, rate, rf):
        neq_inputs.append(rate)
        return {"Neq_pbh_f_bound": rate}

    monkeypatch.setattr(gw_sim, "neq_r_f", record_neq)
    capture._systems_in_eq()

    np.testing.assert_array_equal(capture.n_eqs, np.zeros_like(capture.M_grid))
    np.testing.assert_array_equal(capture.n_eqs_per_pbh, np.zeros(capture.gridsize))
    np.testing.assert_array_equal(neq_inputs, np.zeros(capture.M_grid.size))
