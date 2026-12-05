import numpy as np
import pytest

from captus.utils.calculations import (
    U,
    baryonic_mass_and_velocity_milkyway,
    collision_cross_section,
    dict_to_sorted_arrays,
    integrate_gauss_legendre,
    integrated_rate_and_error,
    potential_energy,
    rate_and_error,
    star_number_galactic_bulge,
    star_number_at_disc,
    star_number_at_ring,
    weighted_quantile,
)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['scalar', 'array', 'empty', 'masked'])
def test_escape_speed_reuses_gravitational_parameter_kernel(dtype, kind, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.dynamics import speed_from_gravitational_parameter

    parameter = np.array([4., 1., 0., -1., np.nan], dtype=dtype)
    radius = np.array([2., 3., 1., 1., 2.], dtype=dtype)
    if kind == 'scalar':
        parameter, radius = parameter[0], radius[0]
    elif kind == 'empty':
        parameter, radius = parameter[:0], radius[:0]
    elif kind == 'masked':
        parameter = np.ma.array(parameter, mask=[False, True, False, False, False])
    original = parameter.copy(), radius.copy()
    shared = Mock(wraps=speed_from_gravitational_parameter)
    monkeypatch.setattr(calculations, 'speed_from_gravitational_parameter', shared)
    with np.errstate(divide='ignore', invalid='ignore'):
        expected = np.sqrt(2 * parameter / radius)
        actual = calculations.v_esc(parameter, radius)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    np.testing.assert_equal(parameter, original[0])
    np.testing.assert_equal(radius, original[1])
    shared.assert_called_once()
    np.testing.assert_equal(shared.call_args.args[0], 2 * parameter)
    np.testing.assert_equal(shared.call_args.args[1], radius)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('kind', ['scalar', 'array', 'masked'])
def test_sin_psi_reuses_unit_circle_ordinate(dtype, kind, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.angles import unit_circle_ordinate

    cosine = np.array([-1., -.3, 0., .7, 1., 1.1, np.nan], dtype=dtype)
    if kind == 'scalar':
        cosine = cosine[1]
    elif kind == 'masked':
        cosine = np.ma.array(cosine, mask=[False, True, False, False, False, False, False])
    original = cosine.copy()
    assert calculations.unit_circle_ordinate is unit_circle_ordinate
    shared = Mock(wraps=unit_circle_ordinate)
    monkeypatch.setattr(calculations, 'unit_circle_ordinate', shared)
    with np.errstate(invalid='ignore'):
        expected = np.sqrt(1 - cosine**2)
        actual = calculations.sin_psi(cosine)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected) and np.asarray(actual).dtype == np.asarray(expected).dtype
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    np.testing.assert_equal(cosine, original)
    shared.assert_called_once_with(cosine)


def test_collision_cross_section_reuses_circle_area():
    radii = np.array([2.0, 3.0])
    expected = np.pi * radii**2 * (1.0 + (4.0 / 5.0)**2)

    np.testing.assert_array_equal(
        collision_cross_section(radii, 4.0, 5.0), expected
    )


def test_stellar_count_helpers_share_reference_density_without_changing_estimates():
    stellar_mass = 2.0  # [M_sun]
    fraction = 0.5
    reference_stars = 0.025 * (4.0 / 3.0) * np.pi * 100.0**3 / stellar_mass
    ring_radius = 8.0  # [kpc]
    inner_radius = 0.1  # [kpc]
    outer_radius = 0.2  # [kpc]
    expected_ring = reference_stars * (2.0 * np.pi * ring_radius * 1000.0 / 200.0) * fraction
    expected_disc = reference_stars * ((outer_radius**2 - inner_radius**2) / 0.1**2) * fraction

    assert star_number_at_ring(ring_radius, stellar_mass, fraction) == pytest.approx(expected_ring)
    assert star_number_at_disc(inner_radius, outer_radius, stellar_mass, fraction) == pytest.approx(expected_disc)


def test_galactic_bulge_count_matches_shared_hernquist_mass_parameters():
    radius = 3.0  # [kpc]
    stellar_mass = 2.0  # [M_sun]
    expected_mass = 1.55e10 * (radius / (radius + 0.70))**2  # [M_sun]
    _, _, components = baryonic_mass_and_velocity_milkyway(radius, return_components=True)

    assert components[1] == pytest.approx(expected_mass, rel=1e-5)
    assert star_number_galactic_bulge(radius, stellar_mass) == pytest.approx(
        expected_mass / stellar_mass, rel=1e-12
    )


@pytest.mark.parametrize('scalar', [False, True])
@pytest.mark.parametrize('return_components', [False, True])
def test_baryonic_velocity_uses_ordered_quadrature(scalar, return_components, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.quadrature import quadrature_components

    radius = np.array([3., 8., 20.])  # [kpc]
    if scalar:
        radius = radius[1]
    else:
        monkeypatch.setattr(calculations, 'mass_enclosed_disk', lambda values, *args: np.asarray(values) * 2.)
        monkeypatch.setattr(calculations, 'mass_enclosed_spherical', lambda values, *args: np.asarray(values) * 3.)
        monkeypatch.setattr(calculations, 'circular_velocity_disk', lambda values, *args: np.asarray(values) * 4.)
        monkeypatch.setattr(calculations, 'circular_velocity_spherical', lambda values, *args: np.asarray(values) * 5.)
    original = radius.copy()
    assert calculations.quadrature_components is quadrature_components
    monkeypatch.setattr(calculations, 'quadrature_components',
                        lambda first, second, third, fourth, fifth, sixth:
                        np.sqrt(first**2 + second**2 + third**2 + fourth**2 + fifth**2 + sixth**2))
    expected = calculations.baryonic_mass_and_velocity_milkyway(radius, return_components=return_components)
    shared = Mock(wraps=quadrature_components)
    monkeypatch.setattr(calculations, 'quadrature_components', shared)
    actual = calculations.baryonic_mass_and_velocity_milkyway(radius, return_components=return_components)
    assert len(actual) == len(expected)
    for value, reference in zip(actual[:2], expected[:2]):
        np.testing.assert_equal(value, reference)
        assert type(value) is type(reference) and np.asarray(value).dtype == np.asarray(reference).dtype
    if return_components:
        for value, reference in zip(actual[2], expected[2]):
            np.testing.assert_equal(value, reference)
    shared.assert_called_once()
    assert len(shared.call_args.args) == 6 and not shared.call_args.kwargs
    np.testing.assert_equal(radius, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_milky_way_velocity_reuses_quadrature_without_changing_values(dtype, scalar, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.numerics import quadrature_pair

    baryonic = np.array([3., 12., 20.], dtype=dtype)  # [km/s]
    dark_matter = np.array([4., 5., 21.], dtype=dtype)  # [km/s]
    if scalar:
        baryonic, dark_matter = baryonic[0], dark_matter[0]
    radius = np.array([2., 8., 20.])  # [kpc]
    baryon_model = Mock(return_value=(None, baryonic))
    dark_model = Mock(return_value=(None, dark_matter))
    shared = Mock(wraps=quadrature_pair)
    assert calculations.quadrature_pair is quadrature_pair
    monkeypatch.setattr(calculations, 'baryonic_mass_and_velocity_milkyway', baryon_model)
    monkeypatch.setattr(calculations, 'dark_matter_mass_and_velocity_milkyway', dark_model)
    monkeypatch.setattr(calculations, 'quadrature_pair', shared)
    expected = np.sqrt(baryonic**2 + dark_matter**2)

    actual = calculations.circular_velocity_milkyway(radius)

    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    baryon_model.assert_called_once_with(radius)
    dark_model.assert_called_once_with(radius)
    shared.assert_called_once_with(baryonic, dark_matter)


def test_milky_way_velocity_matches_native_components():
    from captus.utils.calculations import circular_velocity_milkyway, dark_matter_mass_and_velocity_milkyway

    radius = 8.0  # [kpc]
    _, baryonic = baryonic_mass_and_velocity_milkyway(radius)
    _, dark_matter = dark_matter_mass_and_velocity_milkyway(radius)
    expected = np.sqrt(baryonic**2 + dark_matter**2)

    actual = circular_velocity_milkyway(radius)

    assert np.isfinite(actual) and actual == expected


@pytest.mark.parametrize('explicit_model', [False, True])
@pytest.mark.parametrize(('radius', 'width'), [(8., 1.), (0.25, 1.), (0.5, 1.)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stellar_shell_count_preserves_formula_and_model_binding(explicit_model, radius, width, dtype, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations

    disk, bulge = dtype(4.5), dtype(2.5)
    mass, fraction = dtype(2.), dtype(0.3)
    local_model = Mock(return_value=(None, None, (disk, bulge)))
    default_model = Mock(return_value=(None, None, (disk, bulge)))
    monkeypatch.setattr(calculations, 'baryonic_mass_and_velocity_milkyway', default_model)
    options = {'mass_and_velocity': local_model} if explicit_model else {}
    expected = (bulge / mass) * fraction + (disk / mass) * fraction

    actual = calculations.star_number_at_r(radius, width, mass, fraction, **options)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    inner, outer = radius - width / 2, radius + width / 2
    if inner < 0:
        inner = 0.001
    selected, unused = (local_model, default_model) if explicit_model else (default_model, local_model)
    selected.assert_called_once_with(outer, inner, return_components=True)
    unused.assert_not_called()


def test_stellar_shell_count_native_milky_way_accepts_explicit_model():
    from captus.utils.calculations import baryonic_mass_and_velocity_milkyway, star_number_at_r

    expected = star_number_at_r(8., 0.2, 0.8, 0.4)
    actual = star_number_at_r(8., 0.2, 0.8, 0.4, mass_and_velocity=baryonic_mass_and_velocity_milkyway)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)


@pytest.mark.parametrize('old', [False, True])
@pytest.mark.parametrize('dispersion_source', ['model', 'au', 'km'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_pbh_speed_distributions_preserve_original_formula(old, dispersion_source, dtype, scalar, monkeypatch):
    from unittest.mock import Mock
    from astropy import units as units
    import captus.utils.calculations as calculations
    from tdpy.statistics import maxwellian_component_dispersion

    speed = np.array([0., 120., 250.], dtype=dtype)  # [km/s]
    if scalar:
        speed = speed[1]
    circular_velocity = Mock(return_value=220.0)
    monkeypatch.setattr(calculations, 'circular_velocity_milkyway', circular_velocity)
    dispersion = None if dispersion_source == 'model' else (
        46.0 * units.au / units.yr if dispersion_source == 'au' else 220.0 * units.km / units.s
    )
    reference_speed = (speed * (units.km / units.s)).to(units.au / units.yr)
    if dispersion is None:
        reference_dispersion = 220.0 * (units.km / units.s)
        if not old:
            reference_dispersion = reference_dispersion.to(units.au / units.yr)
    else:
        reference_dispersion = dispersion
    raw_dispersion = reference_dispersion
    reference_dispersion = (reference_dispersion.to(units.au / units.yr) if old
                            else reference_dispersion / np.sqrt(2))
    expected = ((np.sqrt(2/np.pi)) * (reference_speed**2 / (reference_dispersion**3))
                * np.exp(- (reference_speed)**2/(2*reference_dispersion**2)))
    shared = Mock(wraps=calculations._maxwell_speed_pdf)
    monkeypatch.setattr(calculations, '_maxwell_speed_pdf', shared)
    dispersion_helper = Mock(wraps=maxwellian_component_dispersion)
    monkeypatch.setattr(calculations, 'maxwellian_component_dispersion', dispersion_helper)

    function = calculations.v_pbh_pdf_old if old else calculations.v_pbh_pdf
    actual = function(speed, 8.0, v_dm=dispersion)

    np.testing.assert_array_equal(actual.value, expected.value)
    assert actual.unit == expected.unit and actual.dtype == expected.dtype
    assert type(actual) is type(expected)
    assert dispersion_helper.call_count == int(not old)
    if not old:
        np.testing.assert_equal(dispersion_helper.call_args.args[0], raw_dispersion)
    shared.assert_called_once()
    actual_speed, actual_dispersion = shared.call_args.args
    assert actual_speed.unit == reference_speed.unit
    assert actual_dispersion.unit == reference_dispersion.unit
    np.testing.assert_array_equal(actual_speed.value, reference_speed.value)
    np.testing.assert_array_equal(actual_dispersion.value, reference_dispersion.value)
    if dispersion is None:
        circular_velocity.assert_called_once_with(8.0)
    else:
        circular_velocity.assert_not_called()


@pytest.mark.parametrize('old', [False, True])
def test_pbh_speed_distributions_share_setup_with_native_milky_way(old, monkeypatch):
    from unittest.mock import Mock
    from astropy import units as units
    import captus.utils.calculations as calculations

    speed = np.array([0., 120., 250.])  # [km/s]
    original = speed.copy()
    circular_velocity = calculations.circular_velocity_milkyway(8.) * (units.km / units.s)
    velocity = (speed * (units.km / units.s)).to(units.au / units.yr)
    dispersion = circular_velocity.to(units.au / units.yr)
    if not old:
        dispersion = dispersion / np.sqrt(2)
    expected = ((np.sqrt(2/np.pi)) * (velocity**2 / dispersion**3)
                * np.exp(-velocity**2 / (2 * dispersion**2)))
    shared = Mock(wraps=calculations._pbh_speed_pdf)
    monkeypatch.setattr(calculations, '_pbh_speed_pdf', shared)
    function = calculations.v_pbh_pdf_old if old else calculations.v_pbh_pdf

    actual = function(speed, 8.)

    np.testing.assert_array_equal(actual.value, expected.value)
    assert actual.unit == expected.unit and actual.dtype == expected.dtype
    np.testing.assert_array_equal(speed, original)
    shared.assert_called_once_with(speed, 8., None, old=old)


@pytest.mark.parametrize('radius', [4., 8.])
def test_milky_way_summary_reuses_maxwellian_dispersion(radius, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.misc as misc
    from tdpy.statistics import maxwellian_component_dispersion

    monkeypatch.setattr(misc, 'maxwellian_component_dispersion', lambda value: value / np.sqrt(2))
    expected = misc.get_MW_params(radius)
    shared = Mock(wraps=maxwellian_component_dispersion)
    monkeypatch.setattr(misc, 'maxwellian_component_dispersion', shared)
    actual = misc.get_MW_params(radius)
    assert actual.keys() == expected.keys()
    for key in actual:
        np.testing.assert_equal(actual[key], expected[key])
        assert type(actual[key]) is type(expected[key])
    shared.assert_called_once_with(actual['v_circ'])


def test_milky_way_notebook_summary_reuses_quadrature_and_preserves_output(monkeypatch):
    import contextlib
    import io
    import json
    from pathlib import Path
    from unittest.mock import Mock
    import tdpy.numerics as numerics

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    assert all(cell['metadata']['id'] == cell['id'] and cell['metadata']['language'] == 'python'
               for cell in notebook['cells'])
    namespace = {}
    shared = Mock(wraps=numerics.quadrature_pair)
    monkeypatch.setattr(numerics, 'quadrature_pair', shared)
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        exec(compile(''.join(notebook['cells'][1]['source']), str(path), 'exec'), namespace)

    for radius in ('8kpc', '2d2kpc'):
        baryonic = namespace[f'M_and_vel_bary_at_{radius}'][1]
        dark_matter = namespace[f'M_dm_at_{radius}'][1]
        expected = np.sqrt(baryonic**2 + dark_matter**2)
        actual = namespace[f'v_circ_at_{radius}']
        np.testing.assert_equal(actual, expected)
        assert type(actual) is type(expected)
    assert shared.call_count == 2
    for call, radius in zip(shared.call_args_list, ('8kpc', '2d2kpc')):
        assert call.args == (namespace[f'M_and_vel_bary_at_{radius}'][1], namespace[f'M_dm_at_{radius}'][1])
    assert output.getvalue() == ''.join(notebook['cells'][1]['outputs'][0]['text'])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
@pytest.mark.parametrize('dispersion_source', ['model', 'au', 'km'])
def test_notebook_speed_pdf_reuses_kernel_and_local_model(dtype, scalar, dispersion_source):
    import json
    from pathlib import Path
    from unittest.mock import Mock
    from astropy import units as units
    from captus.utils.calculations import _maxwell_speed_pdf
    from tdpy.statistics import maxwellian_component_dispersion

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    assert namespace['_maxwell_speed_pdf'] is _maxwell_speed_pdf
    assert namespace['maxwellian_component_dispersion'] is maxwellian_component_dispersion
    kernel = Mock(wraps=_maxwell_speed_pdf)
    namespace['_maxwell_speed_pdf'] = kernel
    dispersion_helper = Mock(wraps=maxwellian_component_dispersion)
    namespace['maxwellian_component_dispersion'] = dispersion_helper
    local_model = Mock(return_value=220.)
    namespace['circular_velocity_milkyway'] = local_model
    speed = np.array([-120., 0., 120., 250., np.nan], dtype=dtype)  # [km/s]
    if scalar:
        speed = speed[2]
    original = speed.copy()
    dispersion = None if dispersion_source == 'model' else (
        46. * units.au / units.yr if dispersion_source == 'au' else 220. * units.km / units.s
    )
    reference_speed = (speed * (units.km / units.s)).to(units.au / units.yr)
    reference_scale = ((220. * units.km / units.s).to(units.au / units.yr)
                       if dispersion is None else dispersion)
    reference_dispersion = reference_scale / np.sqrt(2)
    expected = ((np.sqrt(2/np.pi)) * (reference_speed**2 / reference_dispersion**3)
                * np.exp(-reference_speed**2 / (2 * reference_dispersion**2)))

    actual = namespace['v_pbh_pdf'](speed, 8., v_dm=dispersion)

    np.testing.assert_array_equal(actual.value, expected.value)
    assert actual.unit == expected.unit and actual.dtype == expected.dtype
    assert type(actual) is type(expected)
    np.testing.assert_equal(speed, original)
    kernel.assert_called_once()
    np.testing.assert_equal(kernel.call_args.args[0], reference_speed)
    np.testing.assert_equal(kernel.call_args.args[1], reference_dispersion)
    dispersion_helper.assert_called_once()
    np.testing.assert_equal(dispersion_helper.call_args.args[0], reference_scale)
    if dispersion is None:
        local_model.assert_called_once_with(8.)
    else:
        local_model.assert_not_called()


@pytest.mark.parametrize(('radius', 'width'), [(8., 1.), (0.25, 1.), (0.5, 1.)])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_notebook_stellar_shell_count_reuses_kernel_and_local_model(radius, width, dtype, monkeypatch):
    import json
    from pathlib import Path
    from unittest.mock import Mock
    import captus.utils.calculations as calculations

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    disk, bulge = dtype(4.5), dtype(2.5)
    mass, fraction = dtype(2.), dtype(0.3)
    model = Mock(return_value=(None, None, (disk, bulge)))
    namespace['baryonic_mass_and_velocity_milkyway'] = model
    shared = Mock(wraps=calculations.star_number_at_r)
    monkeypatch.setattr(calculations, 'star_number_at_r', shared)
    expected = (bulge / mass) * fraction + (disk / mass) * fraction

    actual = namespace['star_number_at_dr'](radius, width, mass, fraction)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once_with(radius, width, mass, fraction, mass_and_velocity=model)
    inner, outer = radius - width / 2, radius + width / 2
    if inner < 0:
        inner = 0.001
    model.assert_called_once_with(outer, inner, return_components=True)


def test_notebook_stellar_shell_count_with_native_local_model():
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    radius, width, mass, fraction = 8., 0.2, 0.8, 0.4
    disk, bulge = namespace['baryonic_mass_and_velocity_milkyway'](
        radius + width / 2, radius - width / 2, return_components=True)[2][:2]
    expected = (bulge / mass) * fraction + (disk / mass) * fraction
    actual = namespace['star_number_at_dr'](radius, width, M_star=mass, fraction=fraction)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('inner', [None, 1.0, 'quantity'])
def test_milky_way_notebook_reuses_disk_mass_without_changing_results(dtype, inner):
    import json
    from pathlib import Path
    from astropy import units as units
    from captus.utils.calculations import mass_enclosed_disk

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    assert namespace['mass_enclosed_disk'] is mass_enclosed_disk
    radii = np.array([2., 8., 20.], dtype=dtype)  # [kpc]
    original = radii.copy()
    scale = 2.35 * units.kpc  # [kpc]
    mass = 3.65e10 * units.M_sun  # [M_sun]
    inner_radius = 1. * units.kpc if inner == 'quantity' else inner
    expected = mass.value * (1 - np.exp(-radii / scale.value) * (1 + radii / scale.value))
    if inner is not None:
        value = inner_radius.value if hasattr(inner_radius, 'value') else inner_radius
        expected -= mass.value * (1 - np.exp(-value / scale.value) * (1 + value / scale.value))
    actual = namespace['mass_enclosed_disk'](radii, scale, mass, inner_radius)
    np.testing.assert_array_equal(actual, expected)
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(radii, original)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_milky_way_notebook_local_velocity_reuses_quadrature(dtype, monkeypatch):
    import json
    from pathlib import Path
    from unittest.mock import Mock
    from tdpy.numerics import quadrature_pair

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    assert namespace['quadrature_pair'] is quadrature_pair
    baryonic = np.array([3., 12., 20.], dtype=dtype)
    dark_matter = np.array([4., 5., 21.], dtype=dtype)
    namespace['baryonic_mass_and_velocity_milkyway'] = Mock(return_value=(None, baryonic))
    namespace['dark_matter_mass_and_velocity_milkyway'] = Mock(return_value=(None, dark_matter))
    shared = Mock(wraps=quadrature_pair)
    namespace['quadrature_pair'] = shared
    actual = namespace['circular_velocity_milkyway'](8.)
    np.testing.assert_array_equal(actual, np.sqrt(baryonic**2 + dark_matter**2))
    assert actual.dtype == dtype
    shared.assert_called_once_with(baryonic, dark_matter)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_milky_way_notebook_reuses_density_without_changing_results(dtype, scalar):
    import json
    from pathlib import Path
    from astropy import units as units
    from captus.utils.calculations import dm_density_profile_milkyway

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    assert namespace['dm_density_profile_milkyway'] is dm_density_profile_milkyway
    radius = np.array([0.1, 2., 8., 20.], dtype=dtype)  # [kpc]
    if scalar:
        radius = radius[2]
    original = radius.copy()
    scaled_radius = np.asarray(radius, dtype=float) * units.kpc  # [kpc]
    scale_radius = 3.86 * units.kpc  # [kpc]
    expected = (0.62 * 1e11 * units.M_sun / (4 * np.pi * scale_radius**3)
                * np.exp(-(scaled_radius / scale_radius)**0.91))
    actual = namespace['dm_density_profile_milkyway'](radius)
    np.testing.assert_array_equal(actual.value, expected.value)
    assert actual.unit == expected.unit and actual.dtype == expected.dtype
    np.testing.assert_array_equal(radius, original)

    radii, density = namespace['get_pbh_number_density_r'](1e20, 0.1, 8., 5)
    expected_radii = np.linspace(0.1, 8., 5)  # [kpc]
    expected_density = dm_density_profile_milkyway(expected_radii) / (1e20 * units.kg).to(units.M_sun)
    np.testing.assert_array_equal(radii, expected_radii)
    np.testing.assert_array_equal(density.value, expected_density.value)
    assert density.unit == expected_density.unit


def test_notebook_pbh_density_uses_current_local_profile(monkeypatch):
    import json
    from pathlib import Path
    from unittest.mock import Mock
    from astropy import units as units
    import captus.utils.calculations as calculations

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    profile = Mock(side_effect=lambda radius: np.full_like(radius, 2.) * units.M_sun / units.kpc**3)
    namespace['dm_density_profile_milkyway'] = profile
    shared = Mock(wraps=calculations.get_pbh_number_density_r)
    monkeypatch.setattr(calculations, 'get_pbh_number_density_r', shared)
    radii, density = namespace['get_pbh_number_density_r'](1e20, 0.1, 8., 4)

    np.testing.assert_array_equal(radii, np.linspace(0.1, 8., 4))
    expected = (np.full(4, 2.) * units.M_sun / units.kpc**3) / (1e20 * units.kg).to(units.M_sun)
    np.testing.assert_array_equal(density.value, expected.value)
    assert density.unit == expected.unit
    profile.assert_called_once()
    assert profile.call_args.args[0] is radii
    assert shared.call_args.kwargs['density_profile'] is profile
    shared.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize(('lower', 'upper'), [(None, None), (1., None), (None, 2.), (1., 2.), (4., 5.)])
def test_notebook_uses_shared_trapezoid_with_original_bounds(dtype, lower, upper):
    import json
    from pathlib import Path
    from captus.utils.calculations import integrate_trapezoidal

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    assert namespace['integrate_trapezoidal'] is integrate_trapezoidal
    coordinates = np.array([3., 0., 1., 2.], dtype=dtype)
    values = coordinates**2
    originals = coordinates.copy(), values.copy()
    selected = np.ones(coordinates.shape, dtype=bool)
    if lower is not None:
        selected &= coordinates >= lower
    if upper is not None:
        selected &= coordinates <= upper
    expected = np.trapezoid(values[selected], coordinates[selected])
    actual = namespace['integrate_trapezoidal'](coordinates, values, min=lower, max=upper)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    np.testing.assert_array_equal(coordinates, originals[0])
    np.testing.assert_array_equal(values, originals[1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('scalar', [False, True])
def test_notebook_uses_shared_hernquist_density(dtype, scalar):
    import json
    from pathlib import Path
    from astropy import units as units
    from captus.utils.calculations import _hernquist_density

    path = Path(__file__).resolve().parents[1] / 'notebooks' / 'MW_calculations_snippet.ipynb'
    print(f'Reading from {path}...')
    notebook = json.loads(path.read_text())
    namespace = {}
    exec(compile(''.join(notebook['cells'][0]['source']), str(path), 'exec'), namespace)
    assert namespace['_hernquist_density'] is _hernquist_density
    radius = np.array([0.1, 2., 8., 20.], dtype=dtype)  # [kpc]
    if scalar:
        radius = radius[2]
    original = radius.copy()
    mass = 1.55e10 * units.M_sun  # [M_sun]
    scale_radius = 0.70 * units.kpc  # [kpc]
    expected = ((mass.value * scale_radius.value) / ((2 * np.pi) * radius * (scale_radius.value + radius)**3)
                * units.M_sun / units.kpc**3)
    actual = namespace['_hernquist_density'](mass, scale_radius, radius)
    np.testing.assert_array_equal(actual.value, expected.value)
    assert actual.unit == expected.unit and actual.dtype == expected.dtype
    np.testing.assert_array_equal(radius, original)


@pytest.mark.parametrize('use_range', [False, True])
@pytest.mark.parametrize('custom_profile', [False, True])
def test_pbh_number_density_preserves_default_and_supports_custom_profile(use_range, custom_profile):
    from unittest.mock import Mock
    from astropy import units as units
    from captus.utils.calculations import dm_density_profile_milkyway, get_pbh_number_density_r

    outer = 8. if use_range else np.array([0.1, 2., 8.])  # [kpc]
    inner = 0.1 if use_range else None  # [kpc]
    expected_radii = np.linspace(inner, outer, 3) if use_range else outer
    profile = Mock(side_effect=lambda radius: np.ones_like(radius) * units.M_sun / units.kpc**3)
    options = {'density_profile': profile} if custom_profile else {}
    radii, density = get_pbh_number_density_r(1e20, inner, outer, 3, **options)
    expected_mass_density = profile.side_effect(expected_radii) if custom_profile else dm_density_profile_milkyway(expected_radii)
    expected_density = expected_mass_density / (1e20 * units.kg).to(units.M_sun)
    np.testing.assert_array_equal(radii, expected_radii)
    np.testing.assert_array_equal(density.value, expected_density.value)
    assert density.unit == expected_density.unit
    if custom_profile:
        profile.assert_called_once()
        assert profile.call_args.args[0] is radii
    if not use_range:
        assert radii is outer


@pytest.mark.parametrize('case', ['mixed', 'nonpositive', 'empty'])
def test_dict_to_sorted_arrays_uses_requested_keys_and_preserves_input(case):
    from copy import deepcopy

    records = {
        'late': {'coordinate': 3.0, 'density': 2.0, 'v_inf_au_yr': -10.0},
        'early': {'coordinate': 1.0, 'density': 5.0, 'v_inf_au_yr': 20.0},
        'same': {'coordinate': 1.0, 'density': 3.0, 'v_inf_au_yr': 10.0},
        'zero': {'coordinate': 2.0, 'density': 0.0, 'v_inf_au_yr': 30.0},
        'negative': {'coordinate': 4.0, 'density': -1.0, 'v_inf_au_yr': 40.0},
    }
    if case == 'nonpositive':
        records = {name: records[name] for name in ('zero', 'negative')}
    elif case == 'empty':
        records = {}
    original = deepcopy(records)

    coordinates, densities = dict_to_sorted_arrays(records, 'coordinate', 'density')

    expected_coordinates = [1.0, 1.0, 3.0] if case == 'mixed' else []
    expected_densities = [5.0, 3.0, 2.0] if case == 'mixed' else []
    np.testing.assert_array_equal(coordinates, expected_coordinates)
    np.testing.assert_array_equal(densities, expected_densities)
    assert coordinates.shape == densities.shape
    assert coordinates.ndim == densities.ndim == 1
    assert records == original


def test_weighted_quantile_omits_nonfinite_values_and_nonpositive_weights():
    values = np.array([1.0, 10.0, 3.0, np.nan, 9.0])
    weights = np.array([1.0, 0.0, 3.0, 7.0, np.inf])
    quantiles = np.array([-1.0, 0.0, 0.25, 0.5, 1.0, 2.0])

    result = weighted_quantile(values, quantiles, weights=weights)

    np.testing.assert_allclose(
        result, [1.0, 1.0, 1.0, 1.6666666666666665, 3.0, 3.0]
    )
    np.testing.assert_array_equal(values, [1.0, 10.0, 3.0, np.nan, 9.0])
    np.testing.assert_array_equal(weights, [1.0, 0.0, 3.0, 7.0, np.inf])


def test_weighted_quantile_without_weights_matches_numpy_for_multidimensional_values():
    values = np.array([[1.0, 3.0], [5.0, 7.0]])
    quantiles = np.array([0.25, 0.75])

    np.testing.assert_array_equal(
        weighted_quantile(values, quantiles), np.quantile(values, quantiles)
    )


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('quantiles', [0.5, [-1.0, 0.25, 0.75, 2.0]])
def test_weighted_quantile_reuses_finite_pair_mask(dtype, quantiles, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.statistics import finite_pair_mask

    values = np.array([1., np.nan, 3., 4., 5., 6., 7.], dtype=dtype)
    weights = np.array([1., 2., np.inf, -1., 0., 4., np.nan], dtype=dtype)
    originals = values.copy(), weights.copy()
    monkeypatch.setattr(calculations, 'finite_pair_mask',
                        lambda first, second: np.isfinite(first) & np.isfinite(second))
    expected = calculations.weighted_quantile(values, quantiles, weights=weights)
    shared = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(calculations, 'finite_pair_mask', shared)
    actual = calculations.weighted_quantile(values, quantiles, weights=weights)

    np.testing.assert_array_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], values.astype(float))
    np.testing.assert_array_equal(shared.call_args.args[1], weights.astype(float))
    np.testing.assert_equal(values, originals[0])
    np.testing.assert_equal(weights, originals[1])
    shared.reset_mock()
    np.testing.assert_array_equal(calculations.weighted_quantile([1., 3.], 0.5), 2.)
    shared.assert_not_called()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('exclude_zeros', [False, True])
def test_gauss_legendre_reuses_finite_pair_mask(dtype, exclude_zeros, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.statistics import finite_pair_mask

    coordinates = np.array([3., 0., 2., 1., np.nan, 4., 5.], dtype=dtype)
    values = np.array([7., 0., 5., 3., 99., np.nan, np.inf], dtype=dtype)
    originals = coordinates.copy(), values.copy()
    assert calculations.finite_pair_mask is finite_pair_mask
    monkeypatch.setattr(calculations, 'finite_pair_mask', lambda first, second: np.isfinite(first) & np.isfinite(second))
    expected = calculations.integrate_gauss_legendre(coordinates, values, n=6, exclude_zeros=exclude_zeros)
    shared = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(calculations, 'finite_pair_mask', shared)
    actual = calculations.integrate_gauss_legendre(coordinates, values, n=6, exclude_zeros=exclude_zeros)

    assert actual == expected and type(actual) is type(expected)
    converted_x, converted_y = coordinates.astype(float), values.astype(float)
    selected = converted_y != 0 if exclude_zeros else np.ones(values.size, dtype=bool)
    np.testing.assert_array_equal(shared.call_args.args[0], converted_x[selected])
    np.testing.assert_array_equal(shared.call_args.args[1], converted_y[selected])
    shared.assert_called_once()
    np.testing.assert_equal(coordinates, originals[0])
    np.testing.assert_equal(values, originals[1])


def test_integrate_gauss_legendre_reuses_shared_rule_and_preserves_filters():
    coordinates = np.array([3.0, 0.0, 2.0, 1.0, np.nan])
    values = np.array([7.0, 0.0, 5.0, 3.0, 99.0])

    assert integrate_gauss_legendre(
        coordinates, values, n=6, exclude_zeros=True
    ) == pytest.approx(10.0)
    assert integrate_gauss_legendre([1.0, np.nan], [3.0, 4.0]) == 0.0


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('angular_momentum', [[0., 0., 1.], [0., 0., -1.], [1., 0., 0.], [0., 0., 0.]])
def test_relative_inclination_preserves_clipped_angle(dtype, angular_momentum, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.exoplanet import inclination_from_cosine

    momentum = np.array(angular_momentum, dtype=dtype)  # [m^2 / s]
    velocity = np.array([0., 1., 0.], dtype=dtype)  # [m / s]
    separation = np.array([1., 0., 0.], dtype=dtype)  # [m]
    originals = [value.copy() for value in (momentum, velocity, separation)]
    with np.errstate(divide='ignore', invalid='ignore'):
        reference_momentum = np.cross(separation, velocity)
        cosine = np.dot(momentum, reference_momentum / np.linalg.norm(reference_momentum)) / np.linalg.norm(momentum)
        clipped = np.clip(cosine, -1, 1)
        expected = np.degrees(np.arccos(clipped))
        assert calculations.inclination_from_cosine is inclination_from_cosine
        shared = Mock(wraps=inclination_from_cosine)
        monkeypatch.setattr(calculations, 'inclination_from_cosine', shared)
        actual = calculations.beta_2(momentum, velocity, separation)
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    assert np.asarray(actual).dtype == np.asarray(expected).dtype
    for value, original in zip((momentum, velocity, separation), originals):
        np.testing.assert_array_equal(value, original)
    shared.assert_called_once()
    np.testing.assert_equal(shared.call_args.args[0], clipped)
    assert shared.call_args.kwargs == {'degrees_ufunc': True}


def test_relative_inclination_uses_shared_tdpy():
    import subprocess
    import sys

    code = '''
import sys
import numpy as np
import tdpy.exoplanet
import tdpy.util
assert callable(tdpy.exoplanet.inclination_from_cosine)
from captus.utils.calculations import beta_2
momentum = np.array([0., 0., 1.], dtype=np.float32)
velocity = np.array([0., 1., 0.], dtype=np.float32)
separation = np.array([1., 0., 0.], dtype=np.float32)
assert beta_2(momentum, velocity, separation) == 0.
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('kind', ['array', 'scalar', 'quantity'])
def test_gauss_legendre_integral_reuses_sum_of_products(kind, monkeypatch):
    from astropy import units as units
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.statistics import sum_of_products

    lower, upper = (1. * units.m, 3. * units.m) if kind == 'quantity' else (1., 3.)
    integrand = (lambda values: 2.) if kind == 'scalar' else (lambda values: values**2)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    coordinates = 0.5 * (upper - lower) * nodes + 0.5 * (upper + lower)
    expected = 0.5 * (upper - lower) * np.sum(weights * integrand(coordinates))
    assert calculations.sum_of_products is sum_of_products
    shared = Mock(wraps=sum_of_products)
    monkeypatch.setattr(calculations, 'sum_of_products', shared)

    actual = calculations.gauss_legendre_integral(integrand, lower, upper, n_points=8)

    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected)
    shared.assert_called_once()
    np.testing.assert_array_equal(shared.call_args.args[0], weights)
    np.testing.assert_equal(shared.call_args.args[1], integrand(coordinates))
    assert not shared.call_args.kwargs


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_integrated_rate_reuses_sum_of_products_without_changing_results(dtype, monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.statistics import sum_of_products

    coordinates = np.array([0., 1., 2.], dtype=dtype)
    rate = np.array([1., 2., 4.], dtype=dtype)
    errors = np.array([.1, .2, .4], dtype=dtype)
    originals = coordinates.copy(), rate.copy(), errors.copy()
    assert calculations.sum_of_products is sum_of_products
    monkeypatch.setattr(calculations, 'sum_of_products', lambda first, second: np.sum(first * second))
    expected = calculations.integrated_rate_and_error(coordinates, rate, errors, n_gl=8, q_vals=[.16, .5, .84])
    shared = Mock(wraps=sum_of_products)
    monkeypatch.setattr(calculations, 'sum_of_products', shared)

    actual = calculations.integrated_rate_and_error(coordinates, rate, errors, n_gl=8, q_vals=[.16, .5, .84])

    for value, reference in zip(actual, expected):
        np.testing.assert_equal(value, reference)
        assert type(value) is type(reference)
    assert shared.call_count == len(coordinates) + 1
    np.testing.assert_array_equal(shared.call_args.args[0], actual[4])
    np.testing.assert_array_equal(shared.call_args.args[1], rate.astype(float))
    for value, original in zip((coordinates, rate, errors), originals):
        np.testing.assert_array_equal(value, original)


def test_integrated_rate_uses_shared_confidence_multipliers(monkeypatch):
    from unittest.mock import Mock
    import captus.utils.calculations as calculations
    from tdpy.numerics import quadrature_sum

    assert calculations.quadrature_sum is quadrature_sum
    shared = Mock(wraps=quadrature_sum)
    monkeypatch.setattr(calculations, 'quadrature_sum', shared)
    result = integrated_rate_and_error([0.0, 1.0], [1.0, 1.0], [0.1, 0.2], n_gl=4)
    total_rate, total_error, ci68, ci95, _, _ = result

    assert total_rate == pytest.approx(1.0)
    assert ci68 == pytest.approx((total_rate - total_error, total_rate + total_error))
    assert ci95 == pytest.approx((total_rate - 1.96 * total_error, total_rate + 1.96 * total_error))
    shared.assert_called_once()
    weighted_errors = shared.call_args.args[0]
    assert total_error == np.sqrt(np.sum(weighted_errors**2))


def test_integrated_rate_quadrature_uses_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.quadrature_sum)
from captus.utils.calculations import integrated_rate_and_error, quadrature_sum
values = np.array([.1, .2, .3], dtype=np.float32)
expected = np.sqrt(np.sum(values**2))
actual = quadrature_sum(values)
assert actual == expected and type(actual) is type(expected)
total, error, _, _, weights, _ = integrated_rate_and_error([0., 1.], [1., 1.], [.1, .2], n_gl=4)
assert error == np.sqrt(np.sum((weights * np.array([.1, .2]))**2))
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_legacy_potential_energy_name_preserves_argument_order():
    first_gravitational_parameter = np.array([4.0, 9.0])  # [m^3/s^2]
    second_gravitational_parameter = np.array([2.0, 5.0])  # [m^3/s^2]
    first_separation = np.array([2.0, 3.0])  # [m]
    second_separation = np.array([4.0, 10.0])  # [m]

    np.testing.assert_array_equal(
        U(
            first_gravitational_parameter,
            second_gravitational_parameter,
            first_separation,
            second_separation,
        ),
        potential_energy(
            first_gravitational_parameter,
            first_separation,
            second_gravitational_parameter,
            second_separation,
        ),
    )


@pytest.mark.parametrize(
    ('confidence', 'expected_bounds'),
    [(0.95, [1.804, 2.196]), (0.68, [1.9, 2.1])],
)
def test_rate_and_error_uses_scalar_confidence(confidence, expected_bounds):
    arguments = ([2.0], [4.0], [0.2])
    result = rate_and_error(*arguments) if confidence == 0.95 else rate_and_error(*arguments, conf=confidence)

    mean_rate, rate_error, interval = result
    np.testing.assert_allclose(mean_rate, [2.0])
    np.testing.assert_allclose(rate_error, [0.1])
    np.testing.assert_allclose([interval[0][0], interval[1][0]], expected_bounds)