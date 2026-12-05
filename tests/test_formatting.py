import pytest
import numpy as np

from captus.utils.formatting import sci_notation_latex


@pytest.mark.parametrize('value', [np.float32(-0.0023), np.float32(3e4), -1e-10, 0.0001, 1.0, 9.9995, 1e100])
def test_decimal_exponent_shared_by_formatters(value, monkeypatch):
    from unittest.mock import Mock
    from captus.utils import formatting, misc
    from tdpy.plotting import decimal_exponent

    exponent = int(np.floor(np.log10(abs(value))))
    assert decimal_exponent(value) == exponent
    assert type(decimal_exponent(value)) is int
    coefficient = value / 10**exponent
    if abs(coefficient - 1.0) < 1e-3:
        expected = r'10$^{{{}}}$'.format(exponent)
    elif abs(coefficient - 10.0) < 1e-3:
        expected = r'10$^{{{}}}$'.format(exponent + 1)
    else:
        expected = r'${:.1f} \times 10^{{{}}}$'.format(coefficient, exponent)
    assert formatting.decimal_exponent is decimal_exponent
    assert misc.decimal_exponent is decimal_exponent
    shared_formatting = Mock(wraps=decimal_exponent)
    shared_misc = Mock(wraps=decimal_exponent)
    monkeypatch.setattr(formatting, 'decimal_exponent', shared_formatting)
    monkeypatch.setattr(misc, 'decimal_exponent', shared_misc)
    assert formatting.sci_notation_latex(value) == expected
    shared_formatting.assert_called_once_with(value)
    assert misc.round_uncertainty_and_value(value, 0, sc_notation=True)[2] == exponent
    assert misc._format_pm(value, 0.1, scientific=True).endswith(r'\times 10^{' + str(exponent) + '}$')
    assert shared_misc.call_count == 2


@pytest.mark.parametrize(('value', 'error'), [(12.3, 0.45), (-0.0023, 0.0007), (0., 0.0123), (0., 0.)])
def test_scientific_uncertainty_preserves_value_and_error_scaling(value, error, monkeypatch):
    from unittest.mock import Mock
    from captus.utils import misc
    from tdpy.plotting import decimal_exponent

    shared = Mock(wraps=decimal_exponent)
    monkeypatch.setattr(misc, 'decimal_exponent', shared)
    if error == 0:
        exponent = int(np.floor(np.log10(abs(value)))) if value != 0 else 0
        expected = (f'{value / 10**exponent:.3g}', '0', exponent)
    else:
        exponent = int(np.floor(np.log10(abs(value if value != 0 else error))))
        scaled = misc.round_uncertainty_and_value(value / 10**exponent, error / 10**exponent)
        expected = (*scaled, exponent)
    assert misc.round_uncertainty_and_value(value, error, sc_notation=True) == expected
    assert shared.call_count == (0 if value == 0 and error == 0 else 1)


def test_pandas_table_uses_shared_exponent_for_significant_figures(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from captus.utils import misc
    from tdpy.plotting import decimal_exponent

    shared = Mock(wraps=decimal_exponent)
    monkeypatch.setattr(misc, 'decimal_exponent', shared)
    analysis = SimpleNamespace(results_dictionary={'value': 12.3, 'errors': {'interval': (0.035, -0.079)}})
    table = misc.create_analysis_pandas_table(
        [analysis], rows=[['value']], row_labels=['Value'], cols_labels=['Sample'], ci_list=['interval'],
    )
    def original_round(value):
        return np.round(value, -int(np.floor(np.log10(abs(value)))))
    lower, upper, value = map(original_round, (0.035, -0.079, 12.3))
    assert table.loc['Value', 'Sample'] == fr'{value} $_{{-{lower}}}^{{+{upper}}}$'
    assert shared.call_count == 3


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "0"),
        (1e4, r"10$^{4}$"),
        (2.3e4, r"$2.3 \times 10^{4}$"),
        (9.9995, r"10$^{1}$"),
    ],
)
def test_sci_notation_latex(value, expected):
    assert sci_notation_latex(value) == expected


@pytest.mark.parametrize('with_intervals', [False, True])
@pytest.mark.parametrize('custom_headers', [False, True])
@pytest.mark.parametrize('convert_units', [False, True])
def test_analysis_latex_table_preserves_values_labels_and_intervals(tmp_path, monkeypatch, capsys, with_intervals, custom_headers, convert_units):
    from copy import deepcopy
    from types import SimpleNamespace

    from astropy import constants
    from captus.utils.misc import create_analysis_latex_table

    analyses = [SimpleNamespace(results_dictionary={
        'mC': index * constants.M_sun.value,
        'plain': 1.25 * index,
        'outer': {'inner': {'rate': 2e-6 * index}},
        'errors': {'plain_ci': (1.0 * index, 1.5 * index),
                   'rate_ci': (1e-6 * index, 3e-6 * index)},
    }) for index in (1, 2)]
    original = deepcopy([analysis.results_dictionary for analysis in analyses])
    rows = [('plain',), ('outer', 'inner', 'rate')]
    labels = ['Plain value', 'Rate']
    intervals = ['plain_ci', 'rate_ci'] if with_intervals else None
    factors = [None, 1000.0] if convert_units else None
    headers = ['First', 'Second'] if custom_headers else None
    output = tmp_path / 'analysis_table.tex'
    monkeypatch.setenv('TDPY_VERBOSITY', '0')

    table = create_analysis_latex_table(
        analyses, rows, labels, ci_lists=intervals, unit_change=factors,
        cols_labels=headers, fmt='.3e', filename=output,
    )

    assert capsys.readouterr().out == ''
    assert output.read_text(encoding='utf-8') == table
    assert all(label in table for label in labels)
    if custom_headers:
        assert all(header in table for header in headers)
    else:
        assert r'M$_{\odot}$' in table
    for analysis in analyses:
        catalog = analysis.results_dictionary
        values = [catalog['plain'], catalog['outer']['inner']['rate']]
        for row_index, value in enumerate(values):
            factor = 1000.0 if convert_units and row_index == 1 else 1.0
            if with_intervals:
                lower, upper = catalog['errors'][intervals[row_index]]
                expected = f'{value * factor:.2e} ({lower * factor:.2e}, {upper * factor:.2e})'
            else:
                expected = f'{value * factor:.3e}'
            assert expected in table
    assert [analysis.results_dictionary for analysis in analyses] == original


@pytest.mark.parametrize('table_type', ['latex', 'pandas'])
@pytest.mark.parametrize('custom_headers', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_analysis_table_reuses_solar_mass_conversion(table_type, custom_headers, dtype, monkeypatch):
    from copy import deepcopy
    from types import SimpleNamespace
    from unittest.mock import Mock
    from astropy import constants
    from captus.utils import misc
    from tdpy.stellar import kilograms_to_solar_masses

    analyses = [SimpleNamespace(results_dictionary={'mC': dtype(mass), 'value': value})
                for mass, value in [(1.e29, 1.2), (2.e29, 3.4)]]
    original = deepcopy([analysis.results_dictionary for analysis in analyses])
    arguments = dict(analysis_list=analyses, rows=[('value',)], row_labels=['Value'],
                     cols_labels=['First', 'Second'] if custom_headers else None)
    function = misc.create_analysis_latex_table if table_type == 'latex' else misc.create_analysis_pandas_table
    assert misc.kilograms_to_solar_masses is kilograms_to_solar_masses
    monkeypatch.setattr(misc, 'kilograms_to_solar_masses', lambda mass: mass / constants.M_sun.value)
    expected = function(**arguments)
    shared = Mock(wraps=kilograms_to_solar_masses)
    monkeypatch.setattr(misc, 'kilograms_to_solar_masses', shared)
    actual = function(**arguments)
    if table_type == 'latex':
        assert actual == expected
    else:
        import pandas as pd
        pd.testing.assert_frame_equal(actual, expected, check_exact=True)
    assert shared.call_count == (0 if custom_headers else len(analyses))
    assert [analysis.results_dictionary for analysis in analyses] == original


def test_pandas_table_defaults_unit_conversion_and_accepts_custom_headers():
    from types import SimpleNamespace

    from captus.utils.misc import create_analysis_pandas_table

    analysis = SimpleNamespace(results_dictionary={'value': 2.0})
    table = create_analysis_pandas_table(
        [analysis], rows=[['value']], row_labels=['Value'],
        cols_labels=['Sample'],
    )

    assert table.loc['Value', 'Sample'] == 2.0


def test_r_k_table_uses_default_metrics_when_omitted():
    from types import SimpleNamespace

    from captus.utils.misc import create_r_k_table

    analysis = SimpleNamespace(results_dictionary={
        'total_occurrences_gl': {
            'capture_rate_gl': 2.0,
            'total_systems_neq_gl': 3.0,
        },
        'total_pbh_neq_n': {
            'Neq_pbh_f_full': 4.0,
            'Neq_pbh_f_bound': 5.0,
        },
        'errors': {
            'total_cap_err': 0.1,
            'total_neq_err': 0.2,
            'full_neq_err': 0.3,
            'bound_neq_err': 0.4,
        },
    })

    table = create_r_k_table({8.0: [analysis]})

    assert table.shape == (4, 1)
    assert table.columns.tolist() == [r'$k=1$']


@pytest.mark.parametrize('options', [
    {'row_labels': ['one']},
    {'ci_lists': ['interval']},
    {'unit_change': [1.0]},
    {'cols_labels': []},
])
def test_analysis_latex_table_rejects_mismatched_labels_or_options(tmp_path, options):
    from types import SimpleNamespace
    from captus.utils.misc import create_analysis_latex_table

    output = tmp_path / 'invalid_table.tex'
    arguments = dict(
        analysis_list=[SimpleNamespace(results_dictionary={'value': 1.0})],
        rows=[('value',), ('value',)], row_labels=['one', 'two'],
        cols_labels=['sample'], filename=output,
    )
    arguments.update(options)
    with pytest.raises(ValueError, match='length'):
        create_analysis_latex_table(**arguments)
    assert not output.exists()


@pytest.mark.parametrize('verbosity', ['0', '1'])
def test_analysis_latex_table_logs_only_requested_file_output(tmp_path, monkeypatch, capsys, verbosity):
    from types import SimpleNamespace
    from captus.utils.misc import create_analysis_latex_table

    monkeypatch.setenv('TDPY_VERBOSITY', verbosity)
    arguments = dict(
        analysis_list=[SimpleNamespace(results_dictionary={'value': 1.25})],
        rows=['value'], row_labels=['Value'], cols_labels=['Sample'],
    )
    table = create_analysis_latex_table(**arguments)
    assert '1.250000' in table
    assert capsys.readouterr().out == ''
    assert not list(tmp_path.iterdir())
    output = tmp_path / 'table.tex'
    assert create_analysis_latex_table(**arguments, filename=output) == table
    expected = f'Writing to {output}...\n' if verbosity == '1' else ''
    assert capsys.readouterr().out == expected
    assert output.read_text(encoding='utf-8') == table