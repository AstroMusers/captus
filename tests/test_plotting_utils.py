import numpy as np
import pandas as pd
import pytest

from captus.utils.plotting_utils import advanced_stats


@pytest.mark.parametrize('mask', [
    [], [False] * 6, [True] * 6, [True, True, False, True, True, False],
    [0, 2, 1, 0, -1, 0], np.array([[True, True], [False, True], [True, False]]),
    np.ma.array([True, True, False, True], mask=[False, True, False, False]),
    pd.Series([False, True, True, False], index=['d', 'c', 'b', 'a']),
])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_stability_summaries_reuse_contiguous_groups(mask, dtype, monkeypatch):
    from itertools import groupby
    from operator import itemgetter
    from unittest.mock import Mock
    import captus.utils.plotting_utils as plotting
    from tdpy.time_series import contiguous_index_groups

    indices = np.where(mask)[0]
    groups = [list(map(itemgetter(1), group))
              for _, group in groupby(enumerate(indices), lambda pair: pair[0] - pair[1])]
    values = np.arange(6, dtype=dtype) + dtype(0.5)
    time = np.arange(6, dtype=dtype) * dtype(0.25)
    if groups:
        longest = max(groups, key=len)
        expected_mask = np.zeros_like(values, dtype=bool)
        expected_mask[longest] = True
        expected_longest = expected_mask, np.mean(values[longest]), time[longest[0]], time[longest[-1]]
        expected_segments = [(time[group[0]], time[group[-1]], time[group[-1]] - time[group[0]])
                             for group in groups]
        durations = [duration for _, _, duration in expected_segments]
        expected_regions = np.sum(durations), np.max(durations), expected_segments
    else:
        expected_longest = (None, None, None, None)
        expected_regions = (0, 0, [])
    shared = Mock(wraps=contiguous_index_groups)
    monkeypatch.setattr(plotting, 'contiguous_index_groups', shared)
    longest = plotting.find_longest_stable(mask, values, time)
    regions = plotting.get_stable_regions(mask, time)
    np.testing.assert_equal(longest, expected_longest)
    np.testing.assert_equal(regions, expected_regions)
    assert [type(value) for value in longest] == [type(value) for value in expected_longest]
    assert [type(value) for value in regions] == [type(value) for value in expected_regions]
    assert shared.call_count == (2 if groups else 1)
    for call_args in shared.call_args_list:
        np.testing.assert_array_equal(call_args.args[0], indices)


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_plot_pair_masks_reuse_finite_positive_predicate(dtype, masked, monkeypatch):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.statistics import finite_pair_mask

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == 'valid_mask' and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Name) and node.value.func.id == '_finite_positive_pair']
    assert len(assignments) == 6
    first = np.array([1., np.nan, 2., 3., np.inf, 4., 5.], dtype=dtype)
    second = np.array([.1, 2., 0., -1., 3., np.inf, np.nan], dtype=dtype)
    if masked:
        first = np.ma.array(first, mask=[True, False, False, False, False, False, False])
        second = np.ma.array(second, mask=[False, False, True, False, False, False, False])
    originals = first.copy(), second.copy()
    expected = np.isfinite(first) & np.isfinite(second) & (second > 0)
    assert plotting.finite_pair_mask is finite_pair_mask
    finite = Mock(wraps=finite_pair_mask)
    monkeypatch.setattr(plotting, 'finite_pair_mask', finite)
    for assignment in assignments:
        shared = Mock(wraps=plotting._finite_positive_pair)
        namespace = {'x_array': first, 'y_array': second, 'time_array': first, 'voxel_array': first,
                     'metric_array': second, '_finite_positive_pair': shared}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        actual = namespace['valid_mask']
        np.testing.assert_equal(actual, expected)
        assert type(actual) is type(expected) and actual.dtype == expected.dtype
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        assert shared.call_args.args[0] is first and shared.call_args.args[1] is second
        shared.assert_called_once()
    assert finite.call_count == len(assignments)
    np.testing.assert_equal(first, originals[0])
    np.testing.assert_equal(second, originals[1])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_plot_finite_pair_masks_preserve_original_selection(dtype, masked):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.statistics import finite_pair_mask

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in {'valid', 'valid_mask'} and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Name) and node.value.func.id == 'finite_pair_mask']
    assert len(assignments) == 2
    first = np.array([0., np.nan, 2., np.inf, -1.], dtype=dtype)
    second = np.array([0., 2., np.inf, 3., -2.], dtype=dtype)
    if masked:
        first = np.ma.array(first, mask=[True, False, False, False, False])
    expected = np.isfinite(first) & np.isfinite(second)
    assert plotting.finite_pair_mask is finite_pair_mask
    for assignment in assignments:
        shared = Mock(wraps=finite_pair_mask)
        namespace = {'x_array': first, 'y_array': second, 'finite_pair_mask': shared}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        actual = namespace[assignment.targets[0].id]
        np.testing.assert_equal(actual, expected)
        assert type(actual) is type(expected) and actual.dtype == expected.dtype
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        assert shared.call_args.args[0] is first and shared.call_args.args[1] is second
        shared.assert_called_once()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('masked', [False, True])
def test_plot_three_value_mask_preserves_original_selection(dtype, masked):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.statistics import finite_values_mask

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == 'valid_mask' and 'finite_values_mask' in ast.unparse(node.value)]
    assert len(assignments) == 1
    first = np.array([1., np.nan, 2., 3., 4., 5.], dtype=dtype)
    second = np.array([.1, 2., 0., -1., 3., 4.], dtype=dtype)
    third = np.array([1., 2., 3., 4., np.inf, 6.], dtype=dtype)
    if masked:
        third = np.ma.array(third, mask=[True, False, False, False, False, False])
    originals = [values.copy() for values in (first, second, third)]
    expected = np.isfinite(first) & np.isfinite(second) & np.isfinite(third) & (second > 0)
    assert plotting.finite_values_mask is finite_values_mask
    shared = Mock(wraps=finite_values_mask)
    namespace = {'x_array': first, 'y_array': second, 'z_array': third, 'finite_values_mask': shared}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(source), 'exec'), namespace)
    actual = namespace['valid_mask']
    np.testing.assert_equal(actual, expected)
    assert type(actual) is type(expected) and actual.dtype == expected.dtype
    np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
    assert all(value is argument for value, argument in zip((first, second, third), shared.call_args.args))
    shared.assert_called_once()
    for values, original in zip((first, second, third), originals):
        np.testing.assert_equal(values, original)


@pytest.mark.parametrize('metric', [
    [], [1.], [1., 2.], [1., 2., 3., 4.], (1., 2., 3.),
    np.array([], dtype=np.float32), np.array([[1., 2.], [3., 4.]], dtype=np.float32),
    np.float64(3.), np.array(3.), [np.array([]), 2.],
])
def test_plot_metric_flattening_reuses_shared_branch(metric):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting

    def original(values, unit_factor):
        if isinstance(values, (list, tuple)):
            if len(values) > 2:
                values = values[1:-1]
            if len(values) == 0:
                return []
            return [float(value * unit_factor) for value in values if np.size(value) > 0]
        if isinstance(values, np.ndarray) and values.ndim > 0:
            return (values.flatten() * unit_factor).tolist()
        return [float(values * unit_factor)]

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    plot_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Plots')
    methods = {node.name: node for node in plot_class.body if isinstance(node, ast.FunctionDef)}
    first = methods['multiple_analysis_metric_gaussian_kde_multipanel']
    local_function = next(node for node in ast.walk(first) if isinstance(node, ast.FunctionDef)
                          and node.name == 'process_metric')
    shared = Mock(wraps=plotting._flatten_metric_values)
    namespace = {'np': np, 'time_stamp': None, '_flatten_metric_values': shared}
    exec(compile(ast.Module(body=[local_function], type_ignores=[]), str(source), 'exec'), namespace)
    expected = original(metric, 2.)
    actual = namespace['process_metric'](metric, 2.)
    assert actual == expected and type(actual) is type(expected)
    assert shared.call_args.args[0] is metric and shared.call_args.args[1] == 2.
    shared.assert_called_once()

    last = methods['plot_kde']
    assignments = [node for node in ast.walk(last) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in {'data_x', 'data_y'}]
    assert len(assignments) == 2
    shared.reset_mock()
    namespace = {'metric_x': metric, 'metric_y': metric, 'unit_change': [2., 2.],
                 '_flatten_metric_values': shared}
    exec(compile(ast.Module(body=assignments, type_ignores=[]), str(source), 'exec'), namespace)
    assert namespace['data_x'] == namespace['data_y'] == expected
    assert shared.call_count == 2


def test_plot_metric_timestamp_branch_retains_nearest_selection():
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    plot_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Plots')
    method = next(node for node in plot_class.body if isinstance(node, ast.FunctionDef)
                  and node.name == 'multiple_analysis_metric_gaussian_kde_multipanel')
    function = next(node for node in ast.walk(method) if isinstance(node, ast.FunctionDef)
                    and node.name == 'process_metric')
    shared = Mock(wraps=plotting._flatten_metric_values)
    output = Mock()
    times = [np.array([3., 5., 5., 9.]), np.array([]), np.array([14., 16.]), np.array([10., 0.])]
    first = [np.array([1., 2., 3., 4.]), np.array([]), np.array([5., 6.]), np.array([7., 8.])]
    second = [np.array([11., 12., 13., 14.]), np.array([]), np.array([15., 16.]), np.array([17., 18.])]
    namespace = {'np': np, 'time_stamp': 5., 'times': times, 'print': output,
                 '_flatten_metric_values': shared}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)

    actual = namespace['process_metric'](first, 2., second, 3.)

    assert actual == ([4., 14.], [36., 51.])
    output.assert_called_once_with('  Time filtering: 1 points skipped')
    shared.assert_not_called()


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('thresholds', [[0., 1., 3., 4.], [], [np.nan, np.inf]])
def test_survivor_plot_loops_share_percentage_and_preserve_boundaries(dtype, thresholds):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    loops = [node for node in ast.walk(tree) if isinstance(node, ast.For)
             and isinstance(node.target, ast.Name) and node.target.id == 't'
             and isinstance(node.iter, ast.Name) and node.iter.id == 'survivor_per_at_t']
    assert len(loops) == 2
    lifetimes = np.array([0., 1., 3., 3., np.inf, np.nan], dtype=dtype)  # [yr]
    original = lifetimes.copy()
    expected = {time: (np.sum(lifetimes > time) / len(lifetimes)) * 100 for time in thresholds}
    for loop in loops:
        shared = Mock(wraps=plotting._survivor_percentage)
        output = Mock()
        namespace = {'np': np, 'survivor_per_at_t': thresholds, 'all_lifetimes': lifetimes,
                     'survivors': {}, '_survivor_percentage': shared, 'print': output, 'panel_idx': 0}
        exec(compile(ast.Module(body=[loop], type_ignores=[]), str(source), 'exec'), namespace)
        assert list(namespace['survivors']) == list(expected)
        for time in thresholds:
            np.testing.assert_equal(namespace['survivors'][time], expected[time])
            assert type(namespace['survivors'][time]) is type(expected[time])
        assert shared.call_count == len(thresholds)
        for call, time in zip(shared.call_args_list, thresholds):
            assert call.args[0] is lifetimes and call.args[1] is time
        np.testing.assert_array_equal(lifetimes, original)


@pytest.mark.parametrize('ranges', [None, [None, None], [[0., 1.], [0., 1.]]])
@pytest.mark.parametrize('dtype', [np.bool_, np.int8])
def test_plot_range_percentage_preserves_lazy_branch_and_masks(ranges, dtype):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == 'within_percentage']
    assert len(assignments) == 2
    x_mask = np.array([1, 0, 1, 0], dtype=dtype)
    y_mask = np.array([1, 1, 0, 0], dtype=dtype)
    originals = x_mask.copy(), y_mask.copy()
    expected = np.sum([x_mask & y_mask]) / len(x_mask) * 100 if ranges is not None and ranges[0] is not None else 100
    for assignment in assignments:
        shared = Mock(wraps=plotting._within_percentage)
        namespace = {'ranges': ranges, '_within_percentage': shared}
        if ranges is not None and ranges[0] is not None:
            namespace.update(x_mask=x_mask, y_mask=y_mask)
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        assert namespace['within_percentage'] == expected
        assert type(namespace['within_percentage']) is type(expected)
        if ranges is not None and ranges[0] is not None:
            shared.assert_called_once_with(x_mask, y_mask)
        else:
            shared.assert_not_called()
    np.testing.assert_array_equal(x_mask, originals[0])
    np.testing.assert_array_equal(y_mask, originals[1])


@pytest.mark.parametrize("value", [0.0, -0.012, 1.234, 9876.0])
def test_one_significant_figure_formatter_matches_python_format(value):
    from captus.utils.plotting_utils import format_to_1sf

    assert format_to_1sf(value, 0) == f"{value:.1g}"


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int32])
@pytest.mark.parametrize('masked', [False, True])
@pytest.mark.parametrize('reference', [[1., 3.], [0., 0.], [1., -1.], [np.nan, 2.]])
def test_annotation_normalization_preserves_reference_and_zero_guard(dtype, masked, reference):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.statistics import normalize_by_sum

    source = Path(plotting.__file__)
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id == 'counts' and isinstance(node.value, ast.IfExp)
                   and isinstance(node.value.body, ast.Call) and isinstance(node.value.body.func, ast.Name)
                   and node.value.body.func.id == 'normalize_by_sum']
    assert len(assignments) == 2
    counts = np.array([[1., 2.], [3., 4.]], dtype=dtype)
    if masked:
        counts = np.ma.array(counts, mask=[[False, True], [False, False]])
    original = counts.copy()
    expected = counts / np.sum(reference) if np.sum(reference) != 0 else counts
    for assignment in assignments:
        shared = Mock(wraps=normalize_by_sum)
        namespace = {'np': np, 'counts': counts, 'annotate_norm_list': reference,
                     'normalize_by_sum': shared}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        actual = namespace['counts']
        np.testing.assert_equal(actual, expected)
        np.testing.assert_array_equal(np.ma.getmaskarray(actual), np.ma.getmaskarray(expected))
        assert type(actual) is type(expected) and actual.dtype == expected.dtype
        if np.sum(reference) == 0:
            assert actual is counts
            shared.assert_not_called()
        else:
            shared.assert_called_once_with(counts, reference=reference)
    np.testing.assert_equal(counts, original)


@pytest.mark.parametrize('dtype', ['=f4', '=f8', '<f4', '<f8', '>f4', '>f8'])
def test_advanced_stats_accepts_byte_orders_without_mutating_input(dtype):
    values = np.array([0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0], dtype=dtype)
    original = values.tobytes()
    coordinates = np.arange(values.size, dtype=float)

    stable = advanced_stats(3, 0.1, 0.1, values, coordinates)

    np.testing.assert_array_equal(stable, [False, True, False, False, True, True, False])
    assert values.tobytes() == original
    assert values.dtype == np.dtype(dtype)


@pytest.mark.parametrize('solar_label', [False, True])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_plot_label_conversions_reuse_solar_mass_helper(solar_label, dtype):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.stellar import kilograms_to_solar_masses
    from tdpy.verbosity import print

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and isinstance(node.value, ast.IfExp) and isinstance(node.value.body, ast.Call)
                   and isinstance(node.value.body.func, ast.Name)
                   and node.value.body.func.id == 'kilograms_to_solar_masses'
                   and isinstance(node.value.test, ast.Compare)
                   and isinstance(node.value.test.comparators[0], ast.Name)
                   and node.value.test.comparators[0].id == 'analysis_zlabel']
    assert len(assignments) == 1
    assert plotting.kilograms_to_solar_masses is kilograms_to_solar_masses
    mass = dtype(1.e29)  # [kg]
    label = [r'M$_{\odot}$'] if solar_label else ['kg']
    expected = mass / constants.M_sun.value if solar_label else mass
    for assignment in assignments:
        shared = Mock(wraps=kilograms_to_solar_masses)
        namespace = {'zkey': mass, 'analysis_zlabel': label, 'kilograms_to_solar_masses': shared}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        assert namespace['zkey'] == expected and type(namespace['zkey']) is type(expected)
        assert shared.call_count == int(solar_label)


@pytest.mark.parametrize('mass', [None, np.float32(1.e29), np.float64(2.e29)])
def test_optional_plot_label_conversions_preserve_missing_mass(mass):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.stellar import kilograms_to_solar_masses
    from tdpy.verbosity import print

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and isinstance(node.value, ast.IfExp) and isinstance(node.value.body, ast.Call)
                   and isinstance(node.value.body.func, ast.Name)
                   and node.value.body.func.id == 'kilograms_to_solar_masses'
                   and isinstance(node.value.test, ast.Compare)
                   and isinstance(node.value.test.ops[0], ast.IsNot)]
    assert len(assignments) == 3
    expected = None if mass is None else mass / constants.M_sun.value
    for assignment in assignments:
        shared = Mock(wraps=kilograms_to_solar_masses)
        namespace = {'zkey': mass, 'zkey_values': [mass], 'analysis_idx': 0,
                     'kilograms_to_solar_masses': shared}
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        assert namespace['zkey'] == expected and type(namespace['zkey']) is type(expected)
        assert shared.call_count == int(mass is not None)


@pytest.mark.parametrize('solar_label', [False, True])
def test_metric_plot_preserves_solar_label_rendering(solar_label, plot_manager, monkeypatch):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.stellar import kilograms_to_solar_masses

    plot_manager.analysis_dicts = {
        'first': {'mC': 1.e29, 'coordinate': 1., 'metric': 2.},
        'second': {'mC': 2.e29, 'coordinate': 2., 'metric': 3.},
    }
    labels = [r'M$_{\odot}$'] if solar_label else ['kg']

    def render():
        plot_manager.multiple_analysis_metric_wrt_x(['metric'], 'Metric', metric_xname='coordinate',
                                                     analysis_zlabel=labels, save=False)
        figure = plt.gcf()
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba()).copy()
        plt.close(figure)
        return pixels

    with plt.rc_context({'text.usetex': False}):
        monkeypatch.setattr(plotting, 'kilograms_to_solar_masses', lambda mass: mass / constants.M_sun.value)
        expected = render()
        shared = Mock(wraps=kilograms_to_solar_masses)
        monkeypatch.setattr(plotting, 'kilograms_to_solar_masses', shared)
        actual = render()
    np.testing.assert_array_equal(actual, expected)
    assert shared.call_count == (2 if solar_label else 0)
    assert np.any(actual[:, :, :3] != actual[0, 0, :3])


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_plot_solar_mass_calls_preserve_original_arithmetic(dtype):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.stellar import kilograms_to_solar_masses
    from tdpy.verbosity import print

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'kilograms_to_solar_masses']
    assert len(calls) == 11
    mass = dtype(1.e29)  # [kg]
    expected = mass / constants.M_sun.value
    for call in calls:
        shared = Mock(wraps=kilograms_to_solar_masses)
        namespace = {'zkey': mass, 'zkey_values': [mass], 'analysis_idx': 0, 'mC': mass,
                     'sorted_mC_values': [mass], 'i': 0, 'kilograms_to_solar_masses': shared}
        actual = eval(compile(ast.Expression(call), str(source), 'eval'), namespace)
        assert actual == expected and type(actual) is type(expected)
        shared.assert_called_once_with(mass)


def test_multipanel_kde_renders_original_finite_positive_pairs(plot_manager, monkeypatch):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting

    x_values = [999., 1., 2., 3., 4., 5., 6., np.nan, np.inf, 999.]
    y_values = [999., 1., 2., 0., 3., -1., 4., 1., 2., 999.]
    plot_manager.analysis_dicts = {
        'first': {'mC': constants.M_sun.value, 'V100': {'v_inf': 100000., 'x': x_values, 'y': y_values}},
        'second': {'mC': 2 * constants.M_sun.value, 'V100': {'v_inf': 100000., 'x': x_values, 'y': y_values}},
    }
    shared = Mock(wraps=plotting._finite_positive_pair)
    renderer = Mock(wraps=plotting.sns.kdeplot)
    monkeypatch.setattr(plotting, '_finite_positive_pair', shared)
    monkeypatch.setattr(plotting.sns, 'kdeplot', renderer)
    with plt.rc_context({'text.usetex': False}):
        try:
            plot_manager.multiple_analysis_metric_gaussian_kde_multipanel(
                ['x'], ['y'], 'X', 'Y', ['Blues'], percentage_annotations=True, save=False,
            )
            assert renderer.call_count == 2
            for call in renderer.call_args_list:
                frame = call.kwargs['data']
                np.testing.assert_array_equal(frame['x'].to_numpy(), [1., 2., 4., 6.])
                np.testing.assert_array_equal(frame['y'].to_numpy(), [1., 2., 3., 4.])
            assert shared.call_count == 2
            figure = plt.gcf()
            assert any(text.get_text() == r'100\%' for text in figure.axes[0].texts)
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            pixels = np.asarray(canvas.buffer_rgba())
            assert np.any(pixels[:, :, :3] != pixels[0, 0, :3])
        finally:
            plt.close('all')


def test_weighted_kde_renders_original_finite_samples(plot_manager, monkeypatch):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import captus.three_body_capture.plotting.plotting as plotting

    x_values = np.array([1., 2., 4., 6., np.nan, 8., 9., 10.])
    y_values = np.array([1., 3., 2., 5., 1., 0., -1., 2.])
    weights = np.array([1., 2., 3., 4., 1., 1., 1., np.inf])
    originals = x_values.copy(), y_values.copy(), weights.copy()
    plot_manager.analysis_dicts = {
        'test': {'V100': {'mc': {}, 'n_captured': 1, 'mC': 1.,
                          'x': x_values, 'y': y_values, 'weight': weights}},
    }
    finite = Mock(wraps=plotting.finite_values_mask)
    kernel = Mock(wraps=plotting.gaussian_kde)
    sampling = Mock(wraps=plot_manager._analysis_sampling_parameters)
    monkeypatch.setattr(plotting, 'finite_values_mask', finite)
    monkeypatch.setattr(plotting, 'gaussian_kde', kernel)
    monkeypatch.setattr(plot_manager, '_analysis_sampling_parameters', sampling)
    with plt.rc_context({'text.usetex': False}):
        try:
            plot_manager.multiple_analysis_gaussian_kde(
                ['x', 'y'], ['X', 'Y'], 'weight', 'Weight',
                scale=[[['linear', 'linear', 'linear']]], save=False,
            )
            sampling.assert_called_once()
            assert sampling.call_args.args[1:] == ('mC', False)
            assert sampling.call_args.kwargs == {}
            finite.assert_called_once()
            for value, expected in zip(finite.call_args.args, originals):
                np.testing.assert_equal(np.asarray(value).ravel(), expected)
            kernel.assert_called_once()
            np.testing.assert_array_equal(kernel.call_args.args[0], [[1., 2., 4., 6.], [1., 3., 2., 5.]])
            np.testing.assert_array_equal(kernel.call_args.kwargs['weights'], [1., 2., 3., 4.])
            figure = plt.gcf()
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            pixels = np.asarray(canvas.buffer_rgba())
            assert np.any(pixels[:, :, :3] != pixels[0, 0, :3])
        finally:
            plt.close('all')
    for values, original in zip((x_values, y_values, weights), originals):
        np.testing.assert_equal(values, original)


@pytest.mark.parametrize('normalize', [False, 'norm'])
def test_weighted_kde_preserves_original_sampling_loop(plot_manager, monkeypatch, normalize):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    plot_manager.analysis_dicts = {'test': {'V100': {
        'mc': {}, 'n_captured': 1, 'mC': 1., 'norm': 4.,
        'x': np.array([1., 2., 4., 6., 8.]),
        'y': np.array([1., 3., 2., 5., 4.]),
        'weight': np.array([1., 2., 3., 4., 5.]),
    }}}
    helper = plot_manager._analysis_sampling_parameters

    def original(analyses, zkey, normalization):
        masses, normalizations = [], []
        for analysis in analyses:
            vkey = list(analysis.keys())[0]
            masses.append(plot_manager._get_metric_from_sources(analysis, vkey, zkey))
            for velocity in analysis.keys():
                if 'V' in velocity and normalization:
                    normalizations.append(plot_manager._get_metric_from_sources(analysis, velocity, normalization))
        return masses, normalizations, []

    def render():
        plot_manager.multiple_analysis_gaussian_kde(
            ['x', 'y'], ['X', 'Y'], 'weight', 'Weight',
            scale=[[['linear', 'linear', 'linear']]], normalize=normalize, save=False)
        figure = plt.gcf()
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba()).copy()
        plt.close(figure)
        return pixels

    with plt.rc_context({'text.usetex': False}):
        try:
            monkeypatch.setattr(plot_manager, '_analysis_sampling_parameters', original)
            expected = render()
            shared = Mock(wraps=helper)
            monkeypatch.setattr(plot_manager, '_analysis_sampling_parameters', shared)
            actual = render()
            np.testing.assert_array_equal(actual, expected)
            shared.assert_called_once()
            assert shared.call_args.args[1:] == ('mC', normalize)
            assert shared.call_args.kwargs == {}
        finally:
            plt.close('all')


def test_plot_kde_renders_original_flattened_values(plot_manager, monkeypatch):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting

    x_values = [1., 2., 4., 5., 7., 8.]
    y_values = [.9, 1.8, 1.2, 2.4, 1.5, 2.7]
    plot_manager.analysis_dicts = {'test': {'mC': constants.M_sun.value,
                                           'V100': {'x': x_values, 'y': y_values}}}
    shared = Mock(wraps=plotting._flatten_metric_values)
    finite = Mock(wraps=plotting.finite_pair_mask)
    renderer = Mock(wraps=plotting.sns.kdeplot)
    monkeypatch.setattr(plotting, '_flatten_metric_values', shared)
    monkeypatch.setattr(plotting, 'finite_pair_mask', finite)
    monkeypatch.setattr(plotting.sns, 'kdeplot', renderer)
    with plt.rc_context({'text.usetex': False}):
        figure, axis = plt.subplots()
        try:
            plot_manager.plot_kde([['x', 'y']], ['X', 'Y'], ax=axis, fill=[False],
                                  cmaps=['Blues'], unit_change=(2., 3.))
            renderer.assert_called_once()
            frame = renderer.call_args.kwargs['data']
            np.testing.assert_array_equal(frame['X'].to_numpy(), np.array(x_values[1:-1]) * 2.)
            np.testing.assert_array_equal(frame['Y'].to_numpy(), np.array(y_values[1:-1]) * 3.)
            assert shared.call_count == 2
            finite.assert_called_once()
            canvas = FigureCanvasAgg(figure)
            canvas.draw()
            pixels = np.asarray(canvas.buffer_rgba())
            assert np.any(pixels[:, :, :3] != pixels[0, 0, :3])
        finally:
            plt.close(figure)
    assert x_values == [1., 2., 4., 5., 7., 8.]
    assert y_values == [.9, 1.8, 1.2, 2.4, 1.5, 2.7]


@pytest.mark.parametrize('kind', [
    'plot_capture_cross_section', 'plot_n_eqs', 'plot_coalescence_time', 'plot_all_grids',
])
@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('inherit', [False, True])
def test_gw_plots_save_requested_theme(tmp_path, monkeypatch, kind, typeplotback, inherit):
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    from PIL import Image
    from captus.gw_capture import plotting
    from tdpy.plotting import plot_background_colors, plot_style

    monkeypatch.setattr(plotting, 'save_directory', str(tmp_path) + '/')
    masses = np.geomspace(0.01, 10.0, 4)  # [M_sun]
    velocities = np.array([100.0, 300.0, 600.0, 1000.0])  # [km/s]
    grid = np.arange(1.0, 17.0).reshape(4, 4)
    original_grid = grid.copy()
    background, foreground = plot_background_colors(typeplotback)
    save = plt.Figure.savefig

    def capture_and_save(figure, path, **kwargs):
        assert figure.get_facecolor() == to_rgba(background)
        for axis in figure.axes:
            assert axis.get_facecolor() == to_rgba(background)
            assert axis.xaxis.label.get_color() == foreground
            assert axis.yaxis.label.get_color() == foreground
        return save(figure, path, **kwargs)

    monkeypatch.setattr(plt.Figure, 'savefig', capture_and_save)
    options = {} if inherit else {'typeplotback': typeplotback}
    outer_theme = typeplotback if inherit else ('dark' if typeplotback == 'white' else 'white')
    with plot_style(outer_theme):
        plt.rcParams.update({'text.usetex': False, 'font.family': 'DejaVu Serif', 'savefig.dpi': 60})
        original_settings = dict(plt.rcParams)
        arguments = [masses, velocities, grid]
        if kind == 'plot_all_grids':
            arguments.extend([grid * 2, grid * 3])
        try:
            getattr(plotting, kind)(*arguments, 'test', 8, **options)
            assert dict(plt.rcParams) == original_settings
        finally:
            plt.close('all')
    np.testing.assert_array_equal(grid, original_grid)
    paths = list(tmp_path.glob('*.png'))
    assert len(paths) == 1
    with Image.open(paths[0]) as image:
        pixels = np.asarray(image.convert('RGB'))
        expected = tuple(int(channel * 255) for channel in to_rgba(background)[:3])
        assert tuple(pixels[0, 0]) == expected
        assert np.any(pixels != expected)


@pytest.fixture
def plot_manager(tmp_path, monkeypatch):
    from captus.three_body_capture.plotting import Plots

    work = tmp_path / 'work'
    work.mkdir()
    monkeypatch.chdir(work)
    data = {'test': {
        'V100': {'mc': {'v_inf': 100000.0}, 'n_captured': 1, 'metric': 1.0},
        'V200': {'mc': {'v_inf': 200000.0}, 'n_captured': 1, 'metric': 2.0},
    }}
    return Plots('theme', [], analysis_dictionaries=data)


def test_voxel_histogram_preserves_normalized_annotations(plot_manager, monkeypatch):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.statistics import normalize_by_sum

    plot_manager.analysis_dicts = {
        'first': {'V100': {'mc': {}, 'n_captured': 4, 'mC': 1., 'norm': 4.,
                           'voxel_a': 1., 'voxel_b': 2.,
                           'metric_a': np.array([1., 2., 3., 4.]),
                           'metric_b': np.array([2., 3., 4., 5.])}},
        'second': {'V200': {'mc': {}, 'n_captured': 4, 'mC': 2., 'norm': 4.,
                            'voxel_a': 3., 'voxel_b': 4.,
                            'metric_a': np.array([1., 2., 3., 4.]),
                            'metric_b': np.array([2., 3., 4., 5.])}},
    }
    scales = [[['linear', 'linear', 'linear']] * 2 for _ in range(2)]
    arguments = (['metric_a', 'metric_b'], ['Metric A', 'Metric B'],
                 ['voxel_a', 'voxel_b'], ['Voxel A', 'Voxel B'])
    options = dict(scale=scales, normalize_annotation='norm', annotate_bins=True,
                   custom_voxel_bins=False, voxel_range=None, voxel_bins=[2, 2],
                   metric_bins=2, save=False)
    helper = plot_manager._analysis_sampling_parameters

    def original(analyses, zkey, normalize, *, annotate_bins=False, normalize_annotation=False):
        zkey_values, norm_const_list, annotate_norm_list = [], [], []
        for analysis in analyses:
            vkey = list(analysis.keys())[0]
            zkey_values.append(plot_manager._get_metric_from_sources(analysis, vkey, zkey))
            for velocity in analysis.keys():
                if 'V' in velocity:
                    if normalize:
                        norm_const_list.append(plot_manager._get_metric_from_sources(analysis, velocity, normalize))
                    if annotate_bins and normalize_annotation:
                        annotate_norm_list.append(plot_manager._get_metric_from_sources(
                            analysis, velocity, normalize_annotation))
        return zkey_values, norm_const_list, annotate_norm_list

    monkeypatch.setattr(plot_manager, '_analysis_sampling_parameters', original)
    monkeypatch.setattr(plotting, 'normalize_by_sum',
                        lambda values, *, reference: values / np.sum(reference))
    with plt.rc_context({'text.usetex': False}):
        try:
            plot_manager.multiple_analysis_voxel_2dhistogram(*arguments, **options)
            expected = plt.gcf()
            shared = Mock(wraps=normalize_by_sum)
            sampling = Mock(wraps=helper)
            monkeypatch.setattr(plotting, 'normalize_by_sum', shared)
            monkeypatch.setattr(plot_manager, '_analysis_sampling_parameters', sampling)
            plot_manager.multiple_analysis_voxel_2dhistogram(*arguments, **options)
            actual = plt.gcf()
            sampling.assert_called_once()
            assert sampling.call_args.args[1:] == ('mC', False)
            assert sampling.call_args.kwargs == {'annotate_bins': True, 'normalize_annotation': 'norm'}
            assert shared.call_count == 4
            for call in shared.call_args_list:
                assert call.kwargs == {'reference': [4., 4.]}
            for previous, current in zip(expected.axes[:4], actual.axes[:4], strict=True):
                assert [text.get_text() for text in current.texts] == [text.get_text() for text in previous.texts]
                np.testing.assert_array_equal(current.collections[0].get_array(), previous.collections[0].get_array())
                assert current.texts
            canvas = FigureCanvasAgg(actual)
            canvas.draw()
            pixels = np.asarray(canvas.buffer_rgba()).copy()
            previous_canvas = FigureCanvasAgg(expected)
            previous_canvas.draw()
            np.testing.assert_array_equal(pixels, np.asarray(previous_canvas.buffer_rgba()))
            assert np.any(pixels[:, :, :3] != pixels[0, 0, :3])
        finally:
            plt.close('all')


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
@pytest.mark.parametrize('empty', [False, True])
def test_sorted_analysis_values_preserve_order_types_and_lookup(plot_manager, monkeypatch, dtype, empty):
    from unittest.mock import Mock, call

    analyses = [{'mC': dtype(value)} for value in (2., np.nan, 1., 1.)]
    if empty:
        analyses = []
    originals = [analysis.copy() for analysis in analyses]
    lookup = Mock(side_effect=lambda analysis, key, metric: analysis[metric])
    monkeypatch.setattr(plot_manager, '_get_metric_from_sources', lookup)
    values = [analysis['mC'] for analysis in analyses]
    expected_indices = np.argsort(values)
    indices, sorted_values, sorted_analyses = plot_manager._sorted_analysis_values(analyses, 'mC')
    np.testing.assert_array_equal(indices, expected_indices)
    assert indices.dtype == expected_indices.dtype
    for actual, index in zip(sorted_values, expected_indices, strict=True):
        np.testing.assert_equal(actual, values[index])
        assert type(actual) is type(values[index])
    assert all(actual is analyses[index] for actual, index in zip(sorted_analyses, expected_indices, strict=True))
    assert lookup.call_args_list == [call(analysis, None, 'mC') for analysis in analyses]
    for actual, original in zip(analyses, originals, strict=True):
        np.testing.assert_equal(actual['mC'], original['mC'])


@pytest.mark.parametrize('normalize', [False, 'norm'])
@pytest.mark.parametrize('annotate_bins', [False, True])
@pytest.mark.parametrize('normalize_annotation', [False, 'annot'])
def test_analysis_sampling_parameters_preserve_lookup_order(
        plot_manager, monkeypatch, normalize, annotate_bins, normalize_annotation):
    import copy
    from unittest.mock import Mock, call

    analyses = [
        {'meta': {'mC': 10.}, 'V100': {'norm': 2., 'annot': 3.}, 'V200': {'norm': 4., 'annot': 5.}},
        {'V300': {'mC': 20., 'norm': 6., 'annot': 7.}, 'other': {}},
    ]
    original = copy.deepcopy(analyses)
    lookup = Mock(side_effect=lambda analysis, key, metric: analysis[key][metric])
    monkeypatch.setattr(plot_manager, '_get_metric_from_sources', lookup)

    masses, normalizations, annotations = plot_manager._analysis_sampling_parameters(
        analyses, 'mC', normalize, annotate_bins=annotate_bins, normalize_annotation=normalize_annotation)

    assert masses == [10., 20.]
    assert normalizations == ([2., 4., 6.] if normalize else [])
    assert annotations == ([3., 5., 7.] if annotate_bins and normalize_annotation else [])
    expected_calls = []
    for analysis, first_key, velocities in ((analyses[0], 'meta', ('V100', 'V200')),
                                            (analyses[1], 'V300', ('V300',))):
        expected_calls.append(call(analysis, first_key, 'mC'))
        for velocity in velocities:
            if normalize:
                expected_calls.append(call(analysis, velocity, 'norm'))
            if annotate_bins and normalize_annotation:
                expected_calls.append(call(analysis, velocity, 'annot'))
    assert lookup.call_args_list == expected_calls
    assert analyses == original


def test_analysis_sampling_parameters_retains_empty_and_invalid_inputs(plot_manager):
    assert plot_manager._analysis_sampling_parameters([], 'mC', False) == ([], [], [])
    with pytest.raises(IndexError):
        plot_manager._analysis_sampling_parameters([{}], 'mC', False)


@pytest.mark.parametrize('convert_solar', [False, True])
@pytest.mark.parametrize('solar_label', [False, True])
@pytest.mark.parametrize('normalize', [False, 'norm'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_velocity_analysis_parameters_preserve_lookup_order_and_units(
        plot_manager, monkeypatch, convert_solar, solar_label, normalize, dtype):
    from unittest.mock import Mock, call
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.stellar import kilograms_to_solar_masses

    first = {'V100': {'mC': dtype(1.e29), 'norm': dtype(2.)}}
    second = {'V200': {'mC': dtype(2.e29), 'norm': dtype(3.)}}
    analyses = [first, second]
    labels = [r'M$_{\odot}$'] if solar_label else ['kg']
    lookup = Mock(side_effect=lambda analysis, key, metric: analysis[key][metric])
    conversion = Mock(wraps=kilograms_to_solar_masses)
    monkeypatch.setattr(plot_manager, '_get_metric_from_sources', lookup)
    monkeypatch.setattr(plotting, 'kilograms_to_solar_masses', conversion)

    masses, normalizations = plot_manager._analysis_parameters(
        analyses, 'mC', normalize, analysis_zlabel=labels, convert_solar=convert_solar)

    expected_masses = [entry[next(iter(entry))]['mC'] for entry in analyses]
    if convert_solar and solar_label:
        expected_masses = [value / constants.M_sun.value for value in expected_masses]
    for actual, expected in zip(masses, expected_masses, strict=True):
        np.testing.assert_equal(actual, expected)
        assert type(actual) is type(expected)
    expected_norms = [dtype(2.), dtype(3.)] if normalize else [1., 1.]
    assert normalizations == expected_norms
    assert [type(value) for value in normalizations] == [type(value) for value in expected_norms]
    expected_calls = []
    for analysis, key in zip(analyses, ('V100', 'V200'), strict=True):
        expected_calls.append(call(analysis, key, 'mC'))
        if normalize:
            expected_calls.append(call(analysis, key, 'norm'))
    assert lookup.call_args_list == expected_calls
    assert conversion.call_count == (2 if convert_solar and solar_label else 0)


def test_velocity_analysis_parameters_preserves_empty_inputs(plot_manager):
    assert plot_manager._analysis_parameters([], 'mC', False, convert_solar=True) == ([], [])
    with pytest.raises(IndexError):
        plot_manager._analysis_parameters([{}], 'mC', False)


@pytest.mark.parametrize('solar_label', [False, True])
@pytest.mark.parametrize('normalize', [False, 'norm'])
@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_analysis_parameters_preserve_direct_lookup_order_and_units(plot_manager, monkeypatch, solar_label, normalize, dtype):
    from unittest.mock import Mock, call
    from astropy import constants
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.stellar import kilograms_to_solar_masses

    analyses = [{'mC': dtype(1.e29), 'norm': dtype(2.)}, {'mC': dtype(2.e29), 'norm': dtype(3.)}]
    labels = [r'M$_{\odot}$'] if solar_label else ['kg']
    lookup = Mock(side_effect=lambda analysis, *, v_key, metric_name: analysis[metric_name])
    conversion = Mock(wraps=kilograms_to_solar_masses)
    monkeypatch.setattr(plot_manager, '_get_metric_from_sources', lookup)
    monkeypatch.setattr(plotting, 'kilograms_to_solar_masses', conversion)

    masses, normalizations = plot_manager._analysis_parameters(
        analyses, 'mC', normalize, analysis_zlabel=labels, convert_solar=True, by_velocity=False)

    expected_masses = [analysis['mC'] / constants.M_sun.value if solar_label else analysis['mC']
                       for analysis in analyses]
    for actual, expected in zip(masses, expected_masses, strict=True):
        np.testing.assert_equal(actual, expected)
        assert type(actual) is type(expected)
    expected_norms = [dtype(2.), dtype(3.)] if normalize else [1., 1.]
    assert normalizations == expected_norms
    assert [type(value) for value in normalizations] == [type(value) for value in expected_norms]
    expected_calls = []
    for analysis in analyses:
        expected_calls.append(call(analysis, v_key=None, metric_name='mC'))
        if normalize:
            expected_calls.append(call(analysis, v_key=None, metric_name='norm'))
    assert lookup.call_args_list == expected_calls
    assert conversion.call_count == (2 if solar_label else 0)


def test_velocity_multipanel_mass_collection_preserves_rendering(plot_manager, monkeypatch):
    import copy
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    plot_manager.analysis_dicts = {
        'first': {'V100': {'mc': {'v_inf': 100000.}, 'n_captured': 1, 'mC': 1., 'metric': 2.},
                  'V200': {'mc': {'v_inf': 200000.}, 'n_captured': 1, 'mC': 1., 'metric': 4.}},
        'second': {'V100': {'mc': {'v_inf': 100000.}, 'n_captured': 1, 'mC': 2., 'metric': 3.},
                   'V200': {'mc': {'v_inf': 200000.}, 'n_captured': 1, 'mC': 2., 'metric': 5.}},
    }
    original_data = copy.deepcopy(plot_manager.analysis_dicts)
    helper = plot_manager._analysis_parameters

    def original(analyses, zkey, normalize):
        assert normalize is False
        values = []
        for analysis in analyses:
            vkey = list(analysis.keys())[0]
            values.append(plot_manager._get_metric_from_sources(analysis, vkey, zkey))
        return values, [1.] * len(values)

    def render():
        result = plot_manager.multiple_analysis_metric_wrt_v_multipanel(
            ['metric'], 'Metric', metric_labels=['Metric'], scale='linear', normalize=False, save=False)
        assert result is None
        figure = plt.gcf()
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba()).copy()
        lines = [(line.get_xdata().copy(), line.get_ydata().copy()) for axis in figure.axes for line in axis.lines]
        plt.close(figure)
        return pixels, lines

    with plt.rc_context({'text.usetex': False}):
        try:
            monkeypatch.setattr(plot_manager, '_analysis_parameters', original)
            expected = render()
            shared = Mock(wraps=helper)
            monkeypatch.setattr(plot_manager, '_analysis_parameters', shared)
            actual = render()
            np.testing.assert_array_equal(actual[0], expected[0])
            assert len(actual[1]) == len(expected[1]) == 2
            for first, second in zip(actual[1], expected[1], strict=True):
                np.testing.assert_array_equal(first[0], second[0])
                np.testing.assert_array_equal(first[1], second[1])
            shared.assert_called_once()
            assert shared.call_args.args[1:] == ('mC', False)
            assert shared.call_args.kwargs == {}
            assert plot_manager.analysis_dicts == original_data
        finally:
            plt.close('all')


def test_mass_only_plot_methods_reuse_analysis_parameters():
    import ast
    from pathlib import Path
    import captus.three_body_capture.plotting.plotting as plotting

    expected = {
        'multiple_analysis_metric_wrt_v_multipanel',
        'multiple_analysis_metric_array_wrt_v_twinaxis_multipanel',
        'multiple_analysis_metric_array_wrt_v_twinaxis_violin',
        'multiple_analysis_time_series_2dhistogram', 'multiple_analysis_time_series_2dhistogram_multipanel',
        'multiple_analysis_metric_array_wrt_m_twinaxis_violin',
        'multiple_analysis_metric_array_wrt_v_m_twinaxis_violin',
    }
    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Plots')
    methods = {method.name: method for method in cls.body if isinstance(method, ast.FunctionDef)}
    for name in expected:
        calls = [node for node in ast.walk(methods[name]) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == '_analysis_parameters']
        assert len(calls) == 1
        assert isinstance(calls[0].args[2], ast.Constant) and calls[0].args[2].value is False


@pytest.mark.parametrize('kind', ['single', 'twin'])
@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('solar_label', [False, True])
@pytest.mark.parametrize('normalize', [False, 'norm'])
def test_x_axis_plots_preserve_parameter_loop_and_rendering(
        plot_manager, monkeypatch, kind, typeplotback, solar_label, normalize):
    import copy
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    import captus.three_body_capture.plotting.plotting as plotting

    plot_manager.analysis_dicts = {
        'first': {'mC': 1.e29, 'coordinate': 1., 'norm': 2., 'left': 2., 'right': 6.},
        'second': {'mC': 2.e29, 'coordinate': 2., 'norm': 4., 'left': 4., 'right': 8.},
    }
    original_data = copy.deepcopy(plot_manager.analysis_dicts)
    helper = plot_manager._analysis_parameters

    def original(analyses, zkey, normalization, *, analysis_zlabel, convert_solar, by_velocity):
        assert convert_solar and not by_velocity
        masses, normalizations = [], []
        for analysis in analyses:
            value = plot_manager._get_metric_from_sources(analysis, v_key=None, metric_name=zkey)
            value = plotting.kilograms_to_solar_masses(value) if r'M$_{\odot}$' in analysis_zlabel else value
            masses.append(value)
            normalizations.append(plot_manager._get_metric_from_sources(analysis, v_key=None, metric_name=normalization)
                                  if normalization else 1.0)
        return masses, normalizations

    label = r'M$_{\odot}$' if solar_label else 'kg'
    options = dict(metric_xname='coordinate', analysis_key=['second', 'first'],
                   analysis_zlabel=['mass', label], normalize=normalize, fig_size=(5, 3),
                   save=False, typeplotback=typeplotback)

    def render():
        if kind == 'single':
            result = plot_manager.multiple_analysis_metric_wrt_x(['left'], 'Left',
                                                                 scale=['linear', 'linear'], **options)
        else:
            result = plot_manager.multiple_analysis_metric_wrt_x_twinaxis(
                [['left'], ['right']], ['Left', 'Right'], scale=['linear', 'linear', 'linear'], **options)
        assert result is None
        figure = plt.gcf()
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba()).copy()
        lines = [(line.get_xdata().copy(), line.get_ydata().copy()) for axis in figure.axes for line in axis.lines]
        plt.close(figure)
        return pixels, lines

    with plt.rc_context({'text.usetex': False}):
        try:
            monkeypatch.setattr(plot_manager, '_analysis_parameters', original)
            expected = render()
            shared = Mock(wraps=helper)
            monkeypatch.setattr(plot_manager, '_analysis_parameters', shared)
            actual = render()
            np.testing.assert_array_equal(actual[0], expected[0])
            assert len(actual[1]) == len(expected[1])
            for first, second in zip(actual[1], expected[1], strict=True):
                np.testing.assert_array_equal(first[0], second[0])
                np.testing.assert_array_equal(first[1], second[1])
            shared.assert_called_once()
            assert shared.call_args.kwargs == {'analysis_zlabel': ['mass', label],
                                               'convert_solar': True, 'by_velocity': False}
            assert plot_manager.analysis_dicts == original_data
        finally:
            plt.close('all')


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('normalize', [False, 'norm'])
@pytest.mark.parametrize('solar_label', [False, True])
def test_velocity_multipanel_preserves_original_units_and_rendering(
        plot_manager, monkeypatch, typeplotback, normalize, solar_label):
    import copy
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    plot_manager.analysis_dicts = {
        'first': {'V100': {'mc': {'v_inf': 100.}, 'n_captured': 1, 'mC': 1.e29, 'norm': 2., 'left': 2., 'right': 6.},
                  'V200': {'mc': {'v_inf': 200.}, 'n_captured': 1, 'mC': 1.e29, 'norm': 2., 'left': 4., 'right': 8.}},
        'second': {'V100': {'mc': {'v_inf': 100.}, 'n_captured': 1, 'mC': 2.e29, 'norm': 4., 'left': 4., 'right': 8.},
                   'V200': {'mc': {'v_inf': 200.}, 'n_captured': 1, 'mC': 2.e29, 'norm': 4., 'left': 8., 'right': 12.}},
    }
    original_data = copy.deepcopy(plot_manager.analysis_dicts)
    helper = plot_manager._analysis_parameters

    def original(analyses, zkey, normalization):
        masses, normalizations = [], []
        for analysis in analyses:
            vkey = list(analysis.keys())[0]
            masses.append(plot_manager._get_metric_from_sources(analysis, vkey, zkey))
            normalizations.append(plot_manager._get_metric_from_sources(analysis, vkey, normalization)
                                  if normalization else 1.0)
        return masses, normalizations

    def render():
        label = r'M$_{\odot}$' if solar_label else 'kg'
        result = plot_manager.multiple_analysis_metric_wrt_v_twinaxis_multipanel(
            [['left'], ['right']], ['Left', 'Right'], metric_labels=[['Left'], ['Right']],
            analysis_zlabel=['mass', label], scale=['linear', 'linear', 'linear'],
            normalize=normalize, fig_size=(5, 4), save=False, typeplotback=typeplotback)
        assert result is None
        figure = plt.gcf()
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba()).copy()
        lines = [(line.get_xdata().copy(), line.get_ydata().copy()) for axis in figure.axes for line in axis.lines]
        labels = [text.get_text() for axis in figure.axes for text in axis.texts]
        plt.close(figure)
        return pixels, lines, labels

    with plt.rc_context({'text.usetex': False}):
        try:
            monkeypatch.setattr(plot_manager, '_analysis_parameters', original)
            expected = render()
            shared = Mock(wraps=helper)
            monkeypatch.setattr(plot_manager, '_analysis_parameters', shared)
            actual = render()
            np.testing.assert_array_equal(actual[0], expected[0])
            assert actual[2] == expected[2]
            assert len(actual[1]) == len(expected[1])
            for first, second in zip(actual[1], expected[1], strict=True):
                np.testing.assert_array_equal(first[0], second[0])
                np.testing.assert_array_equal(first[1], second[1])
            shared.assert_called_once()
            assert shared.call_args.kwargs == {}
            assert shared.call_args.args[1:] == ('mC', normalize)
            assert plot_manager.analysis_dicts == original_data
        finally:
            plt.close('all')


@pytest.mark.parametrize('selection', ['All', [], ['second', 'missing', 'first', 'second'], None, 'first', ('first',)])
def test_select_analysis_dicts_preserves_original_selection(plot_manager, selection):
    first, second = {'value': 1}, {'value': 2}
    plot_manager.analysis_dicts = {'first': first, 'second': second}

    def original():
        if selection == 'All':
            analysis_list = list(plot_manager.analysis_dicts.values())
        elif isinstance(selection, list):
            analysis_list = [plot_manager.analysis_dicts[name] for name in selection
                             if name in plot_manager.analysis_dicts]
        return analysis_list

    if selection is None or selection == 'first' or selection == ('first',):
        with pytest.raises(UnboundLocalError) as expected:
            original()
        with pytest.raises(UnboundLocalError) as actual:
            plot_manager._select_analysis_dicts(selection)
        assert str(actual.value) == str(expected.value)
    else:
        expected = original()
        actual = plot_manager._select_analysis_dicts(selection)
        assert type(actual) is list and actual == expected
        assert all(left is right for left, right in zip(actual, expected, strict=True))


@pytest.mark.parametrize('selection', ['All', [], ['second', 'missing', 'first', 'second'], None, 'first', ('first',)])
def test_select_analysis_dicts_preserves_names_and_lookup_order(plot_manager, selection):
    events = []

    class TrackedDict(dict):
        def values(self):
            events.append('values')
            return super().values()

        def keys(self):
            events.append('keys')
            return super().keys()

        def __contains__(self, key):
            events.append(('contains', key))
            return super().__contains__(key)

        def __getitem__(self, key):
            events.append(('get', key))
            return super().__getitem__(key)

    plot_manager.analysis_dicts = TrackedDict(first={'value': 1}, second={'value': 2})

    def original():
        if selection == 'All':
            analysis_list = list(plot_manager.analysis_dicts.values())
            analysis_names = list(plot_manager.analysis_dicts.keys())
        elif isinstance(selection, list):
            analysis_list = [plot_manager.analysis_dicts[name] for name in selection
                             if name in plot_manager.analysis_dicts]
            analysis_names = [name for name in selection if name in plot_manager.analysis_dicts]
        else:
            return None
        return analysis_list, analysis_names

    expected = original()
    expected_events = events.copy()
    events.clear()
    actual = plot_manager._select_analysis_dicts(selection, include_names=True)
    assert actual == expected and events == expected_events
    if expected is not None:
        assert all(left is right for left, right in zip(actual[0], expected[0], strict=True))


def test_cache_time_series_uses_shared_selection_order(plot_manager, monkeypatch):
    from unittest.mock import Mock

    plot_manager.analysis_dicts = {
        'first': {'V100': {'mc': {}, 'n_captured': 1, 'times': [np.array([1., 2.])],
                           'metric': [np.array([3., 4.])]}},
        'second': {'V200': {'mc': {}, 'n_captured': 1, 'times': [np.array([5., 6.])],
                            'metric': [np.array([7., 8.])]}},
    }
    selection = ['second', 'missing', 'first', 'second']
    shared = Mock(wraps=plot_manager._select_analysis_dicts)
    monkeypatch.setattr(plot_manager, '_select_analysis_dicts', shared)
    plot_manager.cache_time_series('metric', analysis_key=selection, unit_change=[2., 3.])
    shared.assert_called_once_with(selection)
    expected = [([10., 12.], [21., 24.]), ([2., 4.], [9., 12.]), ([10., 12.], [21., 24.])]
    for index, (times, metrics) in enumerate(expected):
        actual = plot_manager.time_series_dicts['metric'][index]
        np.testing.assert_array_equal(actual[0], times)
        np.testing.assert_array_equal(actual[1], metrics)
    before = plot_manager.time_series_dicts
    with pytest.raises(UnboundLocalError):
        plot_manager.cache_time_series('metric', analysis_key=None)
    assert plot_manager.time_series_dicts is before


def test_exact_analysis_selection_branches_share_one_helper():
    import ast
    from pathlib import Path
    import captus.three_body_capture.plotting.plotting as plotting

    expected = {
        '_multiple_analysis_metric_wrt_v_twinaxis_impl', 'multiple_analysis_metric_wrt_x',
        'multiple_analysis_metric_wrt_x_twinaxis', 'multiple_analysis_metric_wrt_v_twinaxis_multipanel',
        'multiple_analysis_metric_array_wrt_v_twinaxis_multipanel',
        'multiple_analysis_metric_array_wrt_v_twinaxis_violin', 'multiple_analysis_metric_gaussian_kde_multipanel',
        'multiple_analysis_metric_timeseries_gaussian_kde_multipanel', 'multiple_analysis_time_series_2dhistogram',
        'multiple_analysis_time_series_2dhistogram_multipanel',
        'multiple_analysis_time_series_2dhistogram_multipanel_stacked', 'multiple_analysis_voxel_2dhistogram',
        'multiple_analysis_gaussian_kde', 'multiple_analysis_m_v_contour',
        'multiple_analysis_metric_array_wrt_m_twinaxis_violin',
        'multiple_analysis_metric_array_wrt_v_m_twinaxis_violin', 'cache_time_series',
        'multiple_analysis_metric_array_wrt_twinxaxis_linehist',
        'multiple_analysis_metric_array_wrt_twinxaxis_stephist', 'plot_kde',
    }
    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Plots')
    actual = {method.name for method in cls.body if isinstance(method, ast.FunctionDef)
              and any(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                      and node.func.attr == '_select_analysis_dicts' for node in ast.walk(method))}
    assert actual == expected


@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('normalize', [False, 'norm'])
@pytest.mark.parametrize('save', [False, True])
def test_twinaxis_plot_variants_preserve_identical_output(plot_manager, typeplotback, normalize, save, monkeypatch):
    import copy
    from pathlib import Path
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    plot_manager.analysis_dicts = {
        'first': {'V100': {'mc': {'v_inf': 100.}, 'n_captured': 1, 'mC': 1., 'norm': 2., 'left': 2., 'right': 6.},
                  'V200': {'mc': {'v_inf': 200.}, 'n_captured': 1, 'mC': 1., 'norm': 2., 'left': 4., 'right': 8.}},
        'second': {'V100': {'mc': {'v_inf': 100.}, 'n_captured': 1, 'mC': 2., 'norm': 4., 'left': 4., 'right': 8.},
                   'V200': {'mc': {'v_inf': 200.}, 'n_captured': 1, 'mC': 2., 'norm': 4., 'left': 8., 'right': 12.}},
    }
    original = copy.deepcopy(plot_manager.analysis_dicts)
    shared = Mock(wraps=plot_manager._analysis_parameters)
    monkeypatch.setattr(plot_manager, '_analysis_parameters', shared)
    results = []
    options = dict(metric_labels=[['Left'], ['Right']], analysis_zlabel=['mass', 'kg'],
                   scale=['linear', 'linear', 'linear'], normalize=normalize,
                   fig_size=(5, 3), save=save, typeplotback=typeplotback)
    with plt.rc_context({'text.usetex': False}):
        try:
            for name in ('multiple_analysis_metric_wrt_v_twinaxis', 'multiple_analysis_metric_wrt_v_twinaxis_errorband'):
                result = getattr(plot_manager, name)([['left'], ['right']], ['Left', 'Right'], **options)
                assert result is None
                figure = plt.gcf()
                canvas = FigureCanvasAgg(figure)
                canvas.draw()
                pixels = np.asarray(canvas.buffer_rgba()).copy()
                curves = [(line.get_xdata().copy(), line.get_ydata().copy())
                          for axis in figure.axes[:2] for line in axis.lines]
                paths = list(Path(plot_manager.plots_dir).glob('*.png'))
                if save:
                    print(f'Reading from {paths[0]}...')
                    saved = paths[0].read_bytes()
                else:
                    saved = None
                results.append((pixels, curves, saved))
                plt.close(figure)
            np.testing.assert_array_equal(results[0][0], results[1][0])
            assert shared.call_count == 2
            assert all(call.kwargs == {'analysis_zlabel': ['mass', 'kg'], 'convert_solar': True}
                       for call in shared.call_args_list)
            assert results[0][2] == results[1][2]
            assert len(results[0][1]) == len(results[1][1]) == 4
            for first, second in zip(results[0][1], results[1][1], strict=True):
                np.testing.assert_array_equal(first[0], second[0])
                np.testing.assert_array_equal(first[1], second[1])
            divisor = [2., 4.] if normalize else [1., 1.]
            expected_y = ([2. / divisor[0], 4. / divisor[0]], [4. / divisor[1], 8. / divisor[1]],
                          [6. / divisor[0], 8. / divisor[0]], [8. / divisor[1], 12. / divisor[1]])
            for (coordinates, values), expected in zip(results[0][1], expected_y, strict=True):
                np.testing.assert_array_equal(coordinates, [100., 200.])
                np.testing.assert_array_equal(values, expected)
            assert plot_manager.analysis_dicts == original
        finally:
            plt.close('all')


def test_twinaxis_plot_variants_preserve_signatures_and_forwarding(plot_manager, monkeypatch):
    import inspect
    from unittest.mock import Mock, sentinel

    names = ('multiple_analysis_metric_wrt_v_twinaxis', 'multiple_analysis_metric_wrt_v_twinaxis_errorband')
    methods = [getattr(plot_manager, name) for name in names]
    signatures = [inspect.signature(method) for method in methods]
    assert signatures[0] == signatures[1]
    assert signatures[0].parameters['typeplotback'].kind == inspect.Parameter.KEYWORD_ONLY
    assert [method.__name__ for method in methods] == list(names)
    assert methods[0].__wrapped__.__defaults__[1] is not methods[1].__wrapped__.__defaults__[1]
    shared = Mock(return_value=sentinel.result)
    monkeypatch.setattr(plot_manager, '_multiple_analysis_metric_wrt_v_twinaxis_impl', shared)
    arguments = ([['left'], ['right']], ['Left', 'Right'], [['L'], ['R']],
                 [[1], [2], [3]], ['first'], 'mass', ['M', 'kg'],
                 ['linear', 'linear', 'linear'], False, 'norm', [2, 3, 4], (5, 3), False)
    for method in methods:
        assert method(*arguments, typeplotback='white') is sentinel.result
        shared.assert_called_once_with(*arguments)
        shared.reset_mock()


@pytest.mark.parametrize('selection', ['class', 'call', 'scope'])
@pytest.mark.parametrize('typeplotback', ['white', 'dark'])
@pytest.mark.parametrize('save', [False, True])
def test_three_body_plot_preserves_data_and_scopes_theme(plot_manager, selection, typeplotback, save):
    import copy
    from pathlib import Path
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from PIL import Image
    from tdpy.plotting import plot_background_colors, plot_style

    original_data = copy.deepcopy(plot_manager.analysis_dicts)
    plot_manager.typeplotback = typeplotback if selection == 'class' else None
    options = {'typeplotback': typeplotback} if selection == 'call' else {}
    outer_theme = typeplotback if selection == 'scope' else ('dark' if typeplotback == 'white' else 'white')
    with plot_style(outer_theme):
        plt.rcParams['text.usetex'] = False
        original_settings = dict(plt.rcParams)
        figure = plot_manager.plot_metric_wrt_v(
            ['metric'], 'Metric', 'test', metric_labels=['Data'], fig_size=(5, 3), save=save, **options,
        )
        try:
            FigureCanvasAgg(figure).draw()
            background, foreground = plot_background_colors(typeplotback)
            axis = figure.axes[0]
            assert figure.get_facecolor() == to_rgba(background)
            np.testing.assert_array_equal(figure.get_size_inches(), [5, 3])
            assert axis.get_facecolor() == to_rgba(background)
            assert axis.xaxis.label.get_color() == foreground
            np.testing.assert_array_equal(axis.lines[0].get_xdata(), [100, 200])
            np.testing.assert_array_equal(axis.lines[0].get_ydata(), [1, 2])
            assert dict(plt.rcParams) == original_settings
            assert plot_manager.analysis_dicts == original_data
            if save:
                path = Path(plot_manager.plots_dir) / 'test_metric_vs_v.png'
                with Image.open(path) as image:
                    expected = tuple(int(channel * 255) for channel in to_rgba(background)[:3])
                    assert image.convert('RGB').getpixel((0, 0)) == expected
        finally:
            plt.close(figure)


def test_every_three_body_plot_method_has_theme_support():
    import inspect
    from captus.three_body_capture.plotting import Plots

    methods = [method for _, method in inspect.getmembers(Plots, inspect.isfunction)
               if hasattr(method, '__wrapped__')]
    assert len(methods) == 28
    for method in methods:
        parameter = inspect.signature(method).parameters['typeplotback']
        assert parameter.kind == inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is None


def test_three_body_plot_theme_restores_settings_after_error(plot_manager):
    import matplotlib.pyplot as plt
    from tdpy.plotting import plot_background_colors, plot_style

    with plot_style('white'):
        original = dict(plt.rcParams)
        with pytest.raises(TypeError):
            plot_manager.plot_metric_wrt_v(None, 'Metric', 'test', typeplotback='dark')
        assert dict(plt.rcParams) == original
        assert plot_background_colors() == ('white', 'black')
    plt.close('all')


def test_three_body_bokeh_plot_uses_pipeline_values_and_writes_html(plot_manager, tmp_path, monkeypatch):
    from tdpy import plotting as tdpy_plotting

    pytest.importorskip('bokeh')
    original_data = plot_manager.analysis_dicts.copy()
    output_path = tmp_path / 'metric_vs_velocity.html'
    captured = {}
    save_bokeh_html = tdpy_plotting.save_bokeh_html

    def capture_figure(figure, path, **kwargs):
        captured['sources'] = [
            renderer.data_source.data
            for renderer in figure.renderers
            if hasattr(renderer, 'data_source')
        ]
        return save_bokeh_html(figure, path, **kwargs)

    monkeypatch.setattr(tdpy_plotting, 'save_bokeh_html', capture_figure)

    result = plot_manager.plot_metric_wrt_v_bokeh(
        ['metric'],
        'Metric',
        'test',
        metric_labels=['Measured metric'],
        output_path=output_path,
    )

    assert result == output_path
    html = output_path.read_text(encoding='utf-8')
    assert 'Bokeh' in html
    assert 'Measured metric' in html
    assert str(tmp_path) not in html
    assert '/Users/' not in html
    np.testing.assert_array_equal(captured['sources'][0]['velocity_kms'], [100, 200])
    np.testing.assert_array_equal(captured['sources'][0]['metric'], [1, 2])
    assert plot_manager.analysis_dicts == original_data


def test_step_histogram_normalizes_counts_by_requested_factor(plot_manager):
    import matplotlib.pyplot as plt
    from astropy import constants as const

    plot_manager.analysis_dicts = {'sample': {
        'mC': const.M_sun.value,
        'V100': {
            'mc': {'v_inf': 100000.0},
            'n_captured': 1,
            'bottom': np.array([1.0, 1.5, 2.5, 3.0]),
            'top': np.array([1.0, 1.5, 2.5, 3.0]),
        },
    }}

    plot_manager.multiple_analysis_metric_array_wrt_twinxaxis_stephist(
        [['bottom'], ['top']], ['Bottom', 'Top'],
        bins=[2, 2], bin_scale=['linear', 'linear'],
        metric_scale=['linear', 'linear'],
        metric_range=[(0.0, 4.0), (0.0, 4.0)],
        normalization=2.0, save=False,
    )
    figure = plt.gcf()
    try:
        assert sum(patch.get_height() for patch in figure.axes[0].patches) == pytest.approx(2.0)
        assert sum(patch.get_height() for patch in figure.axes[1].patches) == pytest.approx(2.0)
    finally:
        plt.close(figure)


@pytest.mark.parametrize('selection', [None, 'missing', ('sample',)])
def test_step_histogram_preserves_invalid_selection_validation_order(plot_manager, selection):
    with pytest.raises(ValueError, match='normalization must be finite and positive'):
        plot_manager.multiple_analysis_metric_array_wrt_twinxaxis_stephist(
            [['bottom'], []], ['Bottom', 'Top'], analysis_key=selection, normalization=0, save=False)
    with pytest.raises(UnboundLocalError, match='analysis_list'):
        plot_manager.multiple_analysis_metric_array_wrt_twinxaxis_stephist(
            [['bottom'], []], ['Bottom', 'Top'], analysis_key=selection, normalization=1, save=False)


@pytest.mark.parametrize('kind', ['linehist', 'stephist', 'kde'])
@pytest.mark.parametrize('selection', ['All', ['sample', 'missing'], ['sample', 'missing', 'other']])
def test_named_analysis_plots_match_original_selection(plot_manager, monkeypatch, kind, selection):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    plot_manager.analysis_dicts = {
        'sample': {'mC': 1.e29, 'V100': {'mc': {'v_inf': 100000.}, 'n_captured': 1,
                   'bottom': np.array([1., 1.5, 2.5, 3., 3.5]),
                   'top': np.array([1.5, 2.8, 1.9, 3.3, 2.2])}},
        'other': {'mC': .5e29, 'V100': {'mc': {'v_inf': 100000.}, 'n_captured': 1,
                  'bottom': np.array([.5, 1.2, 2.2, 2.8, 3.4]),
                  'top': np.array([1.2, 2.4, 1.6, 3.1, 2.])}},
    }
    original_values = {name: {key: value.copy() for key, value in analysis['V100'].items()
                              if isinstance(value, np.ndarray)}
                       for name, analysis in plot_manager.analysis_dicts.items()}
    helper = plot_manager._select_analysis_dicts
    sorting_helper = plot_manager._sorted_analysis_values

    def original(key, *, include_names=False):
        assert include_names
        if key == 'All':
            analysis_list = list(plot_manager.analysis_dicts.values())
            analysis_names = list(plot_manager.analysis_dicts.keys())
        elif isinstance(key, list):
            analysis_list = [plot_manager.analysis_dicts[name] for name in key if name in plot_manager.analysis_dicts]
            analysis_names = [name for name in key if name in plot_manager.analysis_dicts]
        else:
            return None
        return analysis_list, analysis_names

    def original_sort(analyses, zkey):
        values = []
        for analysis in analyses:
            values.append(plot_manager._get_metric_from_sources(analysis, None, zkey))
        indices = np.argsort(values)
        return indices, [values[index] for index in indices], [analyses[index] for index in indices]

    def render():
        if kind == 'kde':
            figure, axis = plt.subplots()
            plot_manager.plot_kde([['bottom', 'top']], ['Bottom', 'Top'], analysis_key=selection,
                                  metric_masks=None, fill=[False, False, False], save=False, ax=axis)
        else:
            method = getattr(plot_manager, f'multiple_analysis_metric_array_wrt_twinxaxis_{kind}')
            method([['bottom'], ['top']], ['Bottom', 'Top'], analysis_key=selection,
                   bins=[2, 2], bin_scale=['linear', 'linear'], metric_scale=['linear', 'linear'],
                   metric_range=[(0., 4.), (0., 4.)], save=False)
            figure = plt.gcf()
        canvas = FigureCanvasAgg(figure)
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba()).copy()
        plt.close(figure)
        return pixels

    with plt.rc_context({'text.usetex': False}):
        try:
            monkeypatch.setattr(plot_manager, '_select_analysis_dicts', original)
            monkeypatch.setattr(plot_manager, '_sorted_analysis_values', original_sort)
            expected = render()
            shared = Mock(wraps=helper)
            sorting = Mock(wraps=sorting_helper)
            monkeypatch.setattr(plot_manager, '_select_analysis_dicts', shared)
            monkeypatch.setattr(plot_manager, '_sorted_analysis_values', sorting)
            actual = render()
            np.testing.assert_array_equal(actual, expected)
            shared.assert_called_once_with(selection, include_names=True)
            sorting.assert_called_once()
            assert sorting.call_args.args[1] == 'mC'
            assert np.any(actual[:, :, :3] != actual[0, 0, :3])
            for name, values in original_values.items():
                for key, original_value in values.items():
                    np.testing.assert_array_equal(plot_manager.analysis_dicts[name]['V100'][key], original_value)
        finally:
            plt.close('all')


def test_kde_plot_accepts_optional_masks_as_none(plot_manager, monkeypatch):
    import matplotlib.pyplot as plt

    plt.rcParams['text.usetex'] = False
    monkeypatch.setattr(plt.Figure, 'tight_layout', lambda *args, **kwargs: None)
    plot_manager.analysis_dicts = {'sample': {
        'mC': 1.0,
        'V100': {
            'mc': {'v_inf': 100000.0},
            'n_captured': 1,
            'semi_major_axis': np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            'eccentricity': np.array([0.1, 0.4, 0.2, 0.7, 0.5]),
        },
    }}

    figure, axis = plt.subplots()
    try:
        plot_manager.plot_kde(
            [['semi_major_axis', 'eccentricity']], ['a [AU]', 'e'],
            analysis_key=['sample'], metric_masks=None, fill=[False],
            save=False, ax=axis,
        )
        assert axis.collections
    finally:
        plt.close(figure)


def test_mass_axis_violin_shows_metric_labels_without_right_data(plot_manager, monkeypatch):
    from unittest.mock import Mock
    import matplotlib.pyplot as plt
    from astropy import constants as const

    shared = Mock(wraps=plot_manager._analysis_parameters)
    monkeypatch.setattr(plot_manager, '_analysis_parameters', shared)
    plot_manager.analysis_dicts = {'sample': {
        'mC': const.M_sun.value,
        'V100': {
            'mc': {'v_inf': 100000.0},
            'n_captured': 1,
            'left_metric': np.array([1.0, 2.0, 3.0, 4.0]),
        },
    }}
    figure = plot_manager.multiple_analysis_metric_array_wrt_m_twinaxis_violin(
        [['left_metric'], ['missing_metric']], ['Left', 'Right'],
        metric_labels=[['Left samples'], ['Right samples']],
        scale=['linear', 'linear'], save=False,
    )
    shared.assert_called_once()
    assert shared.call_args.args[1:] == ('mC', False)
    assert shared.call_args.kwargs == {'by_velocity': False}
    if figure is None:
        figure = plt.gcf()
    try:
        assert figure.axes[0].get_legend().get_texts()[0].get_text() == 'Left samples'
        assert figure.axes[1].get_legend().get_texts()[0].get_text() == 'Right samples'
    finally:
        plt.close(figure)


def test_resolve_mask_accepts_explicit_array_masks(plot_manager):
    from types import SimpleNamespace

    mask = np.array([True, False, True])
    analysis = SimpleNamespace(_rebound_entries=lambda velocity_key: [1, 2, 3])

    np.testing.assert_array_equal(plot_manager.resolve_mask(analysis, mask, 'V100'), mask)


@pytest.mark.parametrize('dtype', [np.float32, np.float64, np.int64])
def test_plot_linear_bin_assignments_preserve_original_arithmetic(dtype):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.numerics import bin_centers_from_edges

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    targets = {'midpoints', 'x_centers', 'y_centers', 'bottom_bin_centers', 'top_bin_centers'}
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                   and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                   and node.targets[0].id in targets and isinstance(node.value, ast.Call)
                   and isinstance(node.value.func, ast.Name) and node.value.func.id == 'bin_centers_from_edges'
                   and not node.value.keywords]
    assert len(assignments) == 7
    edges = np.array([0, 1, 3, 10], dtype=dtype)
    original = edges.copy()
    shared = Mock(wraps=bin_centers_from_edges)
    namespace = {'unique_voxels': edges, 'xedges': edges, 'yedges': edges,
                 'bottom_bins': edges, 'top_bins': edges, 'bin_centers_from_edges': shared}
    expected = (edges[:-1] + edges[1:]) / 2
    for assignment in assignments:
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(source), 'exec'), namespace)
        actual = namespace[assignment.targets[0].id]
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(edges, original)
    assert shared.call_count == len(assignments)


def test_plot_bin_centers_use_tdpy():
    import subprocess
    import sys

    code = '''
import numpy as np
import tdpy.numerics
import tdpy.util
assert callable(tdpy.numerics.bin_centers_from_edges)
import captus.three_body_capture.plotting.plotting as plotting
edges = np.array([0., .1, .3], dtype=np.float32)
expected = (edges[:-1] + edges[1:]) / 2
actual = plotting.bin_centers_from_edges(edges)
np.testing.assert_array_equal(actual, expected)
assert actual.dtype == expected.dtype
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_plot_log_bin_centers_remain_geometric(dtype):
    import ast
    from pathlib import Path
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.numerics import bin_centers_from_edges

    source = Path(plotting.__file__)
    print(f'Reading from {source}...')
    tree = ast.parse(source.read_text(), filename=str(source))
    tests = {"scale[row_idx][axis_idx][0] == 'log'", "scale[row_idx][axis_idx][1] == 'log'"}
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If) and ast.unparse(node.test) in tests
                and any(isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
                        and item.targets[0].id in {'x_centers', 'y_centers'} for item in node.body)]
    assert len(branches) == 4
    edges = np.array([1., 3., 10., 50.], dtype=dtype)
    original = edges.copy()
    shared = Mock(wraps=bin_centers_from_edges)
    namespace = {'np': np, 'scale': [[['log', 'log']]], 'row_idx': 0, 'axis_idx': 0,
                 'xedges': edges, 'yedges': edges, 'bin_centers_from_edges': shared}
    for branch in branches:
        exec(compile(ast.Module(body=[branch], type_ignores=[]), str(source), 'exec'), namespace)
        name = branch.body[0].targets[0].id
        np.testing.assert_array_equal(namespace[name], np.sqrt(edges[:-1] * edges[1:]))
        assert namespace[name].dtype == edges.dtype
    np.testing.assert_array_equal(edges, original)
    assert shared.call_count == len(branches)
    assert all(call.args[0] is edges and call.kwargs == {'geometric': True}
               for call in shared.call_args_list)


def test_multiple_analysis_contour_plot_uses_declared_metrics(plot_manager, monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from unittest.mock import Mock
    import captus.three_body_capture.plotting.plotting as plotting
    from tdpy.numerics import bin_centers_from_edges

    assert plotting.bin_centers_from_edges is bin_centers_from_edges
    shared = Mock(wraps=bin_centers_from_edges)
    monkeypatch.setattr(plotting, 'bin_centers_from_edges', shared)
    original_contourf = Axes.contourf
    captured = []

    def capture(axis, *args, **kwargs):
        captured.append(args[:3])
        return original_contourf(axis, *args, **kwargs)

    monkeypatch.setattr(Axes, 'contourf', capture)

    plot_manager.analysis_dicts = {'sample': {
        'V100': {
            'mc': {'v_inf': 100000.0},
            'n_captured': 1,
            'semi_major_axes': np.array([1.0, 2.0, 3.0, 4.0]),
            'eccentricities': np.array([0.1, 0.3, 0.5, 0.7]),
        },
    }}
    figure = plot_manager.multiple_analysis_contour_plot(
        x_metric='semi_major_axes', y_metric='eccentricities',
        x_bins=4, y_bins=4, save=False,
    )
    try:
        assert figure.axes[0].collections
        assert figure.axes[0].get_legend().get_texts()[0].get_text() == 'sample'
        counts, x_edges, y_edges = np.histogram2d([1., 2., 3., 4.], [.1, .3, .5, .7], bins=[4, 4])
        assert shared.call_count == 2
        assert len(captured) == 1
        np.testing.assert_array_equal(captured[0][0], (x_edges[:-1] + x_edges[1:]) / 2)
        np.testing.assert_array_equal(captured[0][1], (y_edges[:-1] + y_edges[1:]) / 2)
        np.testing.assert_array_equal(captured[0][2], counts.T)
    finally:
        plt.close(figure)


def test_cache_time_series_handles_empty_velocity_bins(plot_manager):
    plot_manager.analysis_dicts = {'sample': {
        'V100': {'mc': None},
    }}

    plot_manager.cache_time_series('metric')

    assert plot_manager.time_series_dicts == {'metric': {}}