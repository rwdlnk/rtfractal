"""The Cao (1992) legacy emulation behaves as its Fortran does on known geometry."""
import numpy as np

from rtfractal.boxcount import cao1992


def test_rungs_are_cao_odd_counts():
    n = cao1992.rungs()
    assert len(n) == 50 and n[0] == 41 and n[-1] == 151
    assert np.all(n % 2 == 1) and np.all(np.diff(n) >= 0)


def test_horizontal_line_is_one():
    xs = np.linspace(0.0, 0.999, 400)
    segs = np.column_stack([xs[:-1], np.full(399, 0.5), xs[1:], np.full(399, 0.5)])
    r = cao1992.count(segs)
    np.testing.assert_array_equal(r['boxes'], r['n'])
    D, corr = cao1992.dimension(r['n'], r['boxes'])
    assert abs(D - 1.0) < 1e-12 and corr > 0.999


def test_tilted_line_near_one():
    xs = np.linspace(0.01, 0.99, 300)
    ys = 0.2 + 0.5 * xs
    segs = np.column_stack([xs[:-1], ys[:-1], xs[1:], ys[1:]])
    D, _ = cao1992.dimension(**{k: v for k, v in cao1992.count(segs).items() if k in ('n', 'boxes')})
    assert abs(D - 1.0) < 0.03


def test_space_filling_zigzag_near_two():
    # a zigzag sweeping the unit square at a pitch below the smallest box
    ys = np.linspace(0.001, 0.999, 800)
    xs = np.where(np.arange(800) % 2 == 0, 0.001, 0.999)
    segs = np.column_stack([xs[:-1], ys[:-1], xs[1:], ys[1:]])
    r = cao1992.count(segs)
    D, _ = cao1992.dimension(r['n'], r['boxes'])
    assert D > 1.95


def test_downward_vertical_in_one_column_is_skipped():
    # Fortran 77 zero-trip DO loop: start row above end row counts nothing
    up = cao1992.count([[0.5, 0.2, 0.5, 0.8]])
    down = cao1992.count([[0.5, 0.8, 0.5, 0.2]])
    assert np.all(up['boxes'] > 0)
    assert np.all(down['boxes'] == 0) and down['skipped_down_verticals'] == 50


def test_area_flat_interface_is_one():
    nx = ny = 60
    x = np.linspace(0, 1, nx + 1); y = np.linspace(0, 1, ny + 1)
    yc = 0.5 * (y[:-1] + y[1:])
    f = np.tile(np.clip((0.5 - yc) / (y[1] - y[0]) + 0.5, 0, 1), (nx, 1))   # sharp, F=1 below y = 0.5
    segs = cao1992.area_segments(f, x, y)
    assert len(segs) > 0
    assert np.allclose(segs[:, [1, 3]], 0.5, atol=1.0 / ny)


def test_zero_trip_off_counts_downward_vertical():
    up = cao1992.count([[0.5, 0.2, 0.5, 0.8]])
    down = cao1992.count([[0.5, 0.8, 0.5, 0.2]], zero_trip=False)
    np.testing.assert_array_equal(up['boxes'], down['boxes'])
