"""LatLonFilter.compute_spectra_*_many (plan step S4b, 16.10.): per snapshot
bit for bit compute_spectra_scalar / compute_spectra_velocity with
batch_mode='loop' (including the warm start from one k to the next), close
to it with 'vmap'; data (..., nx, ny), mask as (nx, ny), info, NaN."""
import numpy as np
import pytest

from implicit_filter.utils.utils import filter_stages, get_gamma
# 45 x 40 lat-lon test grid (pytest puts test/ on sys.path).
from test_batch_latlon import build_filter

# On this grid k = 2, 4 filter almost nothing, for every n (the filter scale
# is below the grid spacing; diag_latlon_order.py, job 24384272, 16.10.);
# k = 0.03 / 0.06 should filter noticeably (estimated from the k^-4 scaling
# seen there; the guard in test_scalar_many checks it).
K = [0.03, 0.06]


def close(a, b):
    """vmap vs loop: equal to 1e-8 relative, or to 1e-10 of the snapshot's
    total variance (column 0) for spectral values near zero."""
    tol = 1e-8 * np.abs(b) + 1e-10 * np.abs(b[..., :1])
    assert (np.abs(a - b) <= tol).all(), np.max(np.abs(a - b) / np.abs(b[..., :1]))


def grid_mask(f):
    m = np.zeros((f._nx, f._ny), dtype=bool)
    m[:3, :] = True
    return m


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
@pytest.mark.parametrize("n", [2, 4])     # n = 2: single stage, warm start active
def test_scalar_many(precond, n):
    f = build_filter()
    f.set_preconditioner(precond)
    data = np.random.default_rng(40).normal(size=(2, 2, f._nx, f._ny))
    m = grid_mask(f)
    loop = f.compute_spectra_scalar_many(n, K, data, mask=m)
    assert loop.shape == (2, 2, len(K) + 1)
    ref = np.stack([f.compute_spectra_scalar(n, K, d, mask=m.ravel())
                    for d in data.reshape(4, f._nx, f._ny)])
    np.testing.assert_array_equal(loop.reshape(4, -1), ref)
    # Guard: the test only means something if the filter acts at these k.
    assert (loop[..., 1:] > 1e-3 * loop[..., :1]).all(), loop
    vmap = f.compute_spectra_scalar_many(n, K, data, mask=m, batch_mode="vmap")
    close(vmap, loop)


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
def test_velocity_many(precond):
    f = build_filter()
    f.set_preconditioner(precond)
    rng = np.random.default_rng(41)
    ux, vy = rng.normal(size=(2, 3, f._nx, f._ny))
    loop = f.compute_spectra_velocity_many(2, K, ux, vy)
    ref = np.stack([f.compute_spectra_velocity(2, K, ux[t], vy[t]) for t in range(3)])
    np.testing.assert_array_equal(loop, ref)
    vmap = f.compute_spectra_velocity_many(2, K, ux, vy, batch_mode="vmap")
    close(vmap, loop)


def test_info_and_nan():
    f = build_filter()
    data = np.random.default_rng(42).normal(size=(3, f._nx, f._ny))
    data[1, 2, 2] = np.nan
    with pytest.warns(RuntimeWarning):
        spec, info = f.compute_spectra_scalar_many(4, K, data, on_fail="nan",
                                                   return_info=True)
    S = len(filter_stages(4, get_gamma(True, None)))
    assert info["rel"].shape == (3, len(K), S) and info["failed"].shape == (3, len(K))
    assert info["failed"][1].all() and not info["failed"][[0, 2]].any()
    assert np.isnan(spec[1, 1:]).all()
    ref = np.stack([f.compute_spectra_scalar(4, K, data[t]) for t in (0, 2)])
    np.testing.assert_array_equal(spec[[0, 2]], ref)


def test_rejects_single_snapshot():
    f = build_filter()
    with pytest.raises(ValueError, match="leading axis"):
        f.compute_spectra_scalar_many(2, K, np.zeros((f._nx, f._ny)))
    with pytest.raises(ValueError):
        f.compute_spectra_velocity_many(2, K, np.zeros((2, f._nx, f._ny)),
                                        np.zeros((3, f._nx, f._ny)))


def test_vcycle_above():
    """n = 4 (several stages: no warm start, so the wavenumbers are
    independent). Scales 2 pi / k: 209 (k = 0.03) and 105 (k = 0.06); with
    vcycle_above = 150 the first column must be the V-cycle result and the
    second the Jacobi result, bit for bit, and the entry preconditioner is
    restored."""
    f = build_filter()
    data = np.random.default_rng(43).normal(size=(2, f._nx, f._ny))
    f.set_preconditioner("vcycle")
    vc = f.compute_spectra_scalar_many(4, K, data)
    f.set_preconditioner("jacobi")
    jac = f.compute_spectra_scalar_many(4, K, data)
    mixed = f.compute_spectra_scalar_many(4, K, data, vcycle_above=150.0)
    assert f.get_preconditioner() == "jacobi"
    np.testing.assert_array_equal(mixed[:, 0], jac[:, 0])
    np.testing.assert_array_equal(mixed[:, 1], vc[:, 1])
    np.testing.assert_array_equal(mixed[:, 2], jac[:, 2])
    mixed_uv = f.compute_spectra_velocity_many(4, K, data, data[::-1], vcycle_above=150.0)
    assert f.get_preconditioner() == "jacobi" and mixed_uv.shape == (2, len(K) + 1)
