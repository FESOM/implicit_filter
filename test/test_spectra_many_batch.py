"""compute_spectra_*_many with the batched compute() (plan step S4a, 16.10.).

Reference: Simon's former per-snapshot loops (copied below from
higher_order_batch @ 24a2c94, without vcycle_above, which is unchanged).
batch_mode='loop' must give the same spectra bit for bit; 'vmap' agrees to
rounding (filtered fields within 1e-10 relative, see test_batch_vmap.py).
"""
import numpy as np
import pytest

from implicit_filter import TriangularFilter
from implicit_filter.utils._auxiliary import make_tri
from implicit_filter.utils.utils import filter_stages, get_gamma
# Same 21x21 test mesh as the spectra-many tests (pytest puts test/ on sys.path).
from test_spectra_many import build_filter

K = [2.0, 4.0]


def _weights(filt, N, mask, on):
    is_elem = filt._resolve_target(N, on)
    area = np.array(filt._elem_area) if is_elem else np.array(filt._area)
    mask = np.zeros(N, dtype=bool) if mask is None else mask
    return is_elem, mask, area[~mask], np.sum(area[~mask])


def old_scalar_many(filt, n, k, data, mask=None, on=None, highpass=True, demean=False):
    nt, N = data.shape
    is_elem, mask, sel, asum = _weights(filt, N, mask, on)
    work = data.astype(np.float64, copy=True)
    if demean:
        for t in range(nt):
            work[t][~mask] -= np.sum(sel * work[t][~mask]) / asum
    spectra = np.zeros((nt, len(k) + 1))
    for t in range(nt):
        spectra[t, 0] = np.sum(sel * (np.square(work[t]))[~mask]) / asum
    for i in range(len(k)):
        for t in range(nt):
            ttu = filt.compute(n, k[i], work[t], on="elements" if is_elem else "nodes",
                               highpass=highpass)
            if highpass:
                ttu -= work[t]
            ttu[mask] = 0.0
            spectra[t, i + 1] = np.sum(sel * (np.square(ttu))[~mask]) / asum
    return spectra


def old_velocity_many(filt, n, k, ux, vy, mask=None, on=None, highpass=True):
    nt, N = ux.shape
    is_elem, mask, sel, asum = _weights(filt, N, mask, on)
    uw, vw = ux.astype(np.float64, copy=True), vy.astype(np.float64, copy=True)
    spectra = np.zeros((nt, len(k) + 1))
    for t in range(nt):
        spectra[t, 0] = np.sum(sel * (np.square(uw[t]) + np.square(vw[t]))[~mask]) / asum
    for i in range(len(k)):
        for t in range(nt):
            ttu, ttv = filt.compute_velocity(n, k[i], uw[t], vw[t],
                                             on="elements" if is_elem else "nodes",
                                             highpass=highpass)
            if highpass:
                ttu -= uw[t]
                ttv -= vw[t]
            ttu[mask] = 0.0
            ttv[mask] = 0.0
            spectra[t, i + 1] = np.sum(sel * (np.square(ttu) + np.square(ttv))[~mask]) / asum
    return spectra


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
@pytest.mark.parametrize("demean", [False, True])
def test_scalar_loop_bitwise_and_vmap_close(precond, demean):
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    data = np.random.default_rng(30).normal(size=(2, 3, n2d)) + 4.0
    mask = np.zeros(n2d, dtype=bool)
    mask[:20] = True
    ref = old_scalar_many(filt, 4, K, data.reshape(6, n2d), mask=mask, demean=demean)
    loop = filt.compute_spectra_scalar_many(4, K, data, mask=mask, demean=demean)
    assert loop.shape == (2, 3, len(K) + 1)
    np.testing.assert_array_equal(loop.reshape(6, -1), ref)
    vmap = filt.compute_spectra_scalar_many(4, K, data, mask=mask, demean=demean,
                                            batch_mode="vmap", chunk_size=4)
    np.testing.assert_allclose(vmap, loop, rtol=1e-8, atol=0)


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
def test_velocity_loop_bitwise_and_vmap_close(precond):
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    rng = np.random.default_rng(31)
    ux, vy = rng.normal(size=(3, n2d)), rng.normal(size=(3, n2d))
    ref = old_velocity_many(filt, 4, K, ux, vy)
    loop = filt.compute_spectra_velocity_many(4, K, ux, vy)
    np.testing.assert_array_equal(loop, ref)
    vmap = filt.compute_spectra_velocity_many(4, K, ux, vy, batch_mode="vmap")
    np.testing.assert_allclose(vmap, loop, rtol=1e-8, atol=0)


def test_info_shapes():
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(32).normal(size=(2, 3, n2d))
    S = len(filter_stages(4, get_gamma(True, None)))
    _, info = filt.compute_spectra_scalar_many(4, K, data, return_info=True)
    assert info["rel"].shape == (2, 3, len(K), S) and info["failed"].shape == (2, 3, len(K))
    _, info = filt.compute_spectra_velocity_many(4, K, data[0], data[1], return_info=True)
    assert info["rel"].shape == (3, len(K), 2, S) and info["failed"].shape == (3, len(K), 2)


@pytest.mark.parametrize("mode", ["loop", "vmap"])
def test_nan_snapshot(mode):
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(33).normal(size=(3, n2d))
    data[1, 3] = np.nan
    with pytest.warns(RuntimeWarning):
        spec, info = filt.compute_spectra_scalar_many(2, K, data, on_fail="nan",
                                                      batch_mode=mode, return_info=True)
    assert np.isnan(spec[1, 1:]).all() and info["failed"][1].all()
    good = old_scalar_many(filt, 2, K, data[[0, 2]])
    np.testing.assert_allclose(spec[[0, 2]], good, rtol=1e-8, atol=0)


def test_full_metric_keeps_the_loop():
    # Same grid as test_spectra_many.build_filter, but full=True (coupled
    # u-v system on nodes).
    xx = np.arange(0, 21, dtype=float)
    nx = len(xx)
    nodnum = np.reshape(np.arange(nx * nx), [nx, nx]).T
    xcoord = np.zeros((nx, nx))
    ycoord = xcoord.copy()
    for i in range(nx):
        ycoord[i, :] = xx
        xcoord[:, i] = xx
    tri = make_tri(nodnum, nx, nx)
    filt = TriangularFilter()
    filt.prepare(nx * nx, len(tri), tri, xcoord.flatten(), ycoord.flatten(),
                 meshtype='m', cartesian=True, full=True)
    rng = np.random.default_rng(34)
    ux, vy = rng.normal(size=(2, nx * nx)), rng.normal(size=(2, nx * nx))
    np.testing.assert_array_equal(filt.compute_spectra_velocity_many(1, K, ux, vy),
                                  old_velocity_many(filt, 1, K, ux, vy))
    with pytest.raises(ValueError, match="full metric"):
        filt.compute_spectra_velocity_many(1, K, ux, vy, batch_mode="vmap")


def test_rejects_1d_and_bad_args():
    filt, n2d, _ = build_filter()
    with pytest.raises(ValueError, match="2-D"):
        filt.compute_spectra_scalar_many(2, K, np.zeros(n2d))
    with pytest.raises(ValueError):
        filt.compute_spectra_scalar_many(2, K, np.zeros((2, n2d)), batch_mode="pmap")
