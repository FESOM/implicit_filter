"""Batched compute() (plan step S3.1a, 16.10.): any leading axes, field by
field through the single-field path, on_fail='raise' | 'nan'."""
import warnings

import numpy as np
import pytest

from implicit_filter.utils.utils import SolverNotConvergedError
# Same 21x21 test mesh as the spectra-many tests (pytest puts test/ on sys.path).
from test_spectra_many import build_filter


def per_field(filt, n, k, data, x0=None, **kw):
    """Reference: compute() on every single field, in the batch's shape."""
    flat = data.reshape(-1, data.shape[-1])
    x0f = None if x0 is None else x0.reshape(flat.shape)
    out = [filt.compute(n, k, flat[t], x0=None if x0f is None else x0f[t], **kw)
           for t in range(flat.shape[0])]
    return np.stack(out).reshape(data.shape)


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("lead", [(3,), (2, 2)])
def test_batch_equals_single_fields(precond, n, lead):
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    data = np.random.default_rng(0).normal(size=lead + (n2d,))
    # k = 2: S / k**2 is O(1) on this unit grid, so the stages need real
    # CG work (with k = 8 the operator is close to the identity).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = filt.compute(n, 2.0, data)
    assert not [w for w in caught if "batch" in str(w.message).lower()]
    assert out.shape == data.shape
    np.testing.assert_array_equal(out, per_field(filt, n, 2.0, data))


def test_batch_with_x0_and_k_array():
    filt, n2d, _ = build_filter()
    rng = np.random.default_rng(1)
    data = rng.normal(size=(3, n2d))
    x0 = 0.9 * data                       # warm start: single-stage n = 2
    k = rng.uniform(5.0, 10.0, size=n2d)  # one scale per node, shared by the batch
    np.testing.assert_array_equal(filt.compute(2, k, data, x0=x0),
                                  per_field(filt, 2, k, data, x0=x0))


def test_float32_batch_keeps_dtype():
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(2).normal(size=(2, n2d)).astype(np.float32)
    out = filt.compute(2, 8.0, data)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, per_field(filt, 2, 8.0, data))


def test_nan_lane_raises_before_solving():
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(3).normal(size=(4, n2d))
    data[2, 5] = np.nan
    with pytest.raises(SolverNotConvergedError, match=r"lanes \[2\]"):
        filt.compute(2, 8.0, data)


def test_nan_lane_on_fail_nan():
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(4).normal(size=(2, 2, n2d))
    data[1, 0, 7] = np.inf                # flat lane 2
    with pytest.warns(RuntimeWarning, match=r"lanes \[2\]"):
        out = filt.compute(2, 8.0, data, on_fail="nan")
    assert np.isnan(out[1, 0]).all()
    good = [(0, 0), (0, 1), (1, 1)]
    for i, j in good:
        np.testing.assert_array_equal(out[i, j], filt.compute(2, 8.0, data[i, j]))


def test_unconverged_lane():
    """maxiter = 1 cannot solve a random field at k = 0.3 (S / k**2 ~ 10 S,
    badly conditioned); a zero field is accepted at once (right-hand side 0).
    Raise names the lane; 'nan' keeps the other lane."""
    filt, n2d, _ = build_filter()
    data = np.zeros((2, n2d))
    data[1] = np.random.default_rng(5).normal(size=n2d)
    k = 0.3
    with pytest.raises(SolverNotConvergedError, match="batch lane 1 of 2"):
        filt._compute_batch_loop(2, k, data, maxiter=1, on_fail="raise")
    with pytest.warns(RuntimeWarning, match=r"lanes \[1\]"):
        out = filt._compute_batch_loop(2, k, data, maxiter=1, on_fail="nan")
    assert np.isnan(out[1]).all()
    np.testing.assert_array_equal(out[0], filt._compute(2, k, data[0], maxiter=1))


@pytest.mark.parametrize("bad", ["x0", "k", "on_fail", "scalar"])
def test_shape_and_argument_errors(bad):
    filt, n2d, _ = build_filter()
    data = np.zeros((3, n2d))
    with pytest.raises(ValueError):
        if bad == "x0":
            filt.compute(2, 8.0, data, x0=np.zeros((2, n2d)))
        elif bad == "k":
            filt.compute(2, np.full((3, n2d), 8.0), data)
        elif bad == "on_fail":
            filt.compute(2, 8.0, data, on_fail="skip")
        else:
            filt.compute(2, 8.0, np.float64(1.0))


# ------------------------------------------------- return_info (S3.1b, 16.10.)
from implicit_filter.utils.utils import filter_stages, get_gamma  # noqa: E402


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
@pytest.mark.parametrize("lead", [(), (2, 3)])
def test_info_does_not_change_the_result(precond, lead):
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    data = np.random.default_rng(6).normal(size=lead + (n2d,))
    y_info, info = filt.compute(4, 2.0, data, return_info=True)
    np.testing.assert_array_equal(y_info, filt.compute(4, 2.0, data))
    S = len(filter_stages(4, get_gamma(True, None)))
    for key in ("rel", "retried", "iters", "rhs_at_rounding"):
        assert info[key].shape == lead + (S,), key
    assert info["failed"].shape == lead and not info["failed"].any()


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
def test_info_values(precond):
    """n = 3: one linear stage (c2 = 0, always Jacobi: iters -1) and one
    quadratic stage (V-cycle: iters > 0). Every stage meets tol = 1e-6."""
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    data = np.random.default_rng(7).normal(size=(3, n2d))
    _, info = filt.compute(3, 2.0, data, return_info=True)
    quad = np.array([c2 != 0.0 for _, c2 in filter_stages(3, get_gamma(True, None))])
    counted = quad if precond == "vcycle" else np.zeros_like(quad)
    assert (info["iters"][:, counted] > 0).all()
    assert (info["iters"][:, ~counted] == -1).all()
    assert (info["rel"] <= 1e-6).all() and (info["rel"] > 0).all()
    assert not info["rhs_at_rounding"].any()


def test_info_rel_matches_independent_residual():
    """n = 2 (one stage), Jacobi: rel recomputed with scipy from the filter's
    stencil, A = I + c1 S + c2 S^2, b = d - A d, x = y - d."""
    import scipy.sparse as sp
    filt, n2d, _ = build_filter()
    d = np.random.default_rng(8).normal(size=n2d)
    k = 2.0
    y, info = filt.compute(2, k, d, return_info=True)
    (c1, c2), = filter_stages(2, get_gamma(True, None))
    S = sp.csr_matrix((np.asarray(filt._ss) / k ** 2,
                       (np.asarray(filt._ii), np.asarray(filt._jj))), shape=(n2d, n2d))
    A = sp.identity(n2d) + c1 * S + c2 * (S @ S)
    b = d - A @ d
    rel = np.linalg.norm(b - A @ (y - d)) / np.linalg.norm(b)
    # Two ways of rounding a residual of ~1e-7 relative: agree to ~1e-8 of it.
    np.testing.assert_allclose(info["rel"][0], rel, rtol=1e-4)


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
def test_info_constant_field_is_at_rounding(precond):
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    _, info = filt.compute(2, 2.0, np.full(n2d, 5.0), return_info=True)
    assert info["rhs_at_rounding"].all()


def test_info_failed_lane():
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(9).normal(size=(3, n2d))
    data[1, 0] = np.nan
    with pytest.warns(RuntimeWarning):
        out, info = filt.compute(2, 2.0, data, on_fail="nan", return_info=True)
    np.testing.assert_array_equal(info["failed"], [False, True, False])
    assert np.isnan(info["rel"][1]).all() and (info["iters"][1] == -1).all()
    assert np.isfinite(info["rel"][[0, 2]]).all()
