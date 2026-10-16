"""LatLonFilter batches (plan step S3.3b, 16.10.): data (..., nx, ny),
batch_mode 'loop' (bit for bit the single field) and 'vmap' (criterion as in
test_batch_vmap.py: (ii) <= 1e-10 relative, else (iii) against the loop at
tol 1e-12), on_fail, return_info, k as (nx, ny) or (n2d,)."""
import numpy as np
import pytest

from implicit_filter import LatLonFilter
from implicit_filter.utils.utils import SolverNotConvergedError, filter_stages, get_gamma

G = get_gamma(True, None)
BOUND, SLACK, ROUND = 1e-10, 1.1, 1e-12


def build_filter():
    # As test_vcycle_filter.prepared_latlon: uniform cartesian grid, no land
    # mask, 45 x 40 = 1800 points (> max_coarse = 1000: multilevel V-cycle).
    f = LatLonFilter()
    f.prepare(np.linspace(-10.0, 10.0, 40), np.linspace(0.0, 20.0, 45),
              cartesian=True, local=True)
    return f


def per_field(f, n, k, data, x0=None):
    grid = (f._nx, f._ny)
    flat = data.reshape((-1,) + grid)
    x0f = None if x0 is None else x0.reshape(flat.shape)
    out = [f.compute(n, k, flat[t], x0=None if x0f is None else x0f[t])
           for t in range(flat.shape[0])]
    return np.stack(out).reshape(data.shape)


def norms(v):
    return np.linalg.norm(v), np.max(np.abs(v))


def verdicts(f, n, k, data, y_vm, y_lp):
    """(ii), else (iii) against the loop at tol 1e-12, per field."""
    N = f._n2d
    d, vm, lp = (a.reshape(-1, N).astype(np.float64) for a in (data, y_vm, y_lp))
    out, ref = [], None
    for t in range(d.shape[0]):
        dist, nl = norms(vm[t] - lp[t]), norms(lp[t])
        if all(dist[i] <= BOUND * nl[i] for i in range(2)):
            out.append("ii")
            continue
        if ref is None:
            ref = f._compute_batch_loop(n, np.reshape(k, -1) if np.ndim(k) else k, d,
                                        gamma=G, tol=1e-12)
        e_vm, e_lp, nd = norms(vm[t] - ref[t]), norms(lp[t] - ref[t]), norms(d[t])
        out.append("iii" if all(e_vm[i] <= SLACK * e_lp[i] + ROUND * nd[i]
                                for i in range(2)) else "FAIL")
    return out


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("lead", [(3,), (2, 2)])
def test_loop_equals_single_and_vmap_agrees(precond, n, lead):
    f = build_filter()
    f.set_preconditioner(precond)
    data = np.random.default_rng(20).normal(size=lead + (f._nx, f._ny))
    y_lp, i_lp = f.compute(n, 2.0, data, return_info=True)
    np.testing.assert_array_equal(y_lp, per_field(f, n, 2.0, data))
    y_vm, i_vm = f.compute(n, 2.0, data, return_info=True, batch_mode="vmap")
    v = verdicts(f, n, 2.0, data, y_vm, y_lp)
    print(f"[T1-latlon] precond={precond} n={n} lead={lead}: bit-identical "
          f"{np.array_equal(y_vm, y_lp)}, verdicts {v}")
    assert "FAIL" not in v
    S = len(filter_stages(n, G))
    for info in (i_lp, i_vm):
        assert info["rel"].shape == lead + (S,) and info["failed"].shape == lead
        assert (info["rel"] <= 1e-6).all() and not info["failed"].any()
    assert (np.abs(i_vm["iters"] - i_lp["iters"])
            <= np.maximum(3, 0.05 * i_lp["iters"])).all()


def test_k_as_grid_or_flat_and_x0():
    f = build_filter()
    rng = np.random.default_rng(21)
    k2d = rng.uniform(1.5, 3.0, size=(f._nx, f._ny))   # used to fail in _compute
    data = rng.normal(size=(f._nx, f._ny))
    np.testing.assert_array_equal(f.compute(2, k2d, data), f.compute(2, k2d.ravel(), data))
    batch = rng.normal(size=(3, f._nx, f._ny))
    x0 = 0.9 * batch                                    # warm start: single-stage n = 2
    np.testing.assert_array_equal(f.compute(2, k2d, batch, x0=x0),
                                  per_field(f, 2, k2d, batch, x0=x0))


def test_single_field_info():
    f = build_filter()
    y, info = f.compute(4, 2.0, np.random.default_rng(22).normal(size=(f._nx, f._ny)),
                        return_info=True)
    assert y.shape == (f._nx, f._ny)
    assert info["rel"].shape == (2,) and info["failed"].shape == ()


@pytest.mark.parametrize("mode", ["loop", "vmap"])
def test_nan_lane(mode):
    f = build_filter()
    data = np.random.default_rng(23).normal(size=(3, f._nx, f._ny))
    data[1, 4, 5] = np.nan
    with pytest.raises(SolverNotConvergedError, match=r"lanes \[1\]"):
        f.compute(2, 2.0, data, batch_mode=mode)
    with pytest.warns(RuntimeWarning, match=r"lanes \[1\]"):
        out, info = f.compute(2, 2.0, data, batch_mode=mode, on_fail="nan",
                              return_info=True)
    assert np.isnan(out[1]).all() and info["failed"].tolist() == [False, True, False]
    np.testing.assert_allclose(out[[0, 2]], per_field(f, 2, 2.0, data[[0, 2]]),
                               rtol=0, atol=1e-10 * np.abs(out[[0, 2]]).max())


@pytest.mark.parametrize("bad", ["data", "k", "x0", "batch_mode"])
def test_argument_errors(bad):
    f = build_filter()
    data = np.zeros((2, f._nx, f._ny))
    with pytest.raises(ValueError):
        if bad == "data":
            f.compute(2, 2.0, np.zeros((2, f._ny, f._nx + 1)))
        elif bad == "k":
            f.compute(2, np.full((2, f._nx, f._ny), 2.0), data)
        elif bad == "x0":
            f.compute(2, 2.0, data, x0=np.zeros((3, f._nx, f._ny)))
        else:
            f.compute(2, 2.0, data, batch_mode="pmap")
