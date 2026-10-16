"""batch_mode='vmap' (plan step S3.2a, 16.10.) against batch_mode='loop'.

Criterion per field (Lena 16.10., as for fenv vs pyenv):
  (ii)  ||vmap - loop|| / ||loop|| <= 1e-10 (L2 and max), else
  (iii) rule (2) of 09.10. against the loop at tol 1e-12:
        ||vmap - ref|| <= 1.1 ||loop - ref|| + 1e-12 ||d||  (L2 and max).
V-cycle iterations within max(3, 5 %) of the loop's. Bit identity is not
expected (batched reductions) but reported: run pytest with -rA and see the
"[T1]" lines of the passed tests.
"""
import numpy as np
import pytest

from implicit_filter.utils.utils import SolverNotConvergedError, filter_stages, get_gamma
# Same 21x21 test mesh as the spectra-many tests (pytest puts test/ on sys.path).
from test_spectra_many import build_filter

BOUND = 1e-10
SLACK, ROUND = 1.1, 1e-12
ITS_ABS, ITS_REL = 3, 0.05
G = get_gamma(True, None)


def norms(v):
    return np.linalg.norm(v), np.max(np.abs(v))


def verdicts(filt, n, k, d, y_vm, y_lp, x0=None):
    """(ii), else (iii), per field; d/y_* shaped (..., N)."""
    N = d.shape[-1]
    d, y_vm, y_lp = (a.reshape(-1, N).astype(np.float64) for a in (d, y_vm, y_lp))
    out, ref = [], None
    for t in range(d.shape[0]):
        dist, nl = norms(y_vm[t] - y_lp[t]), norms(y_lp[t])
        if all(dist[i] <= BOUND * nl[i] for i in range(2)):
            out.append("ii")
            continue
        if ref is None:   # tight reference, only when needed
            ref = filt._compute_batch_loop(n, k, d, gamma=G, tol=1e-12, is_elem=False,
                                           x0=None if x0 is None else x0.reshape(-1, N))
        e_vm, e_lp, nd = norms(y_vm[t] - ref[t]), norms(y_lp[t] - ref[t]), norms(d[t])
        ok = all(e_vm[i] <= SLACK * e_lp[i] + ROUND * nd[i] for i in range(2))
        out.append("iii" if ok else "FAIL")
    return out


def its_close(i_vm, i_lp):
    return (np.abs(i_vm - i_lp) <= np.maximum(ITS_ABS, ITS_REL * i_lp)).all()


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("lead", [(5,), (2, 3)])
def test_vmap_agrees_with_loop(precond, n, lead):
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    data = np.random.default_rng(10).normal(size=lead + (n2d,))
    y_lp, i_lp = filt.compute(n, 2.0, data, return_info=True)
    y_vm, i_vm = filt.compute(n, 2.0, data, return_info=True, batch_mode="vmap")
    v = verdicts(filt, n, 2.0, data, y_vm, y_lp)
    print(f"[T1] precond={precond} n={n} lead={lead}: bit-identical "
          f"{np.array_equal(y_vm, y_lp)}, verdicts {v}")
    assert y_vm.shape == data.shape and "FAIL" not in v
    for key in ("rel", "retried", "iters", "rhs_at_rounding", "failed"):
        assert i_vm[key].shape == i_lp[key].shape, key
    assert its_close(i_vm["iters"], i_lp["iters"])
    assert (i_vm["rel"] <= 1e-6).all() and not i_vm["failed"].any()


def test_vmap_x0_k_array_and_chunks():
    filt, n2d, _ = build_filter()
    rng = np.random.default_rng(11)
    data = rng.normal(size=(5, n2d))
    x0 = 0.9 * data                       # warm start: single-stage n = 2
    k = rng.uniform(1.5, 3.0, size=n2d)   # one scale per node, shared by all fields
    y_lp = filt.compute(2, k, data, x0=x0)
    y_vm = filt.compute(2, k, data, x0=x0, batch_mode="vmap")
    y_ch = filt.compute(2, k, data, x0=x0, batch_mode="vmap", chunk_size=2)  # 2+2+1
    print(f"[T1] x0/k-array: bit-identical vmap {np.array_equal(y_vm, y_lp)}, "
          f"chunks vs vmap {np.array_equal(y_ch, y_vm)}")
    assert "FAIL" not in verdicts(filt, 2, k, data, y_vm, y_lp, x0=x0)
    assert "FAIL" not in verdicts(filt, 2, k, data, y_ch, y_lp, x0=x0)


def test_vmap_float32_keeps_dtype():
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(12).normal(size=(3, n2d)).astype(np.float32)
    out = filt.compute(2, 2.0, data, batch_mode="vmap")
    assert out.dtype == np.float32


def test_vmap_nan_lane():
    filt, n2d, _ = build_filter()
    data = np.random.default_rng(13).normal(size=(4, n2d))
    data[2, 5] = np.nan
    with pytest.raises(SolverNotConvergedError, match=r"lanes \[2\]"):
        filt.compute(2, 2.0, data, batch_mode="vmap")
    with pytest.warns(RuntimeWarning, match=r"lanes \[2\]"):
        out, info = filt.compute(2, 2.0, data, batch_mode="vmap", on_fail="nan",
                                 return_info=True)
    assert np.isnan(out[2]).all() and info["failed"].tolist() == [False, False, True, False]
    good = [0, 1, 3]
    y_lp = filt.compute(2, 2.0, data[good])
    assert "FAIL" not in verdicts(filt, 2, 2.0, data[good], out[good], y_lp)


def test_vmap_unconverged_lane():
    """maxiter = 1 at k = 0.3 cannot solve a random field (Jacobi); a zero
    field is accepted at once. Raise names the lane; 'nan' keeps the other."""
    filt, n2d, _ = build_filter()
    data = np.zeros((2, n2d))
    data[1] = np.random.default_rng(14).normal(size=n2d)
    with pytest.raises(SolverNotConvergedError, match="batch lane 1 of 2"):
        filt._compute_batch(2, 0.3, data, gamma=G, maxiter=1, is_elem=False)
    with pytest.warns(RuntimeWarning, match=r"lanes \[1\]"):
        out, info = filt._compute_batch(2, 0.3, data, gamma=G, maxiter=1, is_elem=False,
                                        on_fail="nan", return_info=True)
    assert np.isnan(out[1]).all() and np.isfinite(out[0]).all()
    assert info["failed"].tolist() == [False, True] and info["rhs_at_rounding"][0].all()


@pytest.mark.parametrize("precond", ["jacobi", "vcycle"])
def test_vmap_constant_field_is_at_rounding(precond):
    filt, n2d, _ = build_filter()
    filt.set_preconditioner(precond)
    data = np.stack([np.full(n2d, 5.0), np.random.default_rng(15).normal(size=n2d)])
    _, info = filt.compute(2, 2.0, data, batch_mode="vmap", return_info=True)
    assert info["rhs_at_rounding"][0].all() and not info["rhs_at_rounding"][1].any()


@pytest.mark.parametrize("bad", [{"batch_mode": "pmap"}, {"chunk_size": 0},
                                 {"chunk_size": 1.5}])
def test_vmap_argument_errors(bad):
    filt, n2d, _ = build_filter()
    with pytest.raises(ValueError):
        filt.compute(2, 2.0, np.zeros((2, n2d)), **bad)


def test_stages_used():
    """Guard for the tests above: n = 2 and n = 4 contain a quadratic stage
    (V-cycle path), n = 4 has two stages."""
    assert any(c2 != 0.0 for _, c2 in filter_stages(2, G))
    assert len(filter_stages(4, G)) == 2
