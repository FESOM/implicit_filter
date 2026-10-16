"""Symmetric geometric V-cycle preconditioner for the implicit filter CG solve.

Ports the reference implementation from the 2026 preconditioner project
(neural_preconditioner, branch ``npfilter-foundation``,
``src/npfilter/vcycle.py``) following ``VCYCLE_INTEGRATION_GUIDE.md``. All
multilevel algebra runs on the symmetrized SPD operator ``A_hat = D @ A``
where ``A = I + 2 (S/k^2)^n`` and ``S = D^{-1} K`` with symmetric ``K``;
feeding raw ``A`` into this machinery is a bug (S has ~33% relative
asymmetry on real meshes).

Setup (host side, numpy/scipy/pyamg): smoothed-aggregation transfer
operators (k-independent, once per mesh/system), then per (k, n): Galerkin
coarse chain with roundoff-symmetry assertions, Chebyshev spectral bounds
via seeded power iteration (x1.1 safety), dense Cholesky on the coarsest
level.

Apply: matvec-only JAX closure (Chebyshev(3) pre/post smoothing, exact
coarse solve) -- traceable inside ``jax.scipy.sparse.linalg.cg``; identical
on CPU and GPU.
"""
import warnings
from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.tree_util import Partial

# Two-tier symmetry gate for A_hat = D*A. Below _SYM_RTOL_CLEAN the
# asymmetry is float64 roundoff of the Galerkin products (silent). Between
# the tiers it is storage-precision roundoff -- filter caches saved by older
# package versions hold the stencil in float32 (measured 9.3e-9 on the 7.4M
# ICON cache) -- harmless for a preconditioner, so warn and symmetrize.
# Above _SYM_RTOL_HARD the operator is structurally asymmetric (wrong D
# side, stretched lat-lon grid: measured 0.6 on NEMO/FOCI) and proceeding
# would hide broken numerics.
_SYM_RTOL_CLEAN = 1e-10
_SYM_RTOL_HARD = 1e-6
_POWER_ITERS = 30


def _require_pyamg():
    """Import pyamg lazily so the core package works without it."""
    try:
        import pyamg
    except ImportError as e:
        raise ImportError(
            "The V-cycle preconditioner requires pyamg for hierarchy setup. "
            "Install it with: pip install 'implicit_filter[vcycle]'"
        ) from e
    return pyamg


def build_hierarchy(S, area, *, max_levels=6, max_coarse=1000,
                    strength="symmetric", seed=42):
    """Build prolongation operators by smoothed aggregation on ``K = D @ S``.

    The hierarchy depends only on the mesh graph, not on the filter scale
    ``k`` or order ``n``: the same transfer operators serve every (k, n).

    Parameters
    ----------
    S : scipy.sparse matrix
        Area-normalized stencil ``D^{-1} K`` in the PSD convention
        (symmetric K, positive diagonal).
    area : np.ndarray
        Lumped node/cell areas (the diagonal of D).
    max_levels : int, optional
        Maximum number of levels in the hierarchy.
    max_coarse : int, optional
        Stop coarsening once a level has at most this many unknowns; that
        level is solved directly (dense Cholesky) in the V-cycle.
    strength : str, optional
        pyamg strength-of-connection measure.
    seed : int, optional
        pyamg draws from numpy's *global* random state; it is saved, seeded
        with this value and restored, so hierarchies are bit-reproducible.

    Returns
    -------
    list of scipy.sparse.csr_matrix
        Prolongators ``P_l`` (fine to coarse, ``R = P.T``); empty when the
        system already has at most ``max_coarse`` unknowns.
    """
    pyamg = _require_pyamg()
    K = sp.diags(np.asarray(area, dtype=np.float64)) @ sp.csr_matrix(
        S, dtype=np.float64)
    if K.shape[0] <= max_coarse:
        return []
    rng_state = np.random.get_state()
    np.random.seed(seed)
    try:
        ml = pyamg.smoothed_aggregation_solver(
            sp.csr_matrix(K), max_levels=max_levels, max_coarse=max_coarse,
            strength=strength)
    finally:
        np.random.set_state(rng_state)
    return [sp.csr_matrix(lvl.P, dtype=np.float64) for lvl in ml.levels[:-1]]


@dataclass(frozen=True)
class VcycleData:
    """Per-(k, n) V-cycle state. Levels: 0 = finest .. L = coarsest (dense).

    ``A_coo``/``P_coo``/``R_coo`` hold per-level operators as JAX COO
    triplets ``(ss, ii, jj, n_rows)``; the coarsest level is a dense
    Cholesky factor instead. ``inv_diags``/``lam_max`` cover the smoothed
    levels only (the coarsest is solved exactly, never smoothed).
    """
    A_coo: Tuple
    P_coo: Tuple
    R_coo: Tuple
    inv_diags: Tuple
    lam_max: Tuple
    coarse_chol: jnp.ndarray
    coarse_lower: bool
    sizes: Tuple
    degree: int
    alpha: float
    n_cycles: int


# VcycleData is a pytree so that it can be an *argument* of the compiled solve
# (_solve_hat): the arrays (operator values and indices, inverse diagonals,
# lam_max, coarse Cholesky factor) are traced and change with k without a new
# compilation; the level sizes and the smoother settings are static, i.e. part
# of the compilation cache key. The sparsity pattern of every level does not
# depend on k (k only scales the values), so all k of one mesh and filter
# order share one compiled solve.
def _vcycle_flatten(d):
    arrays = lambda coos: tuple(c[:3] for c in coos)   # (ss, ii, jj)
    n_rows = lambda coos: tuple(c[3] for c in coos)
    children = (arrays(d.A_coo), arrays(d.P_coo), arrays(d.R_coo),
                d.inv_diags, d.lam_max, d.coarse_chol)
    aux = (n_rows(d.A_coo), n_rows(d.P_coo), n_rows(d.R_coo),
           d.coarse_lower, d.sizes, d.degree, d.alpha, d.n_cycles)
    return children, aux


def _vcycle_unflatten(aux, children):
    A, P, R, inv_diags, lam_max, coarse_chol = children
    rows_A, rows_P, rows_R, coarse_lower, sizes, degree, alpha, n_cycles = aux
    coo = lambda arrays, rows: tuple((*a, r) for a, r in zip(arrays, rows))
    return VcycleData(A_coo=coo(A, rows_A), P_coo=coo(P, rows_P), R_coo=coo(R, rows_R),
                      inv_diags=inv_diags, lam_max=lam_max, coarse_chol=coarse_chol,
                      coarse_lower=coarse_lower, sizes=sizes, degree=degree,
                      alpha=alpha, n_cycles=n_cycles)


jax.tree_util.register_pytree_node(VcycleData, _vcycle_flatten, _vcycle_unflatten)


def filter_matrix(S, k, n):
    """``A = I + 2 (S / k^2)^n`` as a scipy CSR matrix (true sparse power)."""
    A1 = sp.csr_matrix(S, dtype=np.float64) * (1.0 / float(k) ** 2)
    A = sp.identity(S.shape[0], format="csr", dtype=np.float64) + 2.0 * (A1 ** int(n))
    A.eliminate_zeros()
    return A.tocsr()

def stage_matrix(S, k, c1, c2):
    """``A = I + c1*(S/k^2) + c2*(S/k^2)^2`` as a scipy CSR matrix.

    The stage form of the factorised higher-order filter (Danilov et al.
    2024). Every stage is a polynomial in S, so D*A stays symmetric exactly
    as for the single-power form, and the rest of the machinery is unchanged.
    ``(c1, c2) = (gamma, 0)`` and ``(0, gamma)`` recover n = 1 and n = 2.
    """
    A1 = sp.csr_matrix(S, dtype=np.float64) * (1.0 / float(k) ** 2)
    A = sp.identity(S.shape[0], format="csr", dtype=np.float64) + c1 * A1
    if c2 != 0.0:
        A = A + c2 * (A1 ** 2)
    A.eliminate_zeros()
    return A.tocsr()

def _assert_roundoff_symmetric(A, label):
    """Return the symmetrized matrix, refusing structural asymmetry.

    Roundoff-scale asymmetry is averaged away (silently below
    ``_SYM_RTOL_CLEAN``, with a warning up to ``_SYM_RTOL_HARD`` -- the
    storage-precision tier for float32-saved filter caches). Anything above
    the hard gate means the fine-level weighting is wrong (D on the wrong
    side) or the mesh/stencil is unsupported, and silently symmetrizing
    would hide a broken preconditioner.
    """
    diff = (A - A.T).tocoo()
    denom = max(np.abs(A.data).max(), 1e-300)
    rel = (np.abs(diff.data).max() / denom) if diff.nnz else 0.0
    if rel > _SYM_RTOL_HARD:
        raise ValueError(
            f"{label} is asymmetric (relative asymmetry {rel:.3e} > "
            f"{_SYM_RTOL_HARD:.1e}). This indicates a structurally wrong "
            "fine-level weighting (D on the wrong side) or an unsupported "
            "mesh/stencil (e.g. a stretched lat-lon grid); refusing to "
            "build the V-cycle. Jacobi preconditioning remains available "
            "via set_preconditioner('jacobi')."
        )
    if rel > _SYM_RTOL_CLEAN:
        warnings.warn(
            f"{label}: relative asymmetry {rel:.3e} is above float64 "
            "roundoff but within the storage-precision tier (typical for "
            "filter caches saved in float32); symmetrizing and proceeding.",
            RuntimeWarning, stacklevel=2)
    return ((A + A.T) * 0.5).tocsr()


def _power_lam_max(A, inv_diag, seed):
    """Largest eigenvalue of diag(A)^-1 A by seeded power iteration."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=A.shape[0])
    v /= np.linalg.norm(v)
    lam = 1.0
    for _ in range(_POWER_ITERS):
        w = inv_diag * (A @ v)
        lam = np.linalg.norm(w)
        if lam == 0.0:
            return 1.0
        v = w / lam
    return float(lam)


def _to_coo_jnp(A):
    C = A.tocoo()
    return (jnp.asarray(C.data, dtype=jnp.float64),
            jnp.asarray(C.row), jnp.asarray(C.col), int(C.shape[0]))


def setup_vcycle(S, area, k, n, P_ops, *, stage=None, degree=3, alpha=4.0, n_cycles=1,
                 seed=42, lam_safety=1.1):
    """Build all per-(k, n) V-cycle state on the symmetrized operator D @ A.

    Parameters
    ----------
    S : scipy.sparse matrix
        The PSD-convention stencil ``D^{-1} K`` (K symmetric). Pass ``-S``
        for the lat-lon family, whose stencil is assembled negative.
    area : np.ndarray
        Lumped areas (diagonal of D); must match the weighting baked into S.
    k : float
        Filter wavenumber (scalar only).
    n : int
        Filter order (1 = harmonic, 2 = biharmonic).
    P_ops : list of scipy.sparse.csr_matrix
        Prolongators from :func:`build_hierarchy` (k-independent).
    stage : tuple, optional — (c1, c2) of a factorised stage; overrides n.
    degree, alpha, n_cycles, seed, lam_safety : optional
        Chebyshev degree per pre/post smooth, spectral interval divisor
        (damps [lam_max/alpha, lam_max]), V-cycles per application, power
        iteration seed, and the safety factor on the lam_max estimate
        (Chebyshev only diverges when lam_max is underestimated by >= 25%;
        the measured worst underestimate is 5%, so 1.1 removes that risk
        class for about one extra CG iteration).

    Returns
    -------
    VcycleData
    """
    area = np.asarray(area, dtype=np.float64)
    A = filter_matrix(S, k, n) if stage is None else stage_matrix(S, k, *stage)
    A_hat = sp.diags(area) @ A
    A_hat = _assert_roundoff_symmetric(A_hat.tocsr(), "A_hat_0 = D*A")

    levels = [A_hat]
    for i, P in enumerate(P_ops):
        A_c = (P.T @ (levels[-1] @ P)).tocsr()
        A_c.eliminate_zeros()
        A_c = _assert_roundoff_symmetric(A_c, f"A_hat_{i + 1} = P^T A_hat P")
        levels.append(A_c)

    inv_diags, lam_max = [], []
    for lvl, A_l in enumerate(levels[:-1]):
        d = A_l.diagonal()
        if not (d > 0.0).all():
            raise ValueError(f"V-cycle level {lvl}: non-positive diagonal in A_hat")
        inv_d = 1.0 / d
        inv_diags.append(jnp.asarray(inv_d, dtype=jnp.float64))
        lam_max.append(float(lam_safety) * _power_lam_max(A_l, inv_d, seed))

    A_coarse = np.asarray(levels[-1].todense(), dtype=np.float64)
    try:
        chol, lower = sla.cho_factor(A_coarse, lower=True)
    except sla.LinAlgError:
        jitter = 1e-12 * np.trace(A_coarse) / A_coarse.shape[0]
        chol, lower = sla.cho_factor(
            A_coarse + jitter * np.eye(A_coarse.shape[0]), lower=True)

    return VcycleData(
        A_coo=tuple(_to_coo_jnp(A_l) for A_l in levels[:-1]),
        P_coo=tuple(_to_coo_jnp(P) for P in P_ops),
        R_coo=tuple(_to_coo_jnp(P.T.tocsr()) for P in P_ops),
        inv_diags=tuple(inv_diags),
        lam_max=tuple(lam_max),
        coarse_chol=jnp.asarray(chol, dtype=jnp.float64),
        coarse_lower=bool(lower),
        sizes=tuple(A_l.shape[0] for A_l in levels),
        degree=int(degree), alpha=float(alpha), n_cycles=int(n_cycles),
    )


def _coo_matvec(coo, x):
    ss, ii, jj, n_rows = coo
    return jnp.zeros(n_rows, dtype=x.dtype).at[ii].add(ss * x[jj])


def _cheb_smooth(A_coo, inv_diag, theta, delta, degree, b, x=None):
    """Chebyshev(degree) on the diag-scaled level operator.

    Damps the interval [theta - delta, theta + delta]. A fixed polynomial in
    the operator, so the whole V-cycle stays linear and symmetric on the SPD
    A_hat; no inner products, matvec-only. The ``x is None`` branch exploits
    the zero initial guess of pre-smoothing, saving one matvec per level.
    """
    sigma = theta / delta
    rho = 1.0 / sigma
    if x is None:
        r = b
        z = inv_diag * r
        d = z / theta
        x = d
    else:
        r = b - _coo_matvec(A_coo, x)
        z = inv_diag * r
        d = z / theta
        x = x + d
    for _ in range(degree - 1):
        rho_new = 1.0 / (2.0 * sigma - rho)
        r = b - _coo_matvec(A_coo, x)
        z = inv_diag * r
        d = (rho_new * rho) * d + (2.0 * rho_new / delta) * z
        x = x + d
        rho = rho_new
    return x


def make_vcycle_preconditioner(data: VcycleData) -> Callable:
    """Return ``M(r_hat) ~= A_hat^{-1} r_hat``: JAX-traceable, linear, SPD.

    The caller must pass residuals of the *symmetrized* system ``(D A) x =
    D b``; inside ``jax.scipy.sparse.linalg.cg`` on that system this is
    automatic. The recursion unrolls at trace time (the level count is
    static Python), so ``M`` works under jit on CPU and GPU identically.
    With an empty hierarchy the cycle degenerates to the exact dense solve.
    """
    n_levels = len(data.A_coo)          # smoothed levels; coarse solve is extra
    intervals = []
    for lam in data.lam_max:
        lam_min = lam / data.alpha
        intervals.append(((lam + lam_min) / 2.0, (lam - lam_min) / 2.0))

    def cycle(level, b):
        if level == n_levels:
            return jsl.cho_solve((data.coarse_chol, data.coarse_lower), b)
        A_coo = data.A_coo[level]
        inv_d = data.inv_diags[level]
        theta, delta = intervals[level]
        x = _cheb_smooth(A_coo, inv_d, theta, delta, data.degree, b)
        r = b - _coo_matvec(A_coo, x)
        e = cycle(level + 1, _coo_matvec(data.R_coo[level], r))
        x = x + _coo_matvec(data.P_coo[level], e)
        return _cheb_smooth(A_coo, inv_d, theta, delta, data.degree, b, x)

    def M(r):
        b_hat = jnp.asarray(r, dtype=jnp.float64)
        x = cycle(0, b_hat)
        for _ in range(data.n_cycles - 1):
            x = x + cycle(0, b_hat - _coo_matvec(data.A_coo[0], x))
        return x

    return M


def pcg_kernel(apply_A, b, M, tol, maxiter, x0=None):
    """Preconditioned CG loop as a pure JAX computation (jit-safe).

    Replicates the algorithm and stopping rule of
    ``jax.scipy.sparse.linalg.cg`` (``||r||_2 <= tol * ||b||_2``). Returns
    ``(x, iterations)`` as JAX values; see :func:`pcg_counted` for the
    convenience wrapper.
    """
    import jax

    b = jnp.asarray(b, dtype=jnp.float64)
    x = jnp.zeros_like(b) if x0 is None else jnp.asarray(x0, dtype=jnp.float64)
    atol2 = (tol * jnp.linalg.norm(b)) ** 2

    r = b - apply_A(x)
    z = M(r)
    gamma = jnp.vdot(r, z)

    def cond(state):
        x, r, p, gamma, it = state
        return (jnp.vdot(r, r) > atol2) & (it < maxiter)

    def body(state):
        x, r, p, gamma, it = state
        q = apply_A(p)
        alpha = gamma / jnp.vdot(p, q)
        x = x + alpha * p
        r = r - alpha * q
        z = M(r)
        gamma_new = jnp.vdot(r, z)
        p = z + (gamma_new / gamma) * p
        return x, r, p, gamma_new, it + 1

    x, r, p, gamma, it = jax.lax.while_loop(cond, body, (x, r, z, gamma, 0))
    return x, it


def pcg_counted(apply_A, b, M, x0=None, *, tol, maxiter):
    """Preconditioned CG that reports iteration count and true residual.

    Counts are representative of the production ``jax.scipy`` CG (same
    algorithm and stopping rule); used by tests and benchmarks only.
    Returns ``(x, iterations, final relative residual)``.
    """
    x, it = pcg_kernel(apply_A, b, M, tol, maxiter, x0)
    b = jnp.asarray(b, dtype=jnp.float64)
    relres = float(jnp.linalg.norm(b - apply_A(x)) / jnp.linalg.norm(b))
    return x, int(it), relres


def validate_scalar_k(kl):
    """Return the scalar filter wavenumber, rejecting spatially varying k.

    The V-cycle is built for one operator per (k, n); a varying k breaks the
    symmetry of D*A (it would need a diagonal similarity transform). Accepts
    a scalar or a constant array.
    """
    if isinstance(kl, (float, int, np.number)):
        return float(kl)
    uniq = np.unique(np.asarray(kl))
    if uniq.size != 1:
        raise ValueError(
            "The V-cycle preconditioner supports only a scalar filter "
            "scale; got a spatially varying k. Use "
            "set_preconditioner('jacobi') for variable scales.")
    return float(uniq[0])


def _prepare_vcycle_data(*, ss, ii, jj, area, n_size, n, k,
                         options, cache, tag, stage=None) -> VcycleData:
    """Build (or fetch from ``cache``) the :class:`VcycleData` of one
    (mesh, stage, k) operator: the cache half of
    :func:`prepare_vcycle_preconditioner`, which wraps the result as ``M``.
    :func:`solve_with_vcycle` needs the data itself, to pass it into the
    compiled solve as an argument instead of capturing ``M`` in a closure.
    """
    k = float(k)
    area_np = np.asarray(area, dtype=np.float64)
    # The system fingerprint guards against a re-prepared instance reusing a
    # hierarchy from the previous mesh (same tag, different operator).
    sys_id = (tag, int(n_size), int(len(ss)))
    h_key = ("P",) + sys_id
    if h_key not in cache:
        S = sp.csr_matrix(
            (np.asarray(ss, dtype=np.float64),
             (np.asarray(ii), np.asarray(jj))), shape=(n_size, n_size))
        cache[("S",) + sys_id] = S
        cache[h_key] = build_hierarchy(
            S, area_np,
            max_levels=options["max_levels"], max_coarse=options["max_coarse"],
            strength=options["strength"], seed=options["seed"])
    stage_id = ((float(stage[0]), float(stage[1])) if stage is not None
                else (int(n),))
    d_key = ("data",) + sys_id + stage_id + (k,)
    if d_key not in cache:
        cache[d_key] = setup_vcycle(
            cache[("S",) + sys_id], area_np, k, n, cache[h_key], stage=stage,
            degree=options["degree"], alpha=options["alpha"],
            n_cycles=options["n_cycles"], seed=options["seed"],
            lam_safety=options["lam_safety"])
        # Keep every stage of the current k, drop the rest: at n=2 the
        # fine-level operator holds the sparse power of S on the device, and
        # accumulating one copy per filter scale exhausts GPU memory on
        # multi-million-node meshes (~5 GB each at 7.4M nodes). Both stages of
        # one wavenumber are needed within a single compute() call, so
        # evicting on every setup would rebuild them alternately.
        for stale in [q for q in cache
                      if q[0] == "data" and q[1] == tag and q[-1] != k]:
            cache.pop(stale)

    return cache[d_key]


def prepare_vcycle_preconditioner(*, ss, ii, jj, area, n_size, n, k,
                                   options, cache, tag, stage=None) -> Callable:
    """Build (or fetch from ``cache``) the V-cycle preconditioner for one
    (mesh, stage, k) operator, without solving anything.

    This is the data-independent half of :func:`solve_with_vcycle`: setup
    depends only on the operator -- mesh, stage ``(c1, c2)``, and scalar
    ``k`` -- never on the right-hand side being solved. Callers that need
    to solve many right-hand sides through the *same* operator (e.g.
    :func:`solve_with_vcycle_batch`'s ``jax.vmap`` over a time or depth
    axis) call this once and reuse the returned preconditioner for every
    one of them, instead of re-deriving it per solve.

    ``ss/ii/jj`` must be the PSD-convention stencil ``S = D^{-1} K`` (pass
    ``-ss`` for the lat-lon family). ``cache`` is the filter instance's
    runtime dict; ``tag`` distinguishes the node/element/lat-lon systems
    sharing one instance.

    Returns
    -------
    Callable
        ``M(r_hat) ~= A_hat^{-1} r_hat``: JAX-traceable, linear, SPD (see
        :func:`make_vcycle_preconditioner`), safe to use directly inside
        ``jax.vmap``/``jax.jit`` since building it already ran outside the
        trace.
    """
    return make_vcycle_preconditioner(_prepare_vcycle_data(
        ss=ss, ii=ii, jj=jj, area=area, n_size=n_size, n=n, k=k,
        options=options, cache=cache, tag=tag, stage=stage))


@jax.jit
def _solve_hat(apply_A, area, data, b_pert, x0_pert, tol, maxiter):
    """Compiled V-cycle PCG on ``(D A) x = D b_pert``; returns
    ``(x, rel, iterations)`` with the true residual ``rel = ||b_pert - A x||
    / ||b_pert||`` of the *original* system (0 for ``b_pert = 0``).

    Why compiled: called eagerly with fresh closures (``apply_A``, ``M``),
    jax's CG loop was recompiled on every call -- every k, stage and field
    (cf. utils/_stage_solve.py). Here everything that changes between calls
    is an argument: ``apply_A`` as a ``jax.tree_util.Partial`` (a pytree
    whose leaves are traced), ``data`` as a pytree (see _vcycle_flatten),
    ``tol``/``maxiter`` as traced scalars (the retry with tol/10 reuses the
    compiled code). The closures ``M`` and ``apply_A_hat`` are created
    inside and only traced when this function is compiled. A new
    compilation happens only for a new mesh/hierarchy, for ``x0_pert`` None
    vs. array, or for an ``apply_A`` that is not a Partial of a module-level
    function.
    """
    M = make_vcycle_preconditioner(data)

    def apply_A_hat(x):
        return area * apply_A(x)

    x, iters = pcg_kernel(apply_A_hat, area * b_pert, M, tol, maxiter, x0_pert)
    b_norm = jnp.linalg.norm(b_pert)
    res = jnp.linalg.norm(b_pert - apply_A(x))
    # b_pert = 0 -> x = 0; the former code returned without a check there.
    # Test `== 0`, not `> 0`: a NaN norm must give rel = NaN (fails the gate
    # in solve_with_vcycle), not 0 (P2v 24369768 caught exactly that).
    rel = jnp.where(b_norm == 0, 0.0, res / jnp.where(b_norm == 0, 1.0, b_norm))
    return x, rel, iters


def solve_with_vcycle(*, ss, ii, jj, area, n_size, n, k, apply_A, b_pert,
                      x0_pert, tol, maxiter, options, cache, tag, stage=None,
                      return_info=False, b_round=None):
    """Solve ``A x = b_pert`` via CG on the symmetrized system with M = V-cycle.

    The CG runs on ``(D A) x = D b_pert`` (SPD), preconditioned by one
    V-cycle per iteration, compiled once and reused for every k, stage and
    field (:func:`_solve_hat`). ``apply_A`` is the host's matrix-free
    operator for the *original* system; the symmetrized operator is
    ``area * apply_A(x)``. Pass it as ``jax.tree_util.Partial`` of a
    module-level function (e.g. ``Partial(apply_stage, data, ii, jj, c1,
    c2)``, utils/_stage_solve.py); any other callable still works but is
    compiled anew on every call. See :func:`prepare_vcycle_preconditioner`
    for ``ss/ii/jj``/``cache``/``tag``.

    Because CG stops on the D-weighted residual, the unweighted residual is
    verified afterwards. The gate follows ``utils.verify_cg_convergence``
    (origin/elements; aligned 15.10.): a non-finite right-hand side raises at
    once; the solution is accepted at ``max(tol, _PRECISION_FLOOR * eps)``;
    otherwise one warm-started retry at ``tol/10``, keeping the better of the
    two iterates; if that still misses, SolverNotConvergedError. A NaN
    residual fails the gate. ``b_round`` (optional): rounding level of
    ``b_pert`` (``_stage_solve.rhs_rounding_level``); a ``b_pert`` within
    ``_RHS_ROUNDOFF_FLOOR * b_round`` is accepted without the relative test
    (variant (b), Lena 15.10., to be discussed with Simon and Kacper). The
    gate needs concrete residual norms, so it runs outside the compiled solve
    and not under ``jax.vmap``; see :func:`solve_with_vcycle_batch` for the
    batched counterpart, which forgoes it.

    Returns ``x``, or with ``return_info=True`` ``(x, info)``, info = dict
    with ``iters`` (CG iterations, both passes), ``rel`` (true relative
    residual of the returned x), ``retried`` (bool) and ``rhs_at_rounding``
    (bool: ``b_pert`` within the rounding level ``b_round``; ``rel`` is
    meaningless then) -- the keys of ``_stage_solve.stage_record``.
    """
    import math

    from ._stage_solve import _RHS_ROUNDOFF_FLOOR
    from .utils import _PRECISION_FLOOR, SolverNotConvergedError

    details = [f"tag={tag}", f"n={n}",
               f"stage={stage}" if stage is not None else "stage=none", f"k={k}"]
    b_norm = float(jnp.linalg.norm(b_pert))
    if not math.isfinite(b_norm):
        # As in verify_cg_convergence: NaN/inf in the data (or in k) gives a
        # non-finite right-hand side; CG would only return garbage.
        raise SolverNotConvergedError(
            "V-cycle-preconditioned CG: the right-hand side is not finite, "
            "which happens when the input data contains NaN or inf -- or when "
            "the filter scale k does. Replace non-finite values (e.g. with 0) "
            "before filtering.", details)

    k = float(k)
    data = _prepare_vcycle_data(
        ss=ss, ii=ii, jj=jj, area=area, n_size=n_size, n=n, k=k,
        options=options, cache=cache, tag=tag, stage=stage)
    if not isinstance(apply_A, Partial):
        apply_A = Partial(apply_A)  # a pytree for jit; recompiles per call
    area_j = jnp.asarray(np.asarray(area, dtype=np.float64))

    x, rel, iters = _solve_hat(apply_A, area_j, data, b_pert, x0_pert, tol, maxiter)
    rel, iters, retried = float(rel), int(iters), False
    accept = max(tol, _PRECISION_FLOOR * float(jnp.finfo(jnp.asarray(b_pert).dtype).eps))
    roundoff_rhs = (b_round is not None
                    and b_norm <= _RHS_ROUNDOFF_FLOOR * float(b_round))
    # `not rel <= accept` rather than `rel > accept`: a NaN residual fails it.
    if not (rel <= accept or roundoff_rhs):
        first = rel
        x2, rel2, iters2 = _solve_hat(apply_A, area_j, data, b_pert, x,
                                      tol * 0.1, maxiter)
        rel2, iters, retried = float(rel2), iters + int(iters2), True
        # The retry is not guaranteed to improve on its start: keep the
        # better iterate (as verify_cg_convergence does).
        if rel2 < rel:
            x, rel = x2, rel2
        if not rel <= accept:
            raise SolverNotConvergedError(
                "V-cycle-preconditioned CG did not reach the requested "
                f"tolerance (achieved {rel:.3e} > {tol:.3e})",
                [f"first attempt: {first:.3e}", *details])
    if return_info:
        return x, {"iters": iters, "rel": rel, "retried": retried,
                   "rhs_at_rounding": bool(roundoff_rhs)}
    return x


def solve_with_vcycle_batch(*, ss, ii, jj, area, n_size, n, k, apply_A,
                             b_pert_batch, x0_pert_batch, tol, maxiter,
                             options, cache, tag, stage=None):
    """Batched counterpart to :func:`solve_with_vcycle`.

    Solves the same V-cycle-preconditioned system for a whole leading batch
    of right-hand sides (e.g. time steps or depth levels) via ``jax.vmap``,
    reusing one preconditioner (built once, outside the vmap, via
    :func:`prepare_vcycle_preconditioner`) across every lane.

    Unlike :func:`solve_with_vcycle`, this runs exactly one CG pass per
    batch element with no adaptive retry-at-tighter-tolerance: that retry
    needs a concrete (non-traced) residual norm to decide whether to rerun,
    which isn't available under ``jax.vmap``. Check the residual yourself
    afterwards if you need a convergence guarantee.

    ``apply_A`` must depend only on its argument ``x`` (no per-lane state)
    -- ``b_pert_batch``/``x0_pert_batch`` (shape ``(T, n_size)``, the latter
    optional) are the only batched inputs.
    """
    import jax
    from jax.scipy.sparse.linalg import cg

    k = float(k)
    M = prepare_vcycle_preconditioner(
        ss=ss, ii=ii, jj=jj, area=area, n_size=n_size, n=n, k=k,
        options=options, cache=cache, tag=tag, stage=stage)

    area_j = jnp.asarray(np.asarray(area, dtype=np.float64))
    apply_A_hat = lambda x: area_j * apply_A(x)

    def solve_one(b_pert, x0_pert):
        b_hat = area_j * b_pert
        x, _ = cg(apply_A_hat, b_hat, x0=x0_pert, tol=tol, maxiter=maxiter, M=M)
        return x

    if x0_pert_batch is None:
        return jax.vmap(lambda b: solve_one(b, None))(b_pert_batch)
    return jax.vmap(solve_one)(b_pert_batch, x0_pert_batch)


# ------------------------------------------------------------ batch (S3.2a)
@jax.jit
def _solve_hat_batch(apply_A, area, data, b_pert_b, x0_pert_b, tol, maxiter):
    """:func:`_solve_hat` for every lane of ``b_pert_b`` (B, N) at once via
    ``jax.vmap``; operator, hierarchy and tol are shared, only the
    right-hand side and the start (``x0_pert_b`` (B, N) or None) differ per
    lane. Returns ``(x_b, rel_b, iters_b)``. Under vmap the CG loop runs
    until the slowest lane has converged (finished lanes are frozen)."""
    def one(b, x0):
        return _solve_hat(apply_A, area, data, b, x0, tol, maxiter)
    if x0_pert_b is None:
        return jax.vmap(lambda b: one(b, None))(b_pert_b)
    return jax.vmap(one)(b_pert_b, x0_pert_b)


def solve_with_vcycle_batch_checked(*, ss, ii, jj, area, n_size, n, k, apply_A,
                                    b_pert_b, x0_pert_b, b_norm_b, b_round_b, tol,
                                    maxiter, options, cache, tag, stage=None):
    """Batched :func:`solve_with_vcycle` with its gate decided per lane.

    All lanes share one setup (``_prepare_vcycle_data``) and are solved
    together by :func:`_solve_hat_batch`. The gate is that of
    solve_with_vcycle, per lane: a non-finite right-hand side fails; the
    solution is accepted at ``max(tol, _PRECISION_FLOOR * eps)`` or when
    ``b_pert`` is at its rounding level (``b_norm_b <= _RHS_ROUNDOFF_FLOOR *
    b_round_b``, variant b); otherwise this lane alone gets one warm-started
    retry at tol/10 (the single-lane ``_solve_hat``), the better iterate is
    kept, and if it still misses the lane fails. ``b_norm_b``/``b_round_b``
    come from ``_stage_solve.stage_rhs_batch`` together with ``b_pert_b``.

    Returns ``(x_b, records, errors)``: perturbations (B, N), one info dict
    per lane (keys as solve_with_vcycle's info; None for a failed lane) and
    ``{lane: SolverNotConvergedError}``. The caller decides whether to raise.
    Replaces solve_with_vcycle_batch (Simon), which had no gate and
    recompiled its CG loop on every call; that one stays until the LatLon
    batch path is switched (plan step S3.3).
    """
    import math

    from ._stage_solve import _RHS_ROUNDOFF_FLOOR
    from .utils import _PRECISION_FLOOR, SolverNotConvergedError

    k = float(k)
    data = _prepare_vcycle_data(
        ss=ss, ii=ii, jj=jj, area=area, n_size=n_size, n=n, k=k,
        options=options, cache=cache, tag=tag, stage=stage)
    if not isinstance(apply_A, Partial):
        apply_A = Partial(apply_A)  # a pytree for jit; recompiles per call
    area_j = jnp.asarray(np.asarray(area, dtype=np.float64))

    x_b, rel_b, its_b = _solve_hat_batch(apply_A, area_j, data, b_pert_b, x0_pert_b,
                                         tol, maxiter)
    rel_b, its_b = np.asarray(rel_b), np.asarray(its_b)
    b_norm_b, b_round_b = np.asarray(b_norm_b), np.asarray(b_round_b)
    accept = max(tol, _PRECISION_FLOOR * float(jnp.finfo(b_pert_b.dtype).eps))

    records, errors = [], {}
    for t in range(b_pert_b.shape[0]):
        details = [f"tag={tag}", f"n={n}",
                   f"stage={stage}" if stage is not None else "stage=none", f"k={k}",
                   f"lane={t}"]
        if not math.isfinite(b_norm_b[t]):
            errors[t] = SolverNotConvergedError(
                "V-cycle-preconditioned CG: the right-hand side is not finite, "
                "which happens when the input data contains NaN or inf -- or when "
                "the filter scale k does. Replace non-finite values (e.g. with 0) "
                "before filtering.", details)
            records.append(None)
            continue
        roundoff_rhs = bool(b_norm_b[t] <= _RHS_ROUNDOFF_FLOOR * b_round_b[t])
        rel, iters, retried = float(rel_b[t]), int(its_b[t]), False
        # `not rel <= accept` rather than `rel > accept`: a NaN residual fails it.
        if not (rel <= accept or roundoff_rhs):
            first = rel
            x2, rel2, iters2 = _solve_hat(apply_A, area_j, data, b_pert_b[t], x_b[t],
                                          tol * 0.1, maxiter)
            rel2, iters, retried = float(rel2), iters + int(iters2), True
            if rel2 < rel:
                x_b, rel = x_b.at[t].set(x2), rel2
            if not rel <= accept:
                errors[t] = SolverNotConvergedError(
                    "V-cycle-preconditioned CG did not reach the requested "
                    f"tolerance (achieved {rel:.3e} > {tol:.3e})",
                    [f"first attempt: {first:.3e}", *details])
                records.append(None)
                continue
        records.append({"iters": iters, "rel": rel, "retried": retried,
                        "rhs_at_rounding": roundoff_rhs})
    return x_b, records, errors
