"""Compiled solve of one factorised filter stage (Jacobi / unpreconditioned CG).

Why this module exists
----------------------
``TriangularFilter._compute`` used to define ``apply_A`` and ``precond`` as
new closures on every call and hand them to ``jax.scipy.sparse.linalg.cg``
outside of ``jit``. JAX then dispatches the CG ``while`` loop eagerly, and the
eager-dispatch cache (``jax._src.dispatch.xla_primitive_callable``) is keyed
on the traced closures. New closures never hit that cache, so every call
recompiled the loop (~0.1 s with Jacobi on a 3e4-element mesh) and kept the
old executable alive (~4 MiB per call, measured on NESH, job 24309365).

Here the whole stage solve is one module-level function compiled with
``jax.jit``. Everything that changes between calls (matrix values for the
current k, right-hand side, diagonal) is an array *argument*; the closures are
created *inside* and are traced only when ``stage_solve`` is compiled. The
compiled function is cached on ``stage_solve`` itself plus the argument
shapes/dtypes and the static arguments, so repeated calls with new k or new
fields reuse it.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg
from jax.tree_util import Partial


# tol and maxiter are traced, not static: they only enter the CG stopping test,
# so a static value would buy nothing at run time but force a new compilation
# for every new value (e.g. a tolerance sweep).
@partial(jax.jit, static_argnames=("c1", "c2", "precond"))
def stage_solve(tts, data, ii, jj, s_diag, x0_pert, *, c1, c2, precond, tol, maxiter):
    """Solve one stage ``(I + c1*S + c2*S**2) y = tts`` in perturbation form.

    Same algorithm as the previous inline code in ``TriangularFilter._compute``:
    CG on ``A x = tts - A tts`` and ``y = tts + x``, with the approximate
    Jacobi diagonal ``1 + c1*diag(S) + c2*diag(S)**2``.

    Parameters
    ----------
    tts : jnp.ndarray, shape (N,)
        Input of this stage (output of the previous stage, or the data).
    data : jnp.ndarray, shape (nnz,)
        Values of S for the current filter scale (``ss / k**2`` per column).
    ii, jj : jnp.ndarray, shape (nnz,)
        Row and column indices of S.
    s_diag : jnp.ndarray, shape (N,)
        Diagonal of S, used for the Jacobi preconditioner.
    x0_pert : jnp.ndarray of shape (N,) or None
        Initial guess for the perturbation ``x``; None starts from zero.
    c1, c2 : float
        Stage coefficients (static: they select the compiled variant; there
        are only a few distinct values per filter order, see filter_stages).
    precond : {'jacobi', 'none'}
        CG preconditioner (static).
    tol, maxiter : float, int
        CG stopping parameters (traced: one compiled variant for all values).

    Returns
    -------
    jnp.ndarray, shape (N,)
        Output of this stage.

    Notes
    -----
    Like ``jax.scipy.sparse.linalg.cg`` itself, this reports no convergence
    status; a non-converged solve returns silently after ``maxiter``.
    """
    def matvec(x):
        return jnp.zeros_like(x).at[ii].add(data * x[jj])

    def apply_A(x):
        sx = matvec(x)
        y = x + c1 * sx
        if c2 != 0.0:  # static branch: c2 is a static argument
            y = y + c2 * matvec(sx)
        return y

    # diag(S**2) is approximated by diag(S)**2, as in the original code.
    d = 1.0 + c1 * s_diag + c2 * s_diag ** 2
    M = None if precond == "none" else (lambda r: r / d)

    b = tts - apply_A(tts)  # work with perturbations
    x, _ = cg(apply_A, b, x0=x0_pert, tol=tol, maxiter=maxiter, M=M)
    return tts + x


def apply_stage(data, ii, jj, c1, c2, x):
    """``(I + c1*S + c2*S**2) x`` with S given by the values ``data`` at (ii, jj).

    The operator of a quadratic stage for the V-cycle path. Module-level on
    purpose: ``jax.tree_util.Partial(apply_stage, data, ii, jj, c1, c2)`` is a
    pytree whose function is always this same object and whose arguments are
    traced, so the compiled V-cycle solve (``_vcycle._solve_hat``) is reused
    for every k, stage and field. As c2 is traced, there is no ``c2 != 0``
    branch (cf. stage_solve): the V-cycle only handles stages with c2 != 0.
    Same operations in the same order as the former closure in _compute.
    """
    sx = jnp.zeros_like(x).at[ii].add(data * x[jj])
    return x + c1 * sx + c2 * jnp.zeros_like(x).at[ii].add(data * sx[jj])


_RHS_ROUNDOFF_FLOOR = 100.0   # multiples of eps * || |A| |z| ||, see stage_solve_checked


def rhs_rounding_level(tts, data, ii, jj, c1, c2):
    """Rounding level of the stage right-hand side ``b = z - A z`` (z = tts):
    ``eps * ||(I + |c1||S| + |c2||S|^2)|z|||``, the size of the rounding error
    of computing ``A z``. A ``b`` within ``_RHS_ROUNDOFF_FLOOR`` times this is
    indistinguishable from rounding noise (e.g. a constant field), and its
    relative residual means nothing; see stage_solve_checked (Jacobi/none) and
    _vcycle.solve_with_vcycle (``b_round``). Variant (b), Lena 15.10. -- to be
    discussed with Simon and Kacper.
    """
    return float(jnp.finfo(jnp.asarray(tts).dtype).eps * jnp.linalg.norm(
        apply_stage(jnp.abs(data), ii, jj, abs(c1), abs(c2), jnp.abs(tts))))


def stage_record(apply_A, b, x, *, retried, iters, rhs_at_rounding):
    """One stage's entry of ``compute(..., return_info=True)``: the true
    relative residual ``||b - A x|| / ||b||`` (0 for ``b = 0``) of the stage
    system in perturbation form, whether the tol/10 retry ran, the CG
    iterations (-1 where the solver does not count them: jax's cg on the
    Jacobi/none path) and whether ``b`` was accepted at its rounding level
    (variant b; ``rel`` is meaningless then)."""
    b_norm = float(jnp.linalg.norm(b))
    rel = float(jnp.linalg.norm(b - apply_A(x))) / b_norm if b_norm > 0 else 0.0
    return {"rel": rel, "retried": bool(retried), "iters": int(iters),
            "rhs_at_rounding": bool(rhs_at_rounding)}


INFO_KEYS = ("rel", "retried", "iters", "rhs_at_rounding")


def stack_stage_info(lanes, n_stages):
    """Per-lane lists of stage records (``_compute(..., info=[])``; None for a
    lane that failed with on_fail='nan') as arrays of shape (B, n_stages),
    plus ``failed`` of shape (B,). A failed lane has rel NaN, iters -1 and
    both flags False."""
    n_lanes = len(lanes)
    out = {"rel": np.full((n_lanes, n_stages), np.nan),
           "retried": np.zeros((n_lanes, n_stages), dtype=bool),
           "iters": np.full((n_lanes, n_stages), -1, dtype=np.int64),
           "rhs_at_rounding": np.zeros((n_lanes, n_stages), dtype=bool),
           "failed": np.array([lane is None for lane in lanes], dtype=bool)}
    for t, lane in enumerate(lanes):
        if lane is None:
            continue
        # Every stage appends exactly one record; anything else is a bug.
        assert len(lane) == n_stages, (len(lane), n_stages)
        for s, rec in enumerate(lane):
            for key in INFO_KEYS:
                out[key][t, s] = rec[key]
    return out


def stage_solve_checked(tts, data, ii, jj, s_diag, x0_pert, *, c1, c2, precond,
                        tol, maxiter, verify, context, info=None):
    """:func:`stage_solve` followed by the residual gate of the package.

    ``verify`` is ``utils.verify_cg_convergence`` (origin/elements, merged
    15.10.), passed in by the caller from its own module namespace so that
    tests can replace it there (``monkeypatch.setattr(TF,
    "verify_cg_convergence", ...)``). The gate recomputes the true residual of
    this stage's system ``A x = b`` (``b = tts - A tts``, ``x = output - tts``)
    and, if it misses ``tol``, runs one warm-started retry at ``tol/10`` with
    the same operator and Jacobi diagonal, keeping the better iterate, or
    raises SolverNotConvergedError (also for a non-finite right-hand side).
    The retry runs jax's cg outside jit, i.e. it is compiled anew, but only
    when it is needed.

    Returns the output of the stage: the very array stage_solve returned when
    the gate accepts its solution (bit for bit as without the gate), else
    ``tts + x`` of the retried solution.

    ``info`` (optional list): one :func:`stage_record` is appended. It costs
    one extra operator application for the residual; the output is the same
    with or without it.
    """
    out = stage_solve(tts, data, ii, jj, s_diag, x0_pert, c1=c1, c2=c2,
                      precond=precond, tol=tol, maxiter=maxiter)
    apply_A = Partial(apply_stage, data, ii, jj, c1, c2)
    b = tts - apply_A(tts)
    # A right-hand side at the rounding level of its own computation (e.g. a
    # constant field: S 1 = 0 up to rounding) makes every *relative* residual
    # meaningless, and the gate would reject an exact solution
    # (test_vcycle_filter::test_constant_k_array_accepted after the merge).
    # Accept the stage then. The rounding level of b = z - A z is measured by
    # ||(I + |c1||S| + |c2||S|^2)|z|||, not by ||z||: for a stiff stage |A||z|
    # can exceed ||z|| by orders of magnitude. Factor 100 as _PRECISION_FLOOR
    # in utils.verify_cg_convergence. Lena 15.10. (variant b): a deliberate
    # relaxation of the gate -- TO BE DISCUSSED WITH SIMON AND KACPER, together
    # with the normalisation of the stopping test (||z|| vs ||z - A z||).
    b_round = rhs_rounding_level(tts, data, ii, jj, c1, c2)
    if float(jnp.linalg.norm(b)) <= _RHS_ROUNDOFF_FLOOR * b_round:
        if info is not None:
            info.append(stage_record(apply_A, b, out - tts, retried=False, iters=-1,
                                     rhs_at_rounding=True))
        return out          # NaN fails this comparison and goes to the gate
    d = 1.0 + c1 * s_diag + c2 * s_diag ** 2   # the Jacobi diagonal of stage_solve
    M = None if precond == "none" else (lambda r: r / d)
    x = out - tts
    x_checked = verify(apply_A, b, x, tol, maxiter, M, context)
    if info is not None:
        # verify returns x itself only when it accepts x without a retry
        # (a retry that is not better and still misses raises instead).
        info.append(stage_record(apply_A, b, x_checked, retried=x_checked is not x,
                                 iters=-1, rhs_at_rounding=False))
    # verify returns x itself when it accepts it (and when the retry was not
    # better), so the common case keeps `out` unchanged.
    return out if x_checked is x else tts + x_checked


# ------------------------------------------------------------ batch (S3.2a)
# The vmap counterparts of stage_solve / stage_solve_checked for a batch of
# fields ("lanes") that share one operator. Each is a module-level jit, so it
# is compiled once per (batch shape, static arguments) and reused for every
# k and every batch of that shape.

@partial(jax.jit, static_argnames=("c1", "c2", "precond"))
def stage_solve_batch(tts_b, data, ii, jj, s_diag, x0_pert_b, *, c1, c2, precond,
                      tol, maxiter):
    """:func:`stage_solve` for every lane of ``tts_b`` (shape (B, N)) at once
    via ``jax.vmap``; ``x0_pert_b`` is (B, N) or None. Under vmap jax's CG
    loop runs until the slowest lane has converged; finished lanes are
    frozen (no further change), they only cost the idle work."""
    def one(tts, x0):
        return stage_solve(tts, data, ii, jj, s_diag, x0, c1=c1, c2=c2,
                           precond=precond, tol=tol, maxiter=maxiter)
    if x0_pert_b is None:
        return jax.vmap(lambda tts: one(tts, None))(tts_b)
    return jax.vmap(one)(tts_b, x0_pert_b)


@jax.jit
def stage_rhs_batch(tts_b, data, ii, jj, c1, c2):
    """Per lane: the stage right-hand side ``b = z - A z`` (z = tts), its norm
    and its rounding level (as :func:`rhs_rounding_level`, here traceable).
    c1, c2 are traced: one compilation for all stages."""
    def one(tts):
        b = tts - apply_stage(data, ii, jj, c1, c2, tts)
        b_round = jnp.finfo(tts.dtype).eps * jnp.linalg.norm(apply_stage(
            jnp.abs(data), ii, jj, jnp.abs(c1), jnp.abs(c2), jnp.abs(tts)))
        return b, jnp.linalg.norm(b), b_round
    return jax.vmap(one)(tts_b)


@jax.jit
def stage_residual_batch(b_b, x_b, data, ii, jj, c1, c2):
    """Per lane: ``||b - A x||`` of the stage system."""
    return jax.vmap(lambda b, x: jnp.linalg.norm(
        b - apply_stage(data, ii, jj, c1, c2, x)))(b_b, x_b)


def stage_solve_batch_checked(tts_b, data, ii, jj, s_diag, x0_pert_b, *, c1, c2,
                              precond, tol, maxiter, verify, context):
    """:func:`stage_solve_batch` followed by the residual gate of
    :func:`stage_solve_checked`, decided per lane.

    The batched part computes, per lane, ``||b||``, the rounding level of b
    and the true residual ``||b - A x||``. A lane is accepted when b is at
    its rounding level (variant b) or when ``rel <= max(tol, 100 eps)``.
    Every other lane goes alone through ``verify`` (the package gate:
    non-finite b raises, else one warm-started retry at tol/10, keep the
    better iterate, else raise) -- the same code as the single-field path,
    run only for the few lanes that need it.

    Returns ``(out_b, records, errors)``: the stage outputs (B, N), one
    :func:`stage_record`-style dict per lane (None for a failed lane) and
    ``{lane: SolverNotConvergedError}`` for the lanes that failed. The
    caller decides whether to raise (on_fail).
    """
    from .utils import _PRECISION_FLOOR, SolverNotConvergedError

    out_b = stage_solve_batch(tts_b, data, ii, jj, s_diag, x0_pert_b, c1=c1, c2=c2,
                              precond=precond, tol=tol, maxiter=maxiter)
    b_b, b_norm, b_round = stage_rhs_batch(tts_b, data, ii, jj, c1, c2)
    res = np.asarray(stage_residual_batch(b_b, out_b - tts_b, data, ii, jj, c1, c2))
    b_norm, b_round = np.asarray(b_norm), np.asarray(b_round)
    accept = max(tol, _PRECISION_FLOOR * float(jnp.finfo(tts_b.dtype).eps))

    records, errors = [], {}
    apply_A = Partial(apply_stage, data, ii, jj, c1, c2)
    d = 1.0 + c1 * s_diag + c2 * s_diag ** 2   # the Jacobi diagonal of stage_solve
    M = None if precond == "none" else (lambda r: r / d)
    for t in range(tts_b.shape[0]):
        # `<=` fails for NaN, so a non-finite b goes to verify, which raises.
        if b_norm[t] <= _RHS_ROUNDOFF_FLOOR * b_round[t]:
            records.append({"rel": float(res[t] / b_norm[t]) if b_norm[t] > 0 else 0.0,
                            "retried": False, "iters": -1, "rhs_at_rounding": True})
            continue
        rel = res[t] / b_norm[t]
        if rel <= accept:
            records.append({"rel": float(rel), "retried": False, "iters": -1,
                            "rhs_at_rounding": False})
            continue
        x = out_b[t] - tts_b[t]
        try:
            x_checked = verify(apply_A, b_b[t], x, tol, maxiter, M, context)
        except SolverNotConvergedError as err:
            records.append(None)
            errors[t] = err
            continue
        # verify returns x itself when its own (unbatched) residual accepts
        # x after all -- the batched norm can differ in the last bits.
        retried = x_checked is not x
        if retried:
            out_b = out_b.at[t].set(tts_b[t] + x_checked)
        records.append(stage_record(apply_A, b_b[t], x_checked, retried=retried,
                                    iters=-1, rhs_at_rounding=False))
    return out_b, records, errors
