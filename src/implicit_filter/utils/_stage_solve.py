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
from jax.scipy.sparse.linalg import cg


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
