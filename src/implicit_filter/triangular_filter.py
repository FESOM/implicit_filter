from math import pi
import warnings
from typing import Tuple, Iterable

import numpy as np
import jax.numpy as jnp
from jax import vmap
import jax

jax.config.update("jax_platforms", "cpu")

from implicit_filter.utils._auxiliary import (
    R_EARTH,
    find_and_sort_edges_and_triangles,
    calculate_triangle_centers,
)
from implicit_filter.utils._fast_mesh import (
    fast_neighboring_triangles,
    fast_neighbouring_nodes,
    fast_areas,
)
from implicit_filter.utils._jax_elem_function import (
    vectorized_orient_edges,
    vectorized_calculate_dimensional_quantities,
    fast_calculate_laplacian_weights,
    fast_build_smoothing_and_metric,
    fast_assemble_from_intermediate,
)
from implicit_filter.utils._jax_function import (
    make_smooth,
    make_smat,
    make_smat_full,
    transform_mask_to_nodes,
)
from implicit_filter.utils.utils import (
    SolverNotConvergedError,
    transform_attribute,
    filter_stages,
    get_gamma,
    verify_cg_convergence,
    apply_deprecated_gpu_argument,
)
from jax.scipy.sparse.linalg import cg
from implicit_filter.filter import Filter
from jax.tree_util import Partial
from implicit_filter.utils._stage_solve import (
    apply_stage, rhs_rounding_level, stack_stage_info, stage_solve_checked)


class TriangularFilter(Filter):
    """
    A class for filtering data using JAX for generic triangular meshes.
    Extends the base Filter class.

    Attributes:
    -----------
    _elem_area : Optional[jnp.ndarray]
        Area of each element in the mesh.
    _area : Optional[jnp.ndarray]
        Area of each node's neighborhood in the mesh.
    _ne_pos : Optional[jnp.ndarray]
        Connectivity matrix representing neighboring elements for each node.
    _ne_num : Optional[jnp.ndarray]
        Number of neighboring elements for each node.
    _dx : Optional[jnp.ndarray]
        X-component of the derivative of P1 basis functions.
    _dy : Optional[jnp.ndarray]
        Y-component of the derivative of P1 basis functions.
    _ss : Optional[jnp.ndarray]
        Non-zero entries of the sparse matrix.
    _ii : Optional[jnp.ndarray]
        Row indices of non-zero entries.
    _jj : Optional[jnp.ndarray]
        Column indices of non-zero entries.
    _n2d : int
        Total number of nodes in the mesh.
    _full : bool
        Flag indicating whether to use the full matrix.
    _mask_n: Optional[jnp.ndarray]
        Mask of valid elements in the mesh.
        For example it can land mask.


    Methods:
    --------
    compute_velocity(n: int, k: float, ux: np.ndarray, vy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Compute filtered velocity components (u, v) using implicit filtering.
    Compute(n: int, k: float, data: np.ndarray) -> np.ndarray:
        Compute filtered data using implicit filtering.
    Prepare(n2d: int, e2d: int, tri: np.ndarray, xcoord: np.ndarray, ycoord: np.ndarray, meshtype: str,
            cartesian: bool, cyclic_length: float, full: bool = False):
        Prepare the filter for a specific mesh.

    """

    def __init__(self, *initial_data, **kwargs):
        """
        Initialize the Triangular filter instance.

        Parameters:
        -----------
        *initial_data : positional arguments
            Positional arguments passed to the base class constructor.
        **kwargs : keyword arguments
            Keyword arguments passed to the base class constructor.
        """

        super().__init__(*initial_data, **kwargs)
        # Transform to JAX array
        jx = lambda ar: jnp.array(ar)
        bl = lambda ar: bool(ar)
        it = lambda ar: int(ar)
        st = lambda ar: str(ar)

        transform_attribute(self, "_elem_area", jx, None)
        transform_attribute(self, "_area", jx, None)
        transform_attribute(self, "_ne_pos", jx, None)
        transform_attribute(self, "_en_pos", jx, None)
        transform_attribute(self, "_ne_num", jx, None)
        transform_attribute(self, "_dx", jx, None)
        transform_attribute(self, "_dy", jx, None)

        transform_attribute(self, "_ss", jx, None)
        transform_attribute(self, "_ii", jx, None)
        transform_attribute(self, "_jj", jx, None)
        transform_attribute(self, "_ss_e", jx, None)
        transform_attribute(self, "_ii_e", jx, None)
        transform_attribute(self, "_jj_e", jx, None)
        transform_attribute(self, "_mask_n", jx, None)

        transform_attribute(self, "_n2d", it, 0)
        transform_attribute(self, "_e2d", it, 0)
        transform_attribute(self, "_full", bl, False)

    def _resolve_target(self, length: int, on: str | None) -> bool:
        """
        Decide whether data of the given length lives on elements or nodes.

        Parameters
        ----------
        length : int
            Length of the data array.
        on : {'nodes', 'elements', None}
            Explicit placement. ``None`` infers it from the length, which is
            ambiguous when the mesh has as many elements as nodes.

        Returns
        -------
        bool
            True if the data is on elements.
        """
        if on is None:
            return length == self._e2d
        if on == "elements":
            if length != self._e2d:
                raise ValueError(
                    f"data length {length} does not match the element count "
                    f"{self._e2d} implied by on='elements'"
                )
            return True
        if on == "nodes":
            if length != self._n2d:
                raise ValueError(
                    f"data length {length} does not match the node count "
                    f"{self._n2d} implied by on='nodes'"
                )
            return False
        raise ValueError(
            f"on={on!r} is not valid; expected 'nodes', 'elements' or None"
        )

    def _compute(self, n, kl, ttu, gamma=2.0, x0=None, tol=1e-6, maxiter=150000,
                 is_elem=None, info=None) -> np.ndarray:
        """
        Solve the implicit filter system, stage by stage.

        For n >= 3 the operator ``I + gamma*S**n`` is factorised into stages of
        order <= 2 (Danilov et al. 2024); see
        :func:`implicit_filter.utils.utils.filter_stages`. Each stage solves
        ``(I + c1*S + c2*S**2) x = b`` in perturbation form, and the output of
        one stage is the input of the next. For n = 1, 2 there is a single
        stage and this reduces to the original single-system formula.

        ``info`` (optional list, S3.1b): each stage appends one record
        (:func:`implicit_filter.utils._stage_solve.stage_record` keys); the
        result is the same with or without it.
        """
        # jax_enable_x64 is on, so Smat1_diag below (built from a bare
        # jnp.zeros, no dtype) is float64 regardless of ttu's dtype; solving
        # in float64 throughout avoids a float32 apply_A silently meeting a
        # float64 preconditioner mid-CG, which jax's while_loop rejects as a
        # carry dtype mismatch. Cast back to the caller's dtype on return.
        input_dtype = np.asarray(ttu).dtype

        kl_arg = kl  # pre-broadcast value; the V-cycle path needs a scalar k
        if is_elem is None:
            is_elem = (len(ttu) == self._e2d)
        if is_elem and self._ss_e is None:
            raise ValueError("Filter was not prepared with filter_elements=True")

        n_size = self._e2d if is_elem else self._n2d
        ss = self._ss_e if is_elem else self._ss
        ii = self._ii_e if is_elem else self._ii
        jj = self._jj_e if is_elem else self._jj

        if isinstance(kl, (float, int, np.number)):
            kl = np.ones(ttu.shape) * kl

        scaling_vector = 1.0 / np.square(kl)
        data = ss * scaling_vector[jj]

        diag_mask = ii == jj
        Smat1_diag = jnp.zeros(n_size).at[ii[diag_mask]].add(data[diag_mask])

        stages = filter_stages(n, gamma)
        use_vcycle = self.get_preconditioner() == "vcycle"


        # float64 whatever the input dtype (see the note at input_dtype; the
        # float32 -> float64 upcast is exact). A single dtype also means that
        # stage_solve compiles once, not once per input dtype.
        tts = jnp.array(ttu, dtype=jnp.float64)
        for (c1, c2) in stages:
            # Plain Python floats: they are static arguments of stage_solve
            # (part of its cache key). filter_stages computes them with the
            # same arithmetic on every call, so the values -- and the key --
            # are identical from call to call.
            c1, c2 = float(c1), float(c2)

            # A warm start only has a meaningful shape for a single-stage
            # solve; with several stages the caller's x0 refers to the final
            # field, not to this stage's intermediate solution.
            x0_pert = (None if (x0 is None or len(stages) > 1)
                       else (jnp.array(x0, dtype=jnp.float64) - tts))

            # Per-stage preconditioner choice: a linear stage (c2 == 0) stays
            # cheap for Jacobi even at large filter scales, while a quadratic
            # stage is biharmonic-conditioned and is where the V-cycle pays
            # off. Measured on a 15k-node mesh at L = 1000 km: 154 Jacobi
            # iterations for the linear stage of n = 3 against 5443 for the
            # quadratic one.
            if use_vcycle and c2 != 0.0:
                from implicit_filter.utils._vcycle import (
                    solve_with_vcycle, validate_scalar_k)

                # A Partial of the module-level apply_stage instead of a
                # per-call closure: the compiled V-cycle solve is then reused
                # for every k, stage and field (data, c1, c2 are traced; see
                # _vcycle._solve_hat).
                apply_A = Partial(apply_stage, data, ii, jj, c1, c2)

                ttw = tts - apply_A(tts)  # Work with perturbations
                sol = solve_with_vcycle(
                    ss=ss, ii=ii, jj=jj,
                    area=self._elem_area if is_elem else self._area,
                    n_size=n_size, n=n, stage=(c1, c2),
                    k=validate_scalar_k(kl_arg),
                    apply_A=apply_A, b_pert=ttw, x0_pert=x0_pert,
                    tol=tol, maxiter=maxiter, options=self.preconditioner_options,
                    cache=self.vcycle_cache, tag="elem" if is_elem else "node",
                    b_round=rhs_rounding_level(tts, data, ii, jj, c1, c2),
                    return_info=info is not None)
                if info is not None:
                    sol, stage_info = sol
                    info.append(stage_info)
                tts = sol + tts  # add the perturbation back; input of the next stage
            else:
                # Compiled once per (system shape, c1, c2, preconditioner,
                # x0_pert None or array) and reused for every k, tol, maxiter
                # and every field; see
                # utils/_stage_solve.py for why this replaces the inline
                # closures. Like jax's cg it reports no convergence status
                # (the former `code` check could never trigger: info is None).
                # Residual gate per stage (verify_cg_convergence of
                # origin/elements; looked up in this module so tests can
                # patch it): retry at tol/10, else SolverNotConvergedError.
                tts = stage_solve_checked(
                    tts, data, ii, jj, Smat1_diag, x0_pert,
                    c1=c1, c2=c2,
                    precond="none" if self.get_preconditioner() == "none" else "jacobi",
                    tol=tol, maxiter=maxiter, verify=verify_cg_convergence,
                    context="Solver has not converged without metric terms",
                    info=info)

        return np.array(tts, dtype=input_dtype)

    def _compute_batch_loop(self, n, kl, ttu, gamma=2.0, x0=None, tol=1e-6,
                            maxiter=150000, is_elem=None, on_fail="raise",
                            return_info=False):
        """
        Batch of fields through the single-field path, one field at a time.

        Every field (lane) of ``ttu`` is solved by :meth:`_compute`, so each
        result is bit for bit what ``compute`` returns for that field alone:
        same residual gate per stage, same retry, same compiled solves (no
        recompilation across lanes). Nothing runs in parallel across lanes;
        this is the reference for a vmap-based batch and the low-memory way
        to batch (plan step S3.1, Lena 16.10.).

        Parameters
        ----------
        ttu : np.ndarray, shape (B, n_size)
            Lanes, already flattened by :meth:`compute`.
        x0 : np.ndarray, shape (B, n_size), optional
            Warm start per lane (see :meth:`_compute`).
        on_fail : {'raise', 'nan'}
            What a lane that cannot be filtered does -- a lane with NaN/inf
            in its data, or one whose solve misses the tolerance after the
            retry. 'raise': SolverNotConvergedError naming the lane(s).
            'nan': the lane is returned as NaN and one RuntimeWarning lists
            all such lanes; the other lanes are unaffected.
        return_info : bool
            Also return the per-stage records of every lane, stacked by
            :func:`implicit_filter.utils._stage_solve.stack_stage_info`.

        Returns
        -------
        np.ndarray, shape (B, n_size)
            Or ``(out, info)`` with ``return_info``: info arrays of shape
            (B, n_stages), ``failed`` of shape (B,).
        """
        ttu = np.asarray(ttu)
        n_lanes = ttu.shape[0]
        bad = self._check_batch_input(ttu, on_fail)

        nan_lane = np.full(ttu.shape[1:], np.nan, dtype=np.result_type(ttu.dtype, np.float32))
        bad_set = set(bad.tolist())
        results, failed, lane_infos = [], [], []
        for t in range(n_lanes):
            if t in bad_set:            # on_fail == 'nan' here
                results.append(nan_lane)
                failed.append(t)
                lane_infos.append(None)
                continue
            lane_info = [] if return_info else None
            try:
                results.append(self._compute(
                    n, kl, ttu[t], gamma=gamma, x0=None if x0 is None else x0[t],
                    tol=tol, maxiter=maxiter, is_elem=is_elem, info=lane_info))
            except SolverNotConvergedError as err:
                if on_fail == "raise":
                    raise SolverNotConvergedError(
                        f"batch lane {t} of {n_lanes}: {err}",
                        [f"lane={t}", *err.errors]) from err
                results.append(nan_lane)
                failed.append(t)
                lane_info = None        # drop the records of stages before the failure
            lane_infos.append(lane_info)

        self._warn_failed_lanes(failed, n_lanes)
        if return_info:
            return np.stack(results), stack_stage_info(lane_infos, len(filter_stages(n, gamma)))
        return np.stack(results)

    @staticmethod
    def _check_batch_input(ttu, on_fail):
        """Indices of lanes with NaN/inf in ``ttu`` (B, n_size); raises
        SolverNotConvergedError for on_fail='raise'.

        Checked for all lanes before solving any of them: a NaN found in
        lane 900 should not cost the solves of lanes 0-899. NaN in model
        output usually marks land or points below the bottom; such points
        belong in the filter's mask, and levels with different masks need
        different operators (one filter instance per level).
        """
        n_lanes = ttu.shape[0]
        bad = np.flatnonzero(~np.isfinite(ttu).reshape(n_lanes, -1).all(axis=1))
        if bad.size and on_fail == "raise":
            raise SolverNotConvergedError(
                f"{bad.size} of {n_lanes} batch lanes contain NaN or inf "
                f"(lanes {bad[:10].tolist()}{' ...' if bad.size > 10 else ''}). "
                "Replace non-finite values (e.g. with 0) before filtering and use "
                "the mask to exclude those points. If they mark points below the "
                "bottom, the lanes (depth levels) differ in their mask and cannot "
                "share one operator: filter each level with its own filter "
                "instance, prepared with that level's mask.",
                [f"lanes={bad.tolist()}"])
        return bad

    @staticmethod
    def _warn_failed_lanes(failed, n_lanes):
        """One RuntimeWarning listing the lanes set to NaN (on_fail='nan')."""
        if failed:
            warnings.warn(
                f"{len(failed)} of {n_lanes} batch lanes could not be filtered and "
                f"were set to NaN (on_fail='nan'): lanes {failed[:10]}"
                f"{' ...' if len(failed) > 10 else ''}",
                RuntimeWarning, stacklevel=4)

    def _compute_batch(self, n, kl, ttu, gamma=2.0, x0=None, tol=1e-6, maxiter=150000,
                       is_elem=None, on_fail="raise", return_info=False, chunk_size=None):
        """
        Batch of fields solved together via ``jax.vmap`` (batch_mode='vmap',
        plan step S3.2a, 16.10.; replaces Simon's vmap version, which had no
        residual gate and recompiled its CG loop on every call).

        Same contract as :meth:`_compute_batch_loop` (lanes (B, n_size),
        ``on_fail``, ``return_info``), but each stage is solved for all lanes
        of a chunk at once by compiled, vmapped solves
        (:func:`~implicit_filter.utils._stage_solve.stage_solve_batch_checked`,
        :func:`~implicit_filter.utils._vcycle.solve_with_vcycle_batch_checked`).
        The residual gate is decided per lane; only lanes that miss the
        tolerance are retried, one by one, with the single-field code.
        Results agree with the loop to rounding, not bit for bit (batched
        reductions).

        chunk_size : int, optional
            At most this many lanes are solved together (memory: every lane
            holds its own CG and V-cycle vectors). None: all at once. A last,
            smaller chunk is a new array shape and compiles once more.
        """
        ttu = np.asarray(ttu)
        n_lanes = ttu.shape[0]
        bad = self._check_batch_input(ttu, on_fail)
        step = n_lanes if chunk_size is None else int(chunk_size)

        outs, lane_infos, errors = [], [], {}
        for start in range(0, n_lanes, step):
            stop = min(start + step, n_lanes)
            skip = np.zeros(stop - start, dtype=bool)
            skip[bad[(bad >= start) & (bad < stop)] - start] = True
            out_c, recs_c, errs_c = self._compute_vmap_chunk(
                n, kl, ttu[start:stop], gamma=gamma,
                x0=None if x0 is None else x0[start:stop], tol=tol, maxiter=maxiter,
                is_elem=is_elem, skip=skip)
            outs.append(out_c)
            lane_infos += recs_c
            errors.update({start + t: err for t, err in errs_c.items()})

        if errors and on_fail == "raise":
            t = min(errors)
            err = errors[t]
            raise SolverNotConvergedError(
                f"batch lane {t} of {n_lanes}: {err}", [f"lane={t}", *err.errors]) from err
        failed = sorted(set(bad.tolist()) | set(errors))
        self._warn_failed_lanes(failed, n_lanes)
        out = np.concatenate(outs)
        if return_info:
            return out, stack_stage_info(lane_infos, len(filter_stages(n, gamma)))
        return out

    def _compute_vmap_chunk(self, n, kl, ttu, gamma, x0, tol, maxiter, is_elem, skip):
        """One chunk of :meth:`_compute_batch`: the stage loop of
        :meth:`_compute` with every stage solved for all lanes at once.

        ``skip`` (bool per lane): lanes already known to fail (non-finite
        input). They, and lanes that fail in a stage, ride along as zero
        fields (b = 0 is accepted at once) and come back as NaN.
        Returns ``(out, records, errors)``: (B, n_size) in the input dtype
        (float if a lane failed), one list of stage records per lane (None
        if failed) and ``{lane: SolverNotConvergedError}`` for lanes that
        failed in a stage.
        """
        from implicit_filter.utils._stage_solve import (
            stage_rhs_batch, stage_solve_batch_checked)
        from implicit_filter.utils._vcycle import (
            solve_with_vcycle_batch_checked, validate_scalar_k)

        # float64 inside, cast back on return, as in _compute.
        input_dtype = ttu.dtype
        kl_arg = kl  # pre-broadcast value; the V-cycle path needs a scalar k
        if is_elem and self._ss_e is None:
            raise ValueError("Filter was not prepared with filter_elements=True")
        n_size = self._e2d if is_elem else self._n2d
        ss = self._ss_e if is_elem else self._ss
        ii = self._ii_e if is_elem else self._ii
        jj = self._jj_e if is_elem else self._jj

        if isinstance(kl, (float, int, np.number)):
            kl = np.ones(n_size) * kl
        scaling_vector = 1.0 / np.square(kl)
        data = ss * scaling_vector[jj]
        diag_mask = ii == jj
        Smat1_diag = jnp.zeros(n_size).at[ii[diag_mask]].add(data[diag_mask])

        stages = filter_stages(n, gamma)
        use_vcycle = self.get_preconditioner() == "vcycle"
        failed = skip.copy()
        records = [None if f else [] for f in failed]
        errors = {}

        tts = jnp.array(np.where(failed[:, None], 0.0, ttu), dtype=jnp.float64)
        for (c1, c2) in stages:
            c1, c2 = float(c1), float(c2)   # static in stage_solve_batch, as in _compute
            # Warm start only for a single-stage solve, as in _compute.
            x0_pert = (None if (x0 is None or len(stages) > 1)
                       else (jnp.array(x0, dtype=jnp.float64) - tts))
            if use_vcycle and c2 != 0.0:
                apply_A = Partial(apply_stage, data, ii, jj, c1, c2)
                ttw, b_norm, b_round = stage_rhs_batch(tts, data, ii, jj, c1, c2)
                sol, recs, errs = solve_with_vcycle_batch_checked(
                    ss=ss, ii=ii, jj=jj,
                    area=self._elem_area if is_elem else self._area,
                    n_size=n_size, n=n, stage=(c1, c2), k=validate_scalar_k(kl_arg),
                    apply_A=apply_A, b_pert_b=ttw, x0_pert_b=x0_pert,
                    b_norm_b=b_norm, b_round_b=b_round, tol=tol, maxiter=maxiter,
                    options=self.preconditioner_options, cache=self.vcycle_cache,
                    tag="elem" if is_elem else "node")
                tts = sol + tts
            else:
                tts, recs, errs = stage_solve_batch_checked(
                    tts, data, ii, jj, Smat1_diag, x0_pert, c1=c1, c2=c2,
                    precond="none" if self.get_preconditioner() == "none" else "jacobi",
                    tol=tol, maxiter=maxiter, verify=verify_cg_convergence,
                    context="Solver has not converged without metric terms")
            for t in range(len(failed)):
                if failed[t]:
                    continue
                if t in errs:
                    failed[t], errors[t], records[t] = True, errs[t], None
                else:
                    records[t].append(recs[t])
            if failed.any():
                # A failed lane must not feed garbage into the next stage.
                tts = tts.at[np.flatnonzero(failed)].set(0.0)

        out = np.array(tts, dtype=input_dtype)
        if failed.any():
            out = out.astype(np.result_type(input_dtype, np.float32))
            out[failed] = np.nan
        return out, records, errors

    def _compute_full(self, n, kl, ttuv, gamma=2.0, x0=None, tol=1e-5,
                      maxiter=150000) -> np.ndarray:
        # See _compute's note: Smat1_diag is float64 regardless of ttuv's
        # dtype (jax_enable_x64 is on), so the solve runs in float64
        # throughout to avoid a carry dtype mismatch; cast back on return.
        input_dtype = np.asarray(ttuv).dtype

        if n > 2:
            raise NotImplementedError(
                "Full metric filtering is currently only implemented for n=1 "
                "and n=2. Please use full=False for n>=3.")
        if self.get_preconditioner() == "vcycle":
            raise NotImplementedError(
                "The V-cycle preconditioner does not support the coupled "
                "metric-terms system (full=True); its block structure needs "
                "a separate symmetry analysis. Use set_preconditioner('jacobi').")
        if isinstance(kl, (float, int, np.number)):
            kl = np.ones(2 * self._n2d) * kl

        scaling_vector = 1.0 / np.square(kl)
        data = self._ss * scaling_vector[self._jj]

        def apply_A(x):
            y = x
            for _ in range(n):
                y = jnp.zeros_like(x).at[self._ii].add(data * y[self._jj])
            return x + gamma * y

        diag_mask = self._ii == self._jj
        Smat1_diag = jnp.zeros(2 * self._n2d).at[self._ii[diag_mask]].add(data[diag_mask])
        approx_diag_Smat = 1.0 + gamma * (Smat1_diag ** n)

        def precond(x):
            return x / approx_diag_Smat

        ttuv = jnp.array(ttuv, dtype=jnp.float64)
        ttw = ttuv - apply_A(ttuv)  # Work with perturbations
        x0_pert = None if x0 is None else (jnp.array(x0, dtype=jnp.float64) - ttuv)

        tts, code = cg(apply_A, ttw, x0=x0_pert, tol=tol, maxiter=maxiter, M=precond)
        if code is not None and code != 0:
            raise SolverNotConvergedError(
                "Solver has not converged with metric terms",
                [f"output code with code: {code}"],
            )
        tts = verify_cg_convergence(
            apply_A, ttw, tts, tol, maxiter, precond,
            "Solver has not converged with metric terms")

        tts += ttuv
        return np.array(tts, dtype=input_dtype)

    def compute_velocity(
        self, n: int, k: float | np.ndarray, ux: np.ndarray, vy: np.ndarray,
        ux0: np.ndarray | None = None, vy0: np.ndarray | None = None,
        on: str | None = None, *, highpass: bool = True,
        gamma: float | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply filter to velocity components on triangular mesh.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : float | np.ndarray
            Filter wavelength in spatial units.
            Float can be passed to be applied for entire mesh or array with scales for each node.
            Size of the array must match the size of the input data
        ux : np.ndarray
            Eastward velocity component.
        vy : np.ndarray
            Northward velocity component.
        ux0 : np.ndarray | None
            Initial guess for ux.
        vy0 : np.ndarray | None
            Initial guess for vy.
        on : {'nodes', 'elements'}, optional
            Where the data lives. Inferred from length by default; pass it
            explicitly on a mesh with as many elements as nodes.
        highpass : bool, optional
            Whether to use high-pass filtering. Sets gamma (2.0 vs 0.5) unless
            gamma is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma value. If None, derived from highpass. Default None.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Filtered velocity components (ux_filt, vy_filt).

        Raises
        ------
        ValueError
            If filter order n < 1, or if ``on`` is unrecognised or disagrees
            with the length of the input.
        SolverNotConvergedError
            If linear solver fails to converge.
        """
        if n < 1:
            raise ValueError("Filter order must be positive")
        g = get_gamma(highpass, gamma)

        uxn = ux
        vyn = vy

        is_elem = self._resolve_target(len(uxn), on)
        if is_elem and self._full:
            raise ValueError("Coupled full metric filtering not supported for elements. Please use full=False or switch to nodal filtering.")

        if self._full and not is_elem:
            uv0 = np.concatenate((ux0, vy0)) if ux0 is not None and vy0 is not None else None
            ttuv = self._compute_full(n, k, np.concatenate((uxn, vyn)), gamma=g, x0=uv0)
            return ttuv[0 : self._n2d], ttuv[self._n2d : 2 * self._n2d]
        else:
            ttu = self._compute(n, k, uxn, gamma=g, x0=ux0, is_elem=is_elem)
            ttv = self._compute(n, k, vyn, gamma=g, x0=vy0, is_elem=is_elem)
            return ttu, ttv

    def compute(self, n: int, k: float | np.ndarray, data: np.ndarray,
                x0: np.ndarray | None = None, on: str | None = None, *,
                highpass: bool = True, gamma: float | None = None,
                on_fail: str = "raise", return_info: bool = False,
                batch_mode: str = "loop", chunk_size: int | None = None):
        """
        Apply filter to scalar field on triangular mesh.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : float | np.ndarray
            Filter wavelength in spatial units.
            Float can be passed to be applied for entire mesh or array with scales for each node.
            Size of the array must match the size of one field, (n_size,); for
            a batch the same k applies to every field.
        data : np.ndarray
            Scalar field values. Either a single field, shape (n_size,), or a
            batch of fields with any number of leading axes, shape
            (..., n_size) -- e.g. (time, n_size), (depth, n_size) or
            (time, depth, n_size). How a batch is solved is set by
            ``batch_mode`` (default: field by field, each result equal to
            that of :meth:`compute` on the single field). All fields of a batch share
            ONE operator, i.e. the mesh and mask given to :meth:`prepare`:
            depth levels whose wet area differs (bathymetry) need one filter
            instance per level, prepared with that level's mask. Batching is
            not available together with full metric filtering (`full=True`
            in :meth:`prepare`) on nodes.
        x0 : np.ndarray | None
            Initial guess for the solver. Same shape as `data`.
        on : {'nodes', 'elements'}, optional
            Where the data lives. By default this is inferred from the
            trailing size of ``data``, which is ambiguous on a mesh with as
            many elements as nodes; pass it explicitly to remove the
            ambiguity.
        highpass : bool, optional
            Whether to use high-pass filtering. Sets gamma (2.0 vs 0.5) unless
            gamma is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma value. If None, derived from highpass. Default None.
        on_fail : {'raise', 'nan'}, optional
            Batches only: what a field that cannot be filtered (NaN/inf in its
            data, or no convergence after the retry) does. 'raise' (default):
            SolverNotConvergedError naming the field's flat index. 'nan': that
            field is returned as NaN, with one RuntimeWarning listing all
            such fields. A single field always raises.
        batch_mode : {'loop', 'vmap'}, optional
            Batches only. 'loop' (default): field by field through the
            single-field path (:meth:`_compute_batch_loop`); every result is
            bit for bit that of :meth:`compute` on the single field, memory
            as for one field. 'vmap': each stage solved for all fields at
            once (:meth:`_compute_batch`); agrees with 'loop' to rounding.
            Which one is faster depends on mesh size and device (to be
            measured; on a GPU, vmap can use idle capacity on small meshes).
        chunk_size : int, optional
            batch_mode='vmap' only: at most this many fields are solved
            together, to bound memory (each field holds its own solver
            vectors). Default None: all at once.
        return_info : bool, optional
            Also return solver diagnostics (default False; the filtered
            field is the same either way). Costs one extra operator
            application per Jacobi stage and field.

        Returns
        -------
        np.ndarray
            Filtered scalar field(s), same shape as `data`.
        dict
            Only with ``return_info=True``, as ``(field, info)``. With
            ``lead = data.shape[:-1]`` (``()`` for a single field) and S the
            number of filter stages (1 for n <= 2, 2 for n = 3, 4):
            ``rel`` (lead + (S,), float): true relative residual
            ``||b - A x|| / ||b||`` of each stage system; ``retried``
            (bool): the tol/10 retry ran; ``iters`` (int): CG iterations of
            a V-cycle stage, -1 where jax's cg does not count them
            (Jacobi/none); ``rhs_at_rounding`` (bool): the stage's
            right-hand side was at its rounding level and accepted without
            the residual test (``rel`` is meaningless then); ``failed``
            (lead, bool): field set to NaN by ``on_fail='nan'`` (its
            ``rel`` is NaN, ``iters`` -1).

        Raises
        ------
        ValueError
            If filter order n < 1, if ``data`` is a scalar, if ``x0`` or
            ``k`` do not match the shape of ``data`` or of one field, if
            ``on_fail`` is unrecognised, if ``on`` is unrecognised or
            disagrees with the trailing size of ``data``, or if a batch or
            ``return_info`` is requested together with full metric filtering
            (nodes or elements).
        SolverNotConvergedError
            If a solve does not converge or the data is not finite (for a
            batch only with ``on_fail='raise'``).
        """
        if n < 1:
            raise ValueError("Filter order must be positive")
        if on_fail not in ("raise", "nan"):
            raise ValueError(f"on_fail={on_fail!r} is not valid; expected 'raise' or 'nan'")
        if batch_mode not in ("loop", "vmap"):
            raise ValueError(f"batch_mode={batch_mode!r} is not valid; expected 'loop' or 'vmap'")
        if chunk_size is not None and (int(chunk_size) != chunk_size or chunk_size < 1):
            raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")
        g = get_gamma(highpass, gamma)

        data = np.asarray(data)
        if data.ndim == 0:
            raise ValueError(f"data must be shaped (n_size,) or (..., n_size), got {data.shape}")
        batched = data.ndim >= 2

        is_elem = self._resolve_target(data.shape[-1], on)
        if is_elem and self._full:
            raise ValueError("Coupled full metric filtering not supported for elements. Please use full=False or switch to nodal filtering.")

        if self._full and not is_elem:
            if return_info:
                raise ValueError(
                    "return_info is not available with full metric filtering "
                    "(full=True in prepare()).")
            if batched:
                raise ValueError(
                    "Batch filtering is not supported together with full metric "
                    "filtering (full=True in prepare()); call compute() once per "
                    "field, or use full=False."
                )
            return np.array(self._compute_full(n, k, data, gamma=g, x0=x0))

        if not batched:
            if not return_info:
                return np.array(self._compute(n, k, data, gamma=g, x0=x0, is_elem=is_elem))
            records = []
            out = np.array(self._compute(n, k, data, gamma=g, x0=x0, is_elem=is_elem,
                                         info=records))
            # One lane of shape (1, S) -> (S,), failed -> ().
            return out, {key: v[0] for key, v in
                         stack_stage_info([records], len(filter_stages(n, g))).items()}

        # Batch: all leading axes become one lane axis, restored on return.
        n_size = data.shape[-1]
        if np.ndim(k) != 0 and np.shape(k) != (n_size,):
            raise ValueError(
                f"k must be a scalar or shaped ({n_size},) -- one value per point, "
                f"shared by all fields of the batch -- got shape {np.shape(k)}")
        x0_lanes = None
        if x0 is not None:
            x0 = np.asarray(x0)
            if x0.shape != data.shape:
                raise ValueError(f"x0 must have the shape of data {data.shape}, got {x0.shape}")
            x0_lanes = x0.reshape(-1, n_size)
        lanes = data.reshape(-1, n_size)
        if batch_mode == "loop":
            res = self._compute_batch_loop(n, k, lanes, gamma=g, x0=x0_lanes,
                                           is_elem=is_elem, on_fail=on_fail,
                                           return_info=return_info)
        else:
            res = self._compute_batch(n, k, lanes, gamma=g, x0=x0_lanes,
                                      is_elem=is_elem, on_fail=on_fail,
                                      return_info=return_info, chunk_size=chunk_size)
        if not return_info:
            return res.reshape(data.shape)
        out, info = res
        lead = data.shape[:-1]
        return out.reshape(data.shape), {key: v.reshape(lead + v.shape[1:])
                                         for key, v in info.items()}

    def prepare(
        self,
        n2d: int,
        e2d: int,
        tri: np.ndarray,
        xcoord: np.ndarray,
        ycoord: np.ndarray,
        meshtype: str = "r",
        cartesian: bool = True,
        cyclic_length: float = 360.0 * pi / 180.0,
        full: bool = False,
        mask: np.ndarray | None = None,
        gpu: bool = False,
        filter_elements: bool = False,
        elem_weights: str = "equilateral",
    ):
        """
        Prepare filter for a specific triangular mesh.

        The ``gpu`` argument is deprecated: ``gpu=True`` forwards to
        :meth:`set_backend`; call that directly instead.

        Computes mesh topology, geometric properties, and assembles the filter
        operator matrix. Must be called before any filtering operations.

        Parameters
        ----------
        n2d : int
            Number of nodes in the mesh.
        e2d : int
            Number of elements in the mesh.
        tri : np.ndarray
            Element connectivity matrix (e2d x 3) of node indices.
        xcoord : np.ndarray
            X-coordinates of mesh nodes (degrees).
        ycoord : np.ndarray
            Y-coordinates of mesh nodes (degrees).
        meshtype : str, optional
            Coordinate handling: 'm' for metric coordinates, 'r' for lon/lat in
            degrees projected onto the plane (cyclic correction, default), or
            's' for lon/lat in degrees with per-triangle tangent-plane
            geometry -- required for global meshes that include the poles,
            e.g. reduced Gaussian grids. Like 'r', 's' is second-order
            accurate in the triangle size; what it adds is the absence of the
            lon/lat projection's polar and date-line degeneracies. 's'
            requires ``cartesian=False`` and does not support
            ``filter_elements``. Note that the metric terms of ``full=True``
            use ``Mt = tan(lat) / R``, which grows without bound towards the
            poles, so the coupled vector system is ill-conditioned there on
            any spherical mesh, 's' included.
        cartesian : bool, optional
            True for Cartesian coordinates, False for spherical.
        cyclic_length : float, optional
            Cyclic domain length in radians (default: 2π).
        full : bool, optional
            True to include metric terms in operator (default: False).
        mask : np.ndarray, optional
            Element mask where True indicates ocean (default: all ocean).
        gpu : bool, optional
            Deprecated; ``gpu=True`` forwards to :meth:`set_backend`
            ("gpu"). Select the backend with :meth:`set_backend` instead.
        filter_elements : bool, optional
            True to assemble filter operators for elements in addition to nodes (default: False).
        elem_weights : {'equilateral', 'geometric'}, optional
            Weighting used for the element (triangle) Laplacian. Ignored unless
            ``filter_elements=True``.

            - ``'equilateral'`` (default): fixed ``-sqrt(3)/elem_area``
              off-diagonal. This is the finite-volume coefficient
              ``edge_length/centroid_distance`` evaluated for an equilateral
              triangle, so it depends only on cell area and ignores cell shape.
              This is the historical behaviour and is kept as the default so
              that existing results remain reproducible.
            - ``'geometric'``: uses the per-edge weights actually computed from
              the mesh geometry. Identical to ``'equilateral'`` on an
              equilateral mesh; more accurate on anisotropic or graded meshes.

        Raises
        ------
        ValueError
            If ``elem_weights`` is not one of the supported schemes.

        Notes
        -----
        Coordinates are expected in degrees while cyclic_length is in radians.
        The mask is converted to nodal representation where True indicates land.
        """
        if elem_weights not in ("equilateral", "geometric"):
            raise ValueError(
                f"Unknown elem_weights {elem_weights!r}; "
                "expected 'equilateral' or 'geometric'"
            )
        if meshtype not in ("m", "r", "s"):
            raise ValueError(
                f"Unknown meshtype {meshtype!r}; expected 'm' (metric "
                "coordinates), 'r' (lon/lat in degrees, planar projection) or "
                "'s' (lon/lat in degrees, spherical tangent-plane geometry)"
            )
        if meshtype == "s" and cartesian:
            raise ValueError(
                "meshtype='s' evaluates the geometry on the sphere; "
                "cartesian=True contradicts it. Use meshtype='r' for planar "
                "lon/lat meshes."
            )
        if meshtype == "s" and filter_elements:
            raise NotImplementedError(
                "filter_elements=True is not available for meshtype='s': the "
                "element (triangle-centre) operator's edge geometry is only "
                "implemented for the planar projections 'm' and 'r'. Prepare "
                "with filter_elements=False and filter data on the nodes."
            )
        # Forwarded after the argument checks above so that a rejected call
        # leaves the process-wide JAX platform alone, and before any array is
        # created so the selection can still take effect.
        apply_deprecated_gpu_argument(self, gpu)
        # NOTE: xcoord & ycoord are in degrees, but cyclic_length is in radians
        self._n2d = n2d
        self._e2d = e2d
        self._full = full

        if mask is None:
            mask = np.ones(e2d, dtype=np.bool_)
        ne_num, ne_pos = fast_neighboring_triangles(n2d, e2d, tri)
        nn_num, nn_pos = fast_neighbouring_nodes(n2d, tri, ne_num, ne_pos)
        area, elem_area, dx, dy, Mt = fast_areas(
            n2d,
            e2d,
            tri,
            xcoord,
            ycoord,
            ne_num,
            ne_pos,
            meshtype,
            cartesian,
            cyclic_length,
            mask,
        )

        self._elem_area = jnp.array(elem_area)
        self._dx = jnp.array(dx)
        self._dy = jnp.array(dy)
        jMt = jnp.array(Mt)
        jnn_num = jnp.array(nn_num)
        jnn_pos = jnp.array(nn_pos)
        jtri = jnp.array(tri)
        self._en_pos = jnp.array(tri.T)  # element positions in terms of nodes
        self._ne_num = jnp.array(ne_num)
        self._ne_pos = jnp.array(ne_pos)
        self._area = jnp.array(area)

        self._mask_n = jnp.array(mask)

        self._mask_n = transform_mask_to_nodes(
            self._mask_n, self._ne_pos, self._ne_num, self._n2d
        )
        self._mask_n = jnp.where(self._mask_n > 0.5, 1.0, 0.0).astype(
            bool
        )  # Where there's ocean

        smooth, metric = make_smooth(
            jMt,
            self._elem_area,
            self._dx,
            self._dy,
            jnn_num,
            jnn_pos,
            jtri,
            n2d,
            e2d,
            full,
        )

        smooth = vmap(lambda n: smooth[:, n] / self._area[n])(jnp.arange(0, n2d)).T
        metric = vmap(lambda n: metric[:, n] / self._area[n])(jnp.arange(0, n2d)).T

        self._ss, self._ii, self._jj = (
            make_smat_full(jnn_pos, jnn_num, smooth, metric, n2d, int(jnp.sum(jnn_num)))
            if full
            else make_smat(jnn_pos, jnn_num, smooth, n2d, int(jnp.sum(jnn_num)))
        )

        ## Set rows (and columns!) of smooth where (node) mask is 0 (land) to 0: This enforces a Neumann BC
        #   i.e. Set _ss = 0 where mask_n[_ii] = 0 && mask_n[_jj] = 0
        # AFW
        # Create a mask where both _ii and _jj are not 0
        if full:
            mask_sp = jnp.logical_and(
                self._mask_n[self._ii % n2d], self._mask_n[self._jj % n2d]
            )
        else:
            mask_sp = jnp.logical_and(self._mask_n[self._ii], self._mask_n[self._jj])

        self._ss = self._ss[mask_sp]
        self._ii = self._ii[mask_sp]
        self._jj = self._jj[mask_sp]

        if filter_elements:
            edges, edge_tri, ed2d_in = find_and_sort_edges_and_triangles(n2d, nn_num, nn_pos, ne_num, ne_pos)
            tcenter = calculate_triangle_centers(e2d, tri, xcoord, ycoord, meshtype, cyclic_length)
            if meshtype == 'm':
                edges, edge_tri = vectorized_orient_edges(edges.shape[1], edges, edge_tri, tcenter, xcoord, ycoord)
                edge_dxdy, edge_cross_dxdy = vectorized_calculate_dimensional_quantities(edges.shape[1], ed2d_in, edges, edge_tri, tcenter, xcoord, ycoord)
            else:
                # Fall back to original for spherical meshes
                from implicit_filter.utils import _auxiliary
                from implicit_filter.utils._auxiliary import orient_edges, calculate_dimensional_quantities
                # Read at call time so the shared constant stays the single
                # source of truth (and remains patchable in tests).
                r_earth = _auxiliary.R_EARTH
                edges, edge_tri = orient_edges(edges.shape[1], edges, edge_tri, tcenter, xcoord, ycoord, meshtype, cyclic_length)
                edge_dxdy, edge_cross_dxdy = calculate_dimensional_quantities(edges.shape[1], ed2d_in, edges, edge_tri, tcenter, xcoord, ycoord, meshtype, cyclic_length, r_earth, cartesian)
            ee_pos, ee_num, weights, dxcell = fast_calculate_laplacian_weights(e2d, ed2d_in, edge_tri, edge_dxdy, edge_cross_dxdy)
            smooth_m, metric_m = fast_build_smoothing_and_metric(
                e2d, n2d, ee_num, ee_pos, elem_area, full, Mt, dxcell,
                weights=weights, scheme=elem_weights,
            )
            ss_e, ii_e, jj_e = fast_assemble_from_intermediate(e2d, ee_num, ee_pos, smooth_m)

            # Land cells and coast couplings were already zeroed during
            # assembly; drop the explicit zeros so the triplets stay compact
            # and land rows have no diagonal at all (v-cycle rejects
            # zero diagonal).
            keep = np.asarray(ss_e) != 0.0
            ss_e = np.asarray(ss_e)[keep]
            ii_e = np.asarray(ii_e)[keep]
            jj_e = np.asarray(jj_e)[keep]

            self._ss_e = jnp.array(ss_e)
            self._ii_e = jnp.array(ii_e)
            self._jj_e = jnp.array(jj_e)

    def compute_spectra_scalar(
        self,
        n: int,
        k: Iterable | np.ndarray,
        data: np.ndarray,
        mask: np.ndarray | None = None,
        on: str | None = None,
        *,
        highpass: bool = True,
        gamma: float | None = None,
        demean: bool = False,
    ) -> np.ndarray:
        """
        Compute power spectra for scalar field at specified wavelengths.

        If one wants to use a spatially varying filter scale, k should be
        a list of numpy arrays with size matching the input data.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : Iterable | np.ndarray
            Target wavelengths for spectral analysis.
        data : np.ndarray
            Scalar field values at mesh nodes (or elements).
        mask : np.ndarray, optional
            Boolean mask where True excludes points from spectra computation.
        on : {'nodes', 'elements'}, optional
            Where the data lives; inferred from length by default.
        highpass : bool, optional
            If True, high-pass spectrum (difference field); if False, low-pass
            spectrum (filtered field). Also sets gamma (2.0 vs 0.5) unless gamma
            is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma. If None, derived from highpass. Default None.
        demean : bool, optional
            If True, remove the area-weighted mean (computed over the analysed
            region) before computing spectra. Default False.

        Returns
        -------
        np.ndarray
            Power spectral density at wavelengths [0, k0, k1, ...]:
            [0] : area-weighted mean square of the data (the variance only
                  if the data has zero mean)
            [1:] : Variance at each wavelength k
        """
        nr = len(k)
        spectra = np.zeros(nr + 1)
        if mask is None:
            mask = np.zeros(data.shape, dtype=bool)

        is_elem = self._resolve_target(len(data), on)
        area_arr = np.array(self._elem_area) if is_elem else np.array(self._area)

        not_mask = ~mask
        selected_area = area_arr[not_mask]
        area_sum = np.sum(selected_area)

        data = data.copy()  # protect the caller's array (demean writes in place)

        if demean:
            data_mean = np.sum(selected_area * data[not_mask]) / area_sum
            data[not_mask] = data[not_mask] - data_mean

        spectra[0] = np.sum(
            selected_area * (np.square(data))[not_mask]
        ) / area_sum

        for i in range(nr):
            ttu = self.compute(n, k[i], data, on=on, highpass=highpass, gamma=gamma)

            if highpass:
                ttu -= data

            ttu[mask] = 0.0
            spectra[i + 1] = np.sum(
                selected_area * (np.square(ttu))[not_mask]
            ) / area_sum

        return spectra

    def compute_spectra_scalar_many(
        self,
        n: int,
        k: Iterable | np.ndarray,
        data: np.ndarray,
        mask: np.ndarray | None = None,
        on: str | None = None,
        *,
        highpass: bool = True,
        gamma: float | None = None,
        demean: bool = False,
        vcycle_above: float | None = None,
    ) -> np.ndarray:
        """
        Compute scalar spectra for several snapshots, wavenumber-outer.

        Same result as calling :meth:`compute_spectra_scalar` once per
        snapshot, but the loop order is reversed: the outer loop runs over
        wavenumbers, so a V-cycle setup built for one ``k`` serves every
        snapshot instead of being rebuilt for each. With the Jacobi
        preconditioner there is no setup to reuse and the order is
        irrelevant.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : Iterable | np.ndarray
            Target wavelengths for spectral analysis.
        data : np.ndarray
            Scalar field, shape ``(nt, N)`` — one row per snapshot.
        mask : np.ndarray, optional
            Boolean mask of length ``N``, True excludes a point. The same
            mask is applied to every snapshot.
        on : {'nodes', 'elements'}, optional
            Where the data lives; inferred from ``N`` by default.
        highpass, gamma, demean
            As in :meth:`compute_spectra_scalar`. ``demean`` removes the
            area-weighted mean of each snapshot separately.
        vcycle_above : float | None, optional
            If given, switch to the V-cycle preconditioner for filter scales
            ``2*pi/k > vcycle_above`` and to Jacobi below. The preconditioner
            in effect on entry is restored before returning. Measured on a
            15192-node mesh, the V-cycle starts to win at n >= 3 somewhere
            below L = 1000 (n=4, L=3500: 2.7 s against 66 s for Jacobi) and
            loses at small scales, so a threshold around 1000 is a reasonable
            starting point. Pass ``k`` sorted so the switch happens once.

        Returns
        -------
        np.ndarray
            Shape ``(nt, len(k) + 1)``. Column 0 is the total variance of
            each snapshot, columns 1.. the variance at each wavelength.
        """
        data = np.asarray(data)
        if data.ndim != 2:
            raise ValueError(
                f"data must be 2-D (nt, N); got shape {data.shape}. "
                "Use compute_spectra_scalar for a single snapshot.")
        nt, N = data.shape
        nr = len(k)

        if mask is None:
            mask = np.zeros(N, dtype=bool)
        mask = np.asarray(mask)
        if mask.shape != (N,):
            raise ValueError(
                f"mask must have shape ({N},); got {mask.shape}")

        is_elem = self._resolve_target(N, on)
        placement = "elements" if is_elem else "nodes"
        area_arr = np.array(self._elem_area) if is_elem else np.array(self._area)

        not_mask = ~mask
        selected_area = area_arr[not_mask]
        area_sum = np.sum(selected_area)

        work = data.astype(np.float64, copy=True)
        if demean:
            for t in range(nt):
                m = np.sum(selected_area * work[t][not_mask]) / area_sum
                work[t][not_mask] = work[t][not_mask] - m

        spectra = np.zeros((nt, nr + 1))
        for t in range(nt):
            spectra[t, 0] = np.sum(
                selected_area * (np.square(work[t]))[not_mask]) / area_sum

        pc_entry = self.get_preconditioner()
        try:
            for i in range(nr):
                if vcycle_above is not None:
                    scale = 2.0 * np.pi / float(np.max(k[i]))
                    want = "vcycle" if scale > vcycle_above else "jacobi"
                    if self.get_preconditioner() != want:
                        self.set_preconditioner(want)
                for t in range(nt):
                    ttu = self.compute(n, k[i], work[t], on=placement,
                                       highpass=highpass, gamma=gamma)
                    if highpass:
                        ttu -= work[t]
                    ttu[mask] = 0.0
                    spectra[t, i + 1] = np.sum(
                        selected_area * (np.square(ttu))[not_mask]) / area_sum
        finally:
            if self.get_preconditioner() != pc_entry:
                self.set_preconditioner(pc_entry)

        return spectra

    def compute_spectra_velocity(
        self,
        n: int,
        k: Iterable | np.ndarray,
        ux: np.ndarray,
        vy: np.ndarray,
        mask: np.ndarray | None = None,
        on: str | None = None,
        *,
        highpass: bool = True,
        gamma: float | None = None,
        demean: bool = False,
    ) -> np.ndarray:
        """
        Compute power spectra for velocity field at specified wavelengths.

        If one wants to use a spatially varying filter scale, k should be
        a list of numpy arrays with size matching the input data.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : Iterable | np.ndarray
            Target wavelengths for spectral analysis.
        ux : np.ndarray
            Eastward velocity component at mesh nodes (or elements).
        vy : np.ndarray
            Northward velocity component at mesh nodes (or elements).
        mask : np.ndarray, optional
            Boolean mask where True excludes points from spectra computation.
        on : {'nodes', 'elements'}, optional
            Where the data lives; inferred from length by default.
        highpass : bool, optional
            If True, high-pass spectrum (difference field); if False, low-pass
            spectrum (filtered field). Also sets gamma (2.0 vs 0.5) unless gamma
            is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma. If None, derived from highpass. Default None.
        demean : bool, optional
            If True, remove the area-weighted mean (computed over the analysed
            region) before computing spectra. Default False.

        Returns
        -------
        np.ndarray
            Kinetic energy spectral density at wavelengths [0, k0, k1, ...]:
            [0] : area-weighted mean of u^2 + v^2 (the variance only if the
                  data has zero mean)
            [1:] : Kinetic energy at each wavelength k

        Notes
        -----
        Implements spectral decomposition:
            E(k) = <(u - u_k)**2 + (v - v_k)**2>
        where (u_k, v_k) is the filtered velocity at wavelength k.
        """
        nr = len(k)
        spectra = np.zeros(nr + 1)
        if mask is None:
            mask = np.zeros(ux.shape, dtype=bool)

        is_elem = self._resolve_target(len(ux), on)
        area_arr = np.array(self._elem_area) if is_elem else np.array(self._area)

        not_mask = ~mask
        selected_area = area_arr[not_mask]
        area_sum = np.sum(selected_area)

        unod = ux.copy()  # protect the caller's arrays (demean writes in place)
        vnod = vy.copy()

        if demean:
            ux_mean = np.sum(selected_area * unod[not_mask]) / area_sum
            vy_mean = np.sum(selected_area * vnod[not_mask]) / area_sum
            unod[not_mask] = unod[not_mask] - ux_mean
            vnod[not_mask] = vnod[not_mask] - vy_mean

        spectra[0] = np.sum(
            selected_area * (np.square(unod) + np.square(vnod))[not_mask]
        ) / area_sum

        for i in range(nr):
            ttu, ttv = self.compute_velocity(n, k[i], unod, vnod, on=on,
                                             highpass=highpass, gamma=gamma)

            if highpass:
                ttu -= unod
                ttv -= vnod

            ttu[mask] = 0.0
            ttv[mask] = 0.0

            spectra[i + 1] = np.sum(
                selected_area * (np.square(ttu) + np.square(ttv))[not_mask]
            ) / area_sum

        return spectra

    def compute_spectra_velocity_many(
        self,
        n: int,
        k: Iterable | np.ndarray,
        ux: np.ndarray,
        vy: np.ndarray,
        mask: np.ndarray | None = None,
        on: str | None = None,
        *,
        highpass: bool = True,
        gamma: float | None = None,
        demean: bool = False,
        vcycle_above: float | None = None,
    ) -> np.ndarray:
        """
        Compute velocity spectra for several snapshots, wavenumber-outer.

        See :meth:`compute_spectra_scalar_many` for the loop-order rationale
        and for ``vcycle_above``.

        Parameters
        ----------
        ux, vy : np.ndarray
            Velocity components, shape ``(nt, N)`` each.

        Returns
        -------
        np.ndarray
            Shape ``(nt, len(k) + 1)``; column 0 is the total kinetic energy
            of each snapshot.
        """
        ux = np.asarray(ux)
        vy = np.asarray(vy)
        if ux.ndim != 2 or ux.shape != vy.shape:
            raise ValueError(
                "ux and vy must both be 2-D (nt, N) and of equal shape; got "
                f"{ux.shape} and {vy.shape}")
        nt, N = ux.shape
        nr = len(k)

        if mask is None:
            mask = np.zeros(N, dtype=bool)
        mask = np.asarray(mask)
        if mask.shape != (N,):
            raise ValueError(f"mask must have shape ({N},); got {mask.shape}")

        is_elem = self._resolve_target(N, on)
        placement = "elements" if is_elem else "nodes"
        area_arr = np.array(self._elem_area) if is_elem else np.array(self._area)

        not_mask = ~mask
        selected_area = area_arr[not_mask]
        area_sum = np.sum(selected_area)

        uw = ux.astype(np.float64, copy=True)
        vw = vy.astype(np.float64, copy=True)
        if demean:
            for t in range(nt):
                mu = np.sum(selected_area * uw[t][not_mask]) / area_sum
                mv = np.sum(selected_area * vw[t][not_mask]) / area_sum
                uw[t][not_mask] = uw[t][not_mask] - mu
                vw[t][not_mask] = vw[t][not_mask] - mv

        spectra = np.zeros((nt, nr + 1))
        for t in range(nt):
            spectra[t, 0] = np.sum(
                selected_area * (np.square(uw[t]) + np.square(vw[t]))[not_mask]
            ) / area_sum

        pc_entry = self.get_preconditioner()
        try:
            for i in range(nr):
                if vcycle_above is not None:
                    scale = 2.0 * np.pi / float(np.max(k[i]))
                    want = "vcycle" if scale > vcycle_above else "jacobi"
                    if self.get_preconditioner() != want:
                        self.set_preconditioner(want)
                for t in range(nt):
                    ttu, ttv = self.compute_velocity(
                        n, k[i], uw[t], vw[t], on=placement,
                        highpass=highpass, gamma=gamma)
                    if highpass:
                        ttu -= uw[t]
                        ttv -= vw[t]
                    ttu[mask] = 0.0
                    ttv[mask] = 0.0
                    spectra[t, i + 1] = np.sum(
                        selected_area
                        * (np.square(ttu) + np.square(ttv))[not_mask]
                    ) / area_sum
        finally:
            if self.get_preconditioner() != pc_entry:
                self.set_preconditioner(pc_entry)

        return spectra

    def compute_spectra_cross_velocity(
        self,
        n: int,
        k: Iterable | np.ndarray,
        ux: np.ndarray,
        vy: np.ndarray,
        uxdis: np.ndarray,
        vydis: np.ndarray,
        mask: np.ndarray | None = None,
        on: str | None = None,
        *,
        highpass: bool = True,
        gamma: float | None = None,
        demean: bool = False,
    ) -> np.ndarray:
        """
        Compute cross-spectra between a velocity field and a diagnostic field.

        Computes the spectral covariance
            E_cross(k) = <u_k . u_dis_k + v_k . v_dis_k>
        at each filter scale k, where (u_k, v_k) and (u_dis_k, v_dis_k) are the
        filtered (high-pass or low-pass) velocity and diagnostic fields.

        If one wants to use a spatially varying filter scale, k should be
        a list of numpy arrays with size matching the input data.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : Iterable | np.ndarray
            Target wavelengths for spectral analysis.
        ux, vy : np.ndarray
            Velocity components at mesh nodes (or elements).
        uxdis, vydis : np.ndarray
            Diagnostic field components (e.g. dissipation, backscatter,
            advection) at the same locations as ux, vy.
        mask : np.ndarray, optional
            Boolean mask where True excludes points from spectra computation.
        on : {'nodes', 'elements'}, optional
            Where the data lives; inferred from length by default.
        highpass : bool, optional
            If True, high-pass cross-spectrum (difference fields); if False,
            low-pass (filtered fields). Also sets gamma (2.0 vs 0.5) unless gamma
            is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma. If None, derived from highpass. Default None.
        demean : bool, optional
            If True, remove the area-weighted mean (computed over the analysed
            region) of each field before computing cross-spectra. Default False.

        Returns
        -------
        np.ndarray
            Cross-spectral energy at wavelengths [0, k0, k1, ...]:
            [0] : Total covariance <u . u_dis + v . v_dis>
            [1:] : Covariance at each wavelength k

        Notes
        -----
        Physical interpretation: if the diagnostic field is dissipation,
        positive values indicate an energy sink at that scale; if it is a
        forcing/backscatter term, positive values indicate a source.
        """
        nr = len(k)
        spectra = np.zeros(nr + 1)
        if mask is None:
            mask = np.zeros(ux.shape, dtype=bool)

        is_elem = self._resolve_target(len(ux), on)
        area_arr = np.array(self._elem_area) if is_elem else np.array(self._area)

        not_mask = ~mask
        selected_area = area_arr[not_mask]
        area_sum = np.sum(selected_area)

        # protect callers' arrays (demean writes in place below)
        unod = ux.copy()
        vnod = vy.copy()
        udis = uxdis.copy()
        vdis = vydis.copy()

        if demean:
            for fld in (unod, vnod, udis, vdis):
                fld_mean = np.sum(selected_area * fld[not_mask]) / area_sum
                fld[not_mask] = fld[not_mask] - fld_mean

        spectra[0] = np.sum(
            selected_area * (unod * udis + vnod * vdis)[not_mask]
        ) / area_sum

        for i in range(nr):
            ttu, ttv = self.compute_velocity(n, k[i], unod, vnod, on=on,
                                             highpass=highpass, gamma=gamma)
            ttudis, ttvdis = self.compute_velocity(n, k[i], udis, vdis, on=on,
                                                   highpass=highpass, gamma=gamma)

            if highpass:
                ttu -= unod
                ttv -= vnod
                ttudis -= udis
                ttvdis -= vdis

            ttu[mask] = 0.0
            ttv[mask] = 0.0
            ttudis[mask] = 0.0
            ttvdis[mask] = 0.0

            spectra[i + 1] = np.sum(
                selected_area * (ttu * ttudis + ttv * ttvdis)[not_mask]
            ) / area_sum

        return spectra

    def compute_spectra_cross_scalar(
        self,
        n: int,
        k: Iterable | np.ndarray,
        data: np.ndarray,
        data_dis: np.ndarray,
        mask: np.ndarray | None = None,
        on: str | None = None,
        *,
        highpass: bool = True,
        gamma: float | None = None,
        demean: bool = False,
    ) -> np.ndarray:
        """
        Compute cross-spectra between a scalar field and a diagnostic scalar field.

        Computes the spectral covariance
            E_cross(k) = <data_k . data_dis_k>
        at each filter scale k, where data_k and data_dis_k are the filtered
        (high-pass or low-pass) fields.

        If one wants to use a spatially varying filter scale, k should be
        a list of numpy arrays with size matching the input data.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : Iterable | np.ndarray
            Target wavelengths for spectral analysis.
        data : np.ndarray
            Scalar field values at mesh nodes (or elements).
        data_dis : np.ndarray
            Diagnostic scalar field at the same locations as data.
        mask : np.ndarray, optional
            Boolean mask where True excludes points from spectra computation.
        on : {'nodes', 'elements'}, optional
            Where the data lives; inferred from length by default.
        highpass : bool, optional
            If True, high-pass cross-spectrum (difference fields); if False,
            low-pass (filtered fields). Also sets gamma (2.0 vs 0.5) unless gamma
            is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma. If None, derived from highpass. Default None.
        demean : bool, optional
            If True, remove the area-weighted mean (computed over the analysed
            region) of each field before computing cross-spectra. Default False.

        Returns
        -------
        np.ndarray
            Cross-spectral density at wavelengths [0, k0, k1, ...]:
            [0] : Total covariance <data . data_dis>
            [1:] : Covariance at each wavelength k
        """
        nr = len(k)
        spectra = np.zeros(nr + 1)
        if mask is None:
            mask = np.zeros(data.shape, dtype=bool)

        is_elem = self._resolve_target(len(data), on)
        area_arr = np.array(self._elem_area) if is_elem else np.array(self._area)

        not_mask = ~mask
        selected_area = area_arr[not_mask]
        area_sum = np.sum(selected_area)

        # protect callers' arrays (demean writes in place below)
        dnod = data.copy()
        ddis = data_dis.copy()

        if demean:
            for fld in (dnod, ddis):
                fld_mean = np.sum(selected_area * fld[not_mask]) / area_sum
                fld[not_mask] = fld[not_mask] - fld_mean

        spectra[0] = np.sum(
            selected_area * (dnod * ddis)[not_mask]
        ) / area_sum

        for i in range(nr):
            ttu = self.compute(n, k[i], dnod, on=on, highpass=highpass, gamma=gamma)
            ttudis = self.compute(n, k[i], ddis, on=on, highpass=highpass, gamma=gamma)

            if highpass:
                ttu -= dnod
                ttudis -= ddis

            ttu[mask] = 0.0
            ttudis[mask] = 0.0

            spectra[i + 1] = np.sum(
                selected_area * (ttu * ttudis)[not_mask]
            ) / area_sum

        return spectra