import math
import warnings
from typing import Tuple, Iterable

import numpy as np

from implicit_filter.utils._auxiliary import R_EARTH
from implicit_filter.utils._numpy_functions import (
    calculate_local_regular_neighbourhood,
    calculate_global_regular_neighbourhood,
)
from implicit_filter.filter import Filter
from implicit_filter.utils.utils import (
    SolverNotConvergedError,
    transform_attribute,
    filter_stages,
    get_gamma,
    verify_cg_convergence,
    apply_deprecated_gpu_argument,
)
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg
from jax.tree_util import Partial
from implicit_filter.utils._stage_solve import (
    apply_stage, rhs_rounding_level, stage_solve_checked)


def _offdiag_rel_asym(off_ii, off_jj, off_ss, weight, n2d):
    """Relative asymmetry of ``D @ S`` restricted to off-diagonal entries."""
    import scipy.sparse as sp

    K = sp.csr_matrix((weight[off_ii] * off_ss, (off_ii, off_jj)), shape=(n2d, n2d))
    diff = (K - K.T).tocoo()
    if diff.nnz == 0:
        return 0.0
    denom = max(np.abs(K.data).max(), 1e-300)
    return float(np.abs(diff.data).max() / denom)


def _symmetrize_stencil(ss, ii, jj, area):
    """Force ``D @ S`` to be exactly symmetric, choosing ``D`` automatically.

    Unlike :class:`TriangularFilter`'s edge-based assembly (each edge weight
    is computed once and shared, so its ``D @ S`` is symmetric to the bit),
    this class recomputes each edge's geometry independently from both
    endpoints (once from node ``n``'s perspective, once from its neighbor's).
    Those two computations agree only approximately, and how closely depends
    on the grid: a spherical grid (``cartesian=False``, zonal spacing scaled
    by cos(latitude)) is symmetric under ``D = diag(area)``; a stretched but
    unscaled tensor-product Cartesian grid (``cartesian=True``, ``hh``
    separable in x and y) is instead symmetric under ``D = diag(area**2)``
    -- each is exact for one grid family and badly wrong for the other (the
    docstring in the vcycle call sites below has the derivation). Rather
    than hardcode one, pick whichever weight already nearly-symmetrizes
    ``D @ S`` for this particular grid.

    Either way the two computations only agree to float64 roundoff
    (~1e-16 relative), and squaring the stencil for a quadratic filter stage
    amplifies that residual by orders of magnitude through cancellation, to
    the point of tripping the V-cycle preconditioner's hard symmetry gate
    (measured ~1e-3 on a plain uniform lat-lon box) even though the
    underlying geometry is symmetric. Averaging each off-diagonal pair under
    the chosen weight removes that roundoff seed at the source, before any
    stage matrix is ever formed. The diagonal is rebuilt from the
    symmetrized off-diagonals (rather than symmetrized itself) to preserve
    ``S @ ones == 0``, i.e. that a constant field is unaffected by the
    filter, and is only rebuilt for nodes that already had entries (masked
    -- land -- nodes must stay entirely absent from the stencil).

    Returns
    -------
    (ss, ii, jj, weight) : the symmetrized stencil plus the chosen ``D``
        weight (``area`` or ``area**2``), for reuse by the V-cycle call
        sites so they don't have to re-derive which one this grid needs.
    """
    import scipy.sparse as sp

    n2d = len(area)
    valid_nodes = np.unique(ii)
    diag_mask = ii == jj
    off_ii, off_jj, off_ss = ii[~diag_mask], jj[~diag_mask], ss[~diag_mask]

    area2 = np.square(area)
    weight = (area if _offdiag_rel_asym(off_ii, off_jj, off_ss, area, n2d)
                      <= _offdiag_rel_asym(off_ii, off_jj, off_ss, area2, n2d)
              else area2)

    K = sp.csr_matrix((weight[off_ii] * off_ss, (off_ii, off_jj)), shape=(n2d, n2d))
    K_sym = ((K + K.T) * 0.5).tocoo()

    sym_ii, sym_jj = K_sym.row, K_sym.col
    sym_ss = K_sym.data / weight[sym_ii]

    row_sum = np.zeros(n2d, dtype=sym_ss.dtype)
    np.add.at(row_sum, sym_ii, sym_ss)

    out_ii = np.concatenate([sym_ii, valid_nodes])
    out_jj = np.concatenate([sym_jj, valid_nodes])
    out_ss = np.concatenate([sym_ss, -row_sum[valid_nodes]])
    return out_ss, out_ii, out_jj, weight


class LatLonFilter(Filter):
    """
    Filter implementation for regular latitude-longitude grids.

    This class provides implicit filtering capabilities for data on structured
    lat-lon grids. It supports both Cartesian and spherical coordinate systems
    with configurable boundary conditions and land-sea masks.

    Parameters
    ----------
    See Filter class for inherited parameters.

    Attributes
    ----------
    _n2d : int
        Total number of grid points (nx * ny)
    _nx : int
        Number of longitude points
    _ny : int
        Number of latitude points
    _ss : np.ndarray
        Non-zero values of sparse filter matrix
    _ii : np.ndarray
        Row indices for sparse matrix entries
    _jj : np.ndarray
        Column indices for sparse matrix entries
    _area : np.ndarray
        Area associated with each grid cell

    _mask_n : np.ndarray
        Boolean mask for valid grid points (False indicates land)
    """
    # ------------------------------------------------------------------
    # V-cycle weight recovery for filters restored from disk.
    #
    # `_vcycle_weight` is produced only by `_symmetrize_stencil` during
    # `prepare()`, and `save_to_file`/`load_from_file` do not round-trip it:
    # a saved .npz carries _n2d/_nx/_ny/_ss/_ii/_jj/_area/_backend/_mask_n
    # and nothing else. A filter loaded from a cache file therefore has no
    # `_vcycle_weight`, while `set_preconditioner('vcycle')` still succeeds
    # (it only builds the pyamg hierarchy), so the failure surfaced far
    # downstream as an AttributeError on the first `compute`.
    #
    # The weight is not extra information: it is whichever of `area` or
    # `area**2` better symmetrizes `D @ S`, and that choice is recoverable
    # from the persisted stencil by re-running the comparison
    # `_symmetrize_stencil` itself makes. Recovering it beats adding it to
    # the save format, because it also repairs every cache file already on
    # disk without regenerating any of them.
    #
    # `__getattr__` runs only when normal attribute lookup FAILS, so a
    # freshly prepared filter (which assigns `_vcycle_weight` directly) never
    # reaches this path and is bit-for-bit unaffected.
    # ------------------------------------------------------------------
    def _recompute_vcycle_weight(self):
        """Re-derive the V-cycle symmetrizing weight from the stored stencil.

        Mirrors the selection in `_symmetrize_stencil` exactly. Run against
        the already-symmetrized stencil a cache file holds, the originally
        chosen weight is the one that leaves `D @ S` symmetric, so the same
        weight is selected - by a wider margin than at prepare() time, not a
        narrower one.
        """
        area = np.asarray(self._area)
        ii = np.asarray(self._ii)
        jj = np.asarray(self._jj)
        ss = np.asarray(self._ss)

        offdiag = ii != jj
        off_ii, off_jj, off_ss = ii[offdiag], jj[offdiag], ss[offdiag]
        n2d = len(area)
        area2 = np.square(area)
        return (area if _offdiag_rel_asym(off_ii, off_jj, off_ss, area, n2d)
                        <= _offdiag_rel_asym(off_ii, off_jj, off_ss, area2, n2d)
                else area2)

    # _e2d is the pre-rename name of _n2d (5e00a43: "e2d" -> "n2d", for
    # consistency with TriangularFilter). On a lat-lon grid there is only one
    # size, the number of grid points, so both names must mean the same number.
    # The rename missed NemoFilter.prepare, which still sets self._e2d, and the
    # tests (test_nemo_filter, test_solver_convergence) read filt._e2d; with
    # _n2d never set, the inherited methods reshaped to (0,). This alias keeps
    # one stored value (_n2d) under both names. Added 15.10. after merging
    # origin/elements -- to be reported to Simon.
    @property
    def _e2d(self):
        return self._n2d

    @_e2d.setter
    def _e2d(self, value):
        self._n2d = value

    def __getattr__(self, name):
        # Consulted only when the attribute is genuinely absent.
        if name == '_vcycle_weight':
            for required in ('_area', '_ii', '_jj', '_ss'):
                if required not in self.__dict__:
                    raise AttributeError(
                        f"{type(self).__name__!r} cannot rebuild '_vcycle_weight': "
                        f"{required!r} is missing too, so this object was neither "
                        f"prepared nor loaded correctly."
                    )
            weight = self._recompute_vcycle_weight()
            # cache on the instance so the recomputation happens at most once
            object.__setattr__(self, '_vcycle_weight', weight)
            return weight
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        ) 

    def __init__(self, *initial_data, **kwargs):
        super().__init__(*initial_data, **kwargs)
        it = lambda ar: int(ar)
        ar = lambda ar: np.array(ar)
        st = lambda ar: str(ar)

        # Files saved before the _e2d -> _n2d rename restore as _e2d; adopt
        # it so transform_attribute below doesn't reset _n2d to the fill value.
        if hasattr(self, "_e2d") and not hasattr(self, "_n2d"):
            self._n2d = self._e2d

        # Transform and initialize attributes with default values
        transform_attribute(self, "_n2d", it, 0)
        transform_attribute(self, "_nx", it, 0)
        transform_attribute(self, "_ny", it, 0)
        transform_attribute(self, "_ss", ar, None)
        transform_attribute(self, "_ii", ar, None)
        transform_attribute(self, "_jj", ar, None)
        transform_attribute(self, "_area", ar, None)

    def prepare(
        self,
        latitude: np.ndarray,
        longitude: np.ndarray,
        cartesian: bool = False,
        local: bool = True,
        cyclic_length: float = 2 * math.pi,
        mask: np.ndarray | None = None,
        gpu: bool = False,
    ):
        """
        Configure filter for a latitude-longitude grid.

        Computes grid topology, geometric properties, and assembles the filter
        operator matrix. Must be called before any filtering operations.

        Parameters
        ----------
        latitude : np.ndarray
            Latitude values in degrees (1D array)
        longitude : np.ndarray
            Longitude values in degrees (1D array)
        cartesian : bool, optional
            True for Cartesian coordinates, False for spherical (default)
        local : bool, optional
            True for 4-point local neighborhood, False for 8-point global (default: True)
        cyclic_length : float, optional
            Cyclic domain length in radians (default: 2π).
        mask : np.ndarray, optional
            Land-sea mask where True indicates land (default: all ocean)
        gpu : bool, optional
            Deprecated; ``gpu=True`` forwards to :meth:`set_backend`
            ("gpu"). Select the backend with :meth:`set_backend` instead.

        Notes
        -----
        - Land points are masked using Neumann boundary conditions
        """
        apply_deprecated_gpu_argument(self, gpu)
        nx = len(longitude)
        ny = len(latitude)
        n2d = nx * ny
        self._n2d = n2d
        self._nx = nx
        self._ny = ny

        xcoord = np.zeros((nx, ny))
        ycoord = xcoord.copy()

        for i in range(nx):
            ycoord[i, :] = latitude

        for i in range(ny):
            xcoord[:, i] = longitude

        xcoord = np.reshape(xcoord, [nx * ny])
        ycoord = np.reshape(ycoord, [nx * ny])

        self._mask_n = (
            np.ones(self._n2d, dtype=bool) if mask is None else mask.flatten()
        )

        if local:
            ee_pos, nza = calculate_local_regular_neighbourhood(n2d, nx, ny)
        else:
            ee_pos, nza = calculate_global_regular_neighbourhood(n2d, nx, ny)

        rad = math.pi / 180.0

        if cartesian:
            Mt = np.ones(n2d)
        else:
            Mt = np.cos(np.sum(rad * ycoord[ee_pos], axis=0) / 4.0)

        hh = np.ones((4, n2d))  # Edge lengths
        hc = np.ones((4, n2d))  # Distance to next cell centers
        r_earth = R_EARTH

        # Fill ee_pos, arrangement is W;N;E;S
        for i in range(n2d):
            if ee_pos[1, i] == i:
                hc[1, i] = rad * r_earth * (ycoord[i] - ycoord[ee_pos[3, i]])  # S
            else:
                hc[1, i] = rad * r_earth * (ycoord[ee_pos[1, i]] - ycoord[i])  # N

            if ee_pos[3, i] == i:
                hc[3, i] = rad * r_earth * (ycoord[ee_pos[1, i]] - ycoord[i])  # N
            else:
                hc[3, i] = rad * r_earth * (ycoord[i] - ycoord[ee_pos[3, i]])  # S

            if ee_pos[0, i] == i:
                hc[0, i] = rad * (xcoord[ee_pos[2, i]] - xcoord[i])  # E
            else:
                hc[0, i] = rad * (xcoord[i] - xcoord[ee_pos[0, i]])  # W

            if ee_pos[2, i] == i:
                hc[2, i] = rad * (xcoord[i] - xcoord[ee_pos[0, i]])  # W
            else:
                hc[2, i] = rad * (xcoord[ee_pos[2, i]] - xcoord[i])  # E

            if hc[0, i] > cyclic_length / 2.0:
                hc[0, i] = hc[0, i] - cyclic_length
            if hc[0, i] < -cyclic_length / 2.0:
                hc[0, i] = hc[0, i] + cyclic_length

            if hc[2, i] > cyclic_length / 2.0:
                hc[2, i] = hc[2, i] - cyclic_length
            if hc[2, i] < -cyclic_length / 2.0:
                hc[2, i] = hc[2, i] + cyclic_length

            hc[0, i] *= Mt[i] * r_earth
            hc[2, i] *= Mt[i] * r_earth

        hh[1, :] = (hc[1, :] + hc[3, :]) / 2
        hh[3, :] = (hc[1, :] + hc[3, :]) / 2
        hh[0, :] = (hc[0, :] + hc[2, :]) / 2
        hh[2, :] = (hc[0, :] + hc[2, :]) / 2

        area = hh[3, :] * hh[2, :]

        ss = np.zeros(nza, dtype="float")
        ii = np.zeros(nza, dtype="int")
        jj = np.zeros(nza, dtype="int")

        nn = 0
        for n in range(n2d):
            no = nn
            for m in range(4):
                if ee_pos[m, n] != n and self._mask_n[ee_pos[m, n]] != 0:
                    nn += 1
                    # print(f"nn: {nn} m: {m} n: {n}")
                    ss[nn] = (hc[m, n] / hh[m, n]) / area[n]
                    ii[nn] = n
                    jj[nn] = ee_pos[m, n]

            ii[no] = n
            jj[no] = n
            ss[no] = -np.sum(ss[no : nn + 1])
            nn += 1

        self._ss = ss
        self._ii = ii
        self._jj = jj
        self._area = area

        # Create a mask where both _ii and _jj are not 0
        mask_sp = np.logical_and(self._mask_n[ii], self._mask_n[jj])

        self._ss = self._ss[mask_sp]
        self._ii = self._ii[mask_sp]
        self._jj = self._jj[mask_sp]

        self._ss, self._ii, self._jj, self._vcycle_weight = _symmetrize_stencil(
            self._ss, self._ii, self._jj, self._area
        )



    def _compute(
        self,
        n: int,
        k: float | np.ndarray,
        data: np.ndarray,
        gamma: float = 2.0,
        x0: np.ndarray | None = None,
        maxiter: int = 150_000,
        tol: float = 1e-6,
        info: list | None = None,
    ) -> np.ndarray:
        """
        Solve the implicit filter system, stage by stage.

        For n >= 3 the operator ``I + gamma*S**n`` is factorised into stages of
        order <= 2 (Danilov et al. 2024); see
        :func:`implicit_filter.utils.utils.filter_stages`. Each stage solves
        ``(I + c1*S + c2*S**2) x = b`` in perturbation form, and the output of
        one stage is the input of the next. For n = 1, 2 there is a single
        stage and this reduces to the original single-system formula.

        ``filter_stages`` only factorises n = 1, 2, 3, 4; unlike the
        pre-staging implementation, arbitrary n is no longer supported (this
        matches :meth:`TriangularFilter._compute`'s constraint, taken on for
        the same reason: it's the staged factorisation that keeps CG's
        condition number bounded at higher order).

        ``info`` (optional list, S3.3b): each stage appends one record
        (:func:`implicit_filter.utils._stage_solve.stage_record` keys); the
        result is the same with or without it.
        """
        # jax_enable_x64 is on, so Smat1_diag below (built from a bare
        # jnp.zeros, no dtype) is float64 regardless of data's dtype; solving
        # in float64 throughout avoids a float32 apply_A silently meeting a
        # float64 preconditioner mid-CG, which jax's while_loop rejects as a
        # carry dtype mismatch. Cast back to the caller's dtype on return.
        input_dtype = np.asarray(data).dtype

        k_arg = k  # pre-broadcast value; the V-cycle path needs a scalar k
        if isinstance(k, (float, int, np.number)):
            k = np.ones(self._n2d) * k

        scaling_vector = -1.0 / np.square(k)
        data_smat1 = self._ss * scaling_vector[self._jj]

        diag_mask = self._ii == self._jj
        Smat1_diag = jnp.zeros(self._n2d).at[self._ii[diag_mask]].add(data_smat1[diag_mask])

        stages = filter_stages(n, gamma)
        use_vcycle = self.get_preconditioner() == "vcycle"

        tts = jnp.array(data, dtype=jnp.float64)
        for (c1, c2) in stages:
            # Plain Python floats: static arguments of stage_solve (part of
            # its cache key), identical from call to call (as in
            # TriangularFilter._compute).
            c1, c2 = float(c1), float(c2)

            # A warm start only has a meaningful shape for a single-stage
            # solve; with several stages the caller's x0 refers to the final
            # field, not to this stage's intermediate solution.
            x0_pert = (None if (x0 is None or len(stages) > 1)
                       else (jnp.array(x0, dtype=jnp.float64) - tts))

            # Per-stage preconditioner choice: mirrors TriangularFilter's
            # rationale -- a linear stage (c2 == 0) stays cheap for Jacobi,
            # while a quadratic stage is where the V-cycle pays off.
            if use_vcycle and c2 != 0.0:
                from implicit_filter.utils._vcycle import (
                    solve_with_vcycle, validate_scalar_k)

                # A Partial of the module-level apply_stage instead of a
                # per-call closure: the compiled V-cycle solve is reused for
                # every k, stage and field (as in TriangularFilter._compute).
                apply_A = Partial(apply_stage, data_smat1, self._ii, self._jj, c1, c2)
                ttw = tts - apply_A(tts)  # Work with perturbations

                # The lat-lon stencil is assembled negative-semidefinite (the
                # solve scales by -1/k^2), so the PSD-convention stencil is -S.
                # The symmetrizing weight is area for a spherical grid
                # (zonal spacing scaled by cos(latitude), breaking the
                # separable-tensor-product assumption below) but area^2 for a
                # stretched, unscaled Cartesian tensor grid (hh separable in
                # x and y) -- each is exact for one family and badly wrong
                # for the other, so prepare() picks whichever nearly
                # symmetrizes D @ S for this grid and caches it as
                # self._vcycle_weight (see _symmetrize_stencil). prepare()
                # also symmetrizes D @ S once at assembly time under that
                # weight: it is only exact to float64 roundoff otherwise
                # (each edge is computed independently from both endpoints),
                # and that residual gets amplified by orders of magnitude
                # when S is squared for a quadratic filter stage. (Curvilinear
                # grids such as NEMO's ORCA are not tensor-product; their
                # stencil is structurally asymmetric under any diagonal
                # weight and the V-cycle setup rejects them.)
                sol = solve_with_vcycle(
                    ss=-np.asarray(self._ss), ii=self._ii, jj=self._jj,
                    area=self._vcycle_weight,
                    n_size=int(self._n2d), n=n, stage=(c1, c2),
                    k=validate_scalar_k(k_arg), apply_A=apply_A,
                    b_pert=ttw, x0_pert=x0_pert, tol=tol, maxiter=maxiter,
                    options=self.preconditioner_options,
                    cache=self.vcycle_cache, tag="latlon",
                    b_round=rhs_rounding_level(tts, data_smat1, self._ii, self._jj, c1, c2),
                    return_info=info is not None)
                if info is not None:
                    sol, stage_info = sol
                    info.append(stage_info)
                tts = sol + tts  # add the perturbation back; input of the next stage
            else:
                # Compiled once per (system shape, c1, c2, preconditioner,
                # x0_pert None or array) and reused for every k, tol, maxiter
                # and field; same arithmetic as the former closures (see
                # utils/_stage_solve.py). Like jax's cg it reports no
                # convergence status (the former `code` check could never
                # trigger: info is None).
                # Residual gate per stage (verify_cg_convergence of
                # origin/elements; looked up in this module so tests can
                # patch it): retry at tol/10, else SolverNotConvergedError.
                tts = stage_solve_checked(
                    tts, data_smat1, self._ii, self._jj, Smat1_diag, x0_pert,
                    c1=c1, c2=c2,
                    precond="none" if self.get_preconditioner() == "none" else "jacobi",
                    tol=tol, maxiter=maxiter, verify=verify_cg_convergence,
                    context="Solver has not converged without metric terms",
                    info=info)

        return np.array(tts, dtype=input_dtype)

    def _compute_batch_loop(self, n, k, ttu, gamma=2.0, x0=None, maxiter=150_000,
                            tol=1e-6, on_fail="raise", return_info=False):
        """
        batch_mode='loop': lanes ``ttu`` (B, n2d) one by one through
        :meth:`_compute`, each result bit for bit that of a single-field call.
        The batch logic (input check, on_fail, info) is
        :meth:`Filter._batch_loop`, shared with TriangularFilter (S3.3b).
        """
        def solve_lane(field, x0_lane, info):
            return self._compute(n, k, field, gamma=gamma, x0=x0_lane, maxiter=maxiter,
                                 tol=tol, info=info)
        return self._batch_loop(solve_lane, len(filter_stages(n, gamma)), np.asarray(ttu),
                                x0, on_fail, return_info)

    def _compute_batch(self, n, k, ttu, gamma=2.0, x0=None, maxiter=150_000, tol=1e-6,
                       on_fail="raise", return_info=False, chunk_size=None):
        """
        batch_mode='vmap': lanes ``ttu`` (B, n2d) solved together, chunk by
        chunk, by :meth:`_compute_vmap_chunk` (S3.3b, 16.10.; replaces
        Simon's vmap version, which had no residual gate and recompiled its
        CG loop on every call). The batch logic (chunks, on_fail, info) is
        :meth:`Filter._batch_vmap`, shared with TriangularFilter.
        """
        def solve_chunk(ttu_c, x0_c, skip):
            return self._compute_vmap_chunk(n, k, ttu_c, gamma=gamma, x0=x0_c,
                                            maxiter=maxiter, tol=tol, skip=skip)
        return self._batch_vmap(solve_chunk, len(filter_stages(n, gamma)), np.asarray(ttu),
                                x0, on_fail, return_info, chunk_size)

    def _compute_vmap_chunk(self, n, k, ttu, gamma, x0, maxiter, tol, skip):
        """One chunk of :meth:`_compute_batch`: the stage loop of
        :meth:`_compute` with every stage solved for all lanes at once
        (as TriangularFilter._compute_vmap_chunk, with the lat-lon operator:
        values ``ss * (-1/k^2)``, V-cycle on the PSD stencil ``-ss`` with
        ``_vcycle_weight``, see the notes in :meth:`_compute`).

        ``skip`` (bool per lane): lanes already known to fail (non-finite
        input). They, and lanes that fail in a stage, ride along as zero
        fields (b = 0 is accepted at once) and come back as NaN.
        Returns ``(out, records, errors)`` as Filter._batch_vmap expects.
        """
        from implicit_filter.utils._stage_solve import (
            stage_rhs_batch, stage_solve_batch_checked)
        from implicit_filter.utils._vcycle import (
            solve_with_vcycle_batch_checked, validate_scalar_k)

        # float64 inside, cast back on return, as in _compute.
        input_dtype = ttu.dtype
        k_arg = k  # pre-broadcast value; the V-cycle path needs a scalar k
        if isinstance(k, (float, int, np.number)):
            k = np.ones(self._n2d) * k
        scaling_vector = -1.0 / np.square(k)
        data_smat1 = self._ss * scaling_vector[self._jj]
        diag_mask = self._ii == self._jj
        Smat1_diag = jnp.zeros(self._n2d).at[self._ii[diag_mask]].add(data_smat1[diag_mask])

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
                apply_A = Partial(apply_stage, data_smat1, self._ii, self._jj, c1, c2)
                ttw, b_norm, b_round = stage_rhs_batch(tts, data_smat1, self._ii, self._jj,
                                                       c1, c2)
                sol, recs, errs = solve_with_vcycle_batch_checked(
                    ss=-np.asarray(self._ss), ii=self._ii, jj=self._jj,
                    area=self._vcycle_weight, n_size=int(self._n2d), n=n, stage=(c1, c2),
                    k=validate_scalar_k(k_arg), apply_A=apply_A, b_pert_b=ttw,
                    x0_pert_b=x0_pert, b_norm_b=b_norm, b_round_b=b_round, tol=tol,
                    maxiter=maxiter, options=self.preconditioner_options,
                    cache=self.vcycle_cache, tag="latlon")
                tts = sol + tts
            else:
                tts, recs, errs = stage_solve_batch_checked(
                    tts, data_smat1, self._ii, self._jj, Smat1_diag, x0_pert, c1=c1, c2=c2,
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

    def compute(self, n: int, k: float | np.ndarray, data: np.ndarray, x0: np.ndarray | None = None, *,
                highpass: bool = True, gamma: float | None = None, on_fail: str = "raise",
                return_info: bool = False, batch_mode: str = "loop",
                chunk_size: int | None = None):
        """
        Apply filter to scalar field(s) on lat-lon grid.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : float | np.ndarray
            Filter wavelength in spatial units. A float applies to the whole
            grid; an array gives one value per grid point, shaped (nx, ny) or
            flat (n2d,) = (nx*ny,), and is shared by all fields of a batch.
        data : np.ndarray
            Scalar field values on the grid: a single field, shape (nx, ny),
            or a batch with any number of leading axes, shape (..., nx, ny)
            -- e.g. (time, nx, ny) or (time, depth, nx, ny). How a batch is
            solved is set by ``batch_mode``. All fields of a batch share ONE
            operator, i.e. the grid and mask given to :meth:`prepare`: depth
            levels whose wet area differs (bathymetry) need one filter
            instance per level, prepared with that level's mask.
        x0 : np.ndarray | None
            Initial guess for the solver. Same shape as `data`.
        highpass : bool, optional
            Whether to use high-pass filtering. Sets gamma (2.0 vs 0.5) unless
            gamma is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma value. If None, derived from highpass. Default None.
        on_fail, batch_mode, chunk_size, return_info
            As in :meth:`TriangularFilter.compute`: what a field that cannot
            be filtered does in a batch ('raise' or 'nan'); 'loop' (default,
            each result bit for bit that of the single field) or 'vmap'
            (all fields of a chunk at once); at most ``chunk_size`` fields
            per vmap chunk; also return solver diagnostics ``(field, info)``
            with arrays of shape lead + (S,) and ``failed`` of shape lead.

        Returns
        -------
        np.ndarray
            Filtered scalar field(s), same shape as `data`; with
            ``return_info`` as ``(field, info)``.

        Raises
        ------
        ValueError
            If filter order n < 1, if `data` isn't shaped (nx, ny) or
            (..., nx, ny), if ``k`` or ``x0`` do not fit, or if ``on_fail``,
            ``batch_mode`` or ``chunk_size`` are invalid.
        SolverNotConvergedError
            If a solve does not converge or the data is not finite (for a
            batch only with ``on_fail='raise'``).
        """
        if n < 1:
            raise ValueError("Filter order must be positive")
        self._check_batch_args(on_fail, batch_mode, chunk_size)
        g = get_gamma(highpass, gamma)

        data = np.asarray(data)
        grid_shape = (self._nx, self._ny)
        if data.ndim < 2 or data.shape[-2:] != grid_shape:
            raise ValueError(
                f"data must be shaped {grid_shape} or (..., *{grid_shape}), got {data.shape}")
        # k per point: _compute indexes it with flat stencil indices, so a
        # (nx, ny) array (which used to fail there) is flattened here.
        if np.ndim(k) != 0:
            if np.shape(k) not in (grid_shape, (self._n2d,)):
                raise ValueError(
                    f"k must be a scalar or shaped {grid_shape} or ({self._n2d},) -- one "
                    f"value per grid point, shared by all fields -- got shape {np.shape(k)}")
            k = np.reshape(k, self._n2d)

        if data.shape == grid_shape:
            x0_flat = np.reshape(x0, self._n2d) if x0 is not None else None
            field = np.reshape(data, self._n2d)
            if not return_info:
                return np.reshape(self._compute(n, k, field, gamma=g, x0=x0_flat), grid_shape)
            records = []
            out = np.reshape(self._compute(n, k, field, gamma=g, x0=x0_flat, info=records),
                             grid_shape)
            return out, self._single_info(records, len(filter_stages(n, g)))

        # Batch: all leading axes become one lane axis, restored on return
        # (Filter._filter_lanes, shared with TriangularFilter).
        if batch_mode == "loop":
            def solve(lanes, x0_lanes):
                return self._compute_batch_loop(n, k, lanes, gamma=g, x0=x0_lanes,
                                                on_fail=on_fail, return_info=return_info)
        else:
            def solve(lanes, x0_lanes):
                return self._compute_batch(n, k, lanes, gamma=g, x0=x0_lanes,
                                           on_fail=on_fail, return_info=return_info,
                                           chunk_size=chunk_size)
        return self._filter_lanes(data, x0, grid_shape, solve, return_info)

    def compute_velocity(
        self, n: int, k: float | np.ndarray, ux: np.ndarray, vy: np.ndarray, ux0: np.ndarray | None = None,
        vy0: np.ndarray | None = None, *, highpass: bool = True, gamma: float | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply filter to velocity components on lat-lon grid.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : float | np.ndarray
            Filter wavelength in spatial units.
            Float can be passed to be applied for entire mesh or array with scales for each node.
            Size of the array must match the size of the input data
        ux : np.ndarray
            Eastward velocity component (shape: (nx, ny)).
        vy : np.ndarray
            Northward velocity component (shape: (nx, ny)).
        ux0 : np.ndarray | None
            Initial guess for ux.
        vy0 : np.ndarray | None
            Initial guess for vy.
        highpass : bool, optional
            Whether to use high-pass filtering. Sets gamma (2.0 vs 0.5) unless
            gamma is given explicitly. Default True.
        gamma : float | None, optional
            Explicit gamma value. If None, derived from highpass. Default None.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Filtered velocity components (ux_filt, vy_filt) each with shape (nx, ny).

        Raises
        ------
        ValueError
            If filter order n < 1.
        """
        if n < 1:
            raise ValueError("Filter order must be positive")
        g = get_gamma(highpass, gamma)

        ux0_flat = np.reshape(ux0, self._n2d) if ux0 is not None else None
        vy0_flat = np.reshape(vy0, self._n2d) if vy0 is not None else None

        return (
            np.reshape(
                self._compute(n, k, np.reshape(ux, self._n2d), gamma=g, x0=ux0_flat), (self._nx, self._ny)
            ),
            np.reshape(
                self._compute(n, k, np.reshape(vy, self._n2d), gamma=g, x0=vy0_flat), (self._nx, self._ny)
            ),
        )

    def compute_spectra_scalar(
        self,
        n: int,
        k: Iterable | np.ndarray,
        data: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute power spectra for scalar field at specified wavelengths.

        If one want's to use spatialy varying filter scale, k should be
        list of numpy arrays with size mathing the input data.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : Iterable | np.ndarray
            Target wavelengths for spectral analysis.
        data : np.ndarray
            Scalar field values on grid (shape: (nx, ny)).
        mask : np.ndarray, optional
            Boolean mask where True excludes points from spectra computation.

        Returns
        -------
        np.ndarray
            Power spectral density at wavelengths [0, k0, k1, ...]:
            [0] : area-weighted mean square of the data (the variance only
                  if the data has zero mean)
            [1:] : Variance at each wavelength k
        """
        nr = len(k)
        tt = np.reshape(data, self._n2d)
        spectra = np.zeros(nr + 1)
        if mask is None:
            mask: np.ndarray = np.zeros(tt.shape, dtype=bool)

        not_mask = ~mask
        selected_area = self._area[not_mask]

        spectra[0] = np.sum(selected_area * (np.square(tt))[not_mask]) / np.sum(
            selected_area
        )

        x0 = None
        for i in range(nr):
            ttu = self._compute(n, k[i], tt, x0=x0)
            x0 = ttu
            
            ttu_diff = ttu - tt
            ttu_diff[mask] = 0.0
            spectra[i + 1] = np.sum(
                selected_area * (np.square(ttu_diff))[not_mask]
            ) / np.sum(selected_area)

        return spectra

    def compute_spectra_velocity(
        self,
        n: int,
        k: Iterable | np.ndarray,
        ux: np.ndarray,
        vy: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Compute power spectra for velocity field at specified wavelengths.

        If one want's to use spatialy varying filter scale, k should be
        list of numpy arrays with size mathing the input data.

        Parameters
        ----------
        n : int
            Filter order (must be positive).
        k : Iterable | np.ndarray
            Target wavelengths for spectral analysis.
        ux : np.ndarray
            Eastward velocity component (shape: (nx, ny)).
        vy : np.ndarray
            Northward velocity component (shape: (nx, ny)).
        mask : np.ndarray, optional
            Boolean mask where True excludes points from spectra computation.

        Returns
        -------
        np.ndarray
            Kinetic energy spectral density at wavelengths [0, k0, k1, ...]:
            [0] : area-weighted mean of u^2 + v^2 (the variance only if the
                  data has zero mean)
            [1:] : Kinetic energy at each wavelength k
        """

        nr = len(k)
        unod = np.reshape(ux, self._n2d)
        vnod = np.reshape(vy, self._n2d)

        spectra = np.zeros(nr + 1)
        if mask is None:
            mask = np.zeros(unod.shape, dtype=bool)

        not_mask = ~mask
        selected_area = self._area[not_mask]
        spectra[0] = np.sum(
            selected_area * (np.square(unod) + np.square(vnod))[not_mask]
        ) / np.sum(selected_area)

        ux0, vy0 = None, None
        for i in range(nr):
            ttu = self._compute(n, k[i], unod, x0=ux0)
            ttv = self._compute(n, k[i], vnod, x0=vy0)
            ux0, vy0 = ttu, ttv

            ttu_diff = ttu - unod
            ttv_diff = ttv - vnod

            ttu_diff[mask] = 0.0
            ttv_diff[mask] = 0.0

            spectra[i + 1] = np.sum(
                selected_area * (np.square(ttu_diff) + np.square(ttv_diff))[not_mask]
            ) / np.sum(selected_area)

        return spectra

    # --------------------------------------------- spectra of many fields (S4b)
    def _spectra_many_setup(self, fields, mask, demean, on_fail, batch_mode, chunk_size):
        """Shared preparation of the two ``*_many`` methods: fields (each
        (..., nx, ny), at least one leading axis) as float64 lanes (nt, n2d),
        the flat mask and the area weights, demeaned per lane if asked."""
        grid = (self._nx, self._ny)
        if fields[0].ndim < 3 or any(f.shape != fields[0].shape for f in fields) \
                or fields[0].shape[-2:] != grid:
            raise ValueError(
                f"data must be shaped (..., *{grid}) with at least one leading axis "
                f"(and u, v alike); got {[f.shape for f in fields]}. Use the single-"
                "snapshot compute_spectra_* methods for one field.")
        self._check_batch_args(on_fail, batch_mode, chunk_size)
        lead = fields[0].shape[:-2]
        # Mask per grid point, as (nx, ny) or flat (n2d,), like k in compute().
        mask = np.zeros(self._n2d, dtype=bool) if mask is None else np.reshape(mask, self._n2d)
        not_mask = ~mask
        selected_area = np.asarray(self._area)[not_mask]
        lanes = [f.astype(np.float64, copy=True).reshape(-1, self._n2d) for f in fields]
        if demean:
            area_sum = np.sum(selected_area)
            for w in lanes:
                for t in range(w.shape[0]):
                    w[t][not_mask] = w[t][not_mask] - np.sum(
                        selected_area * w[t][not_mask]) / area_sum
        return lead, mask, not_mask, selected_area, lanes

    def compute_spectra_scalar_many(
        self,
        n: int,
        k: Iterable | np.ndarray,
        data: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        demean: bool = False,
        vcycle_above: float | None = None,
        batch_mode: str = "loop",
        chunk_size: int | None = None,
        on_fail: str = "raise",
        return_info: bool = False,
    ):
        """
        Scalar spectra for many snapshots, wavenumber-outer (S4b, 16.10.;
        the lat-lon counterpart of TriangularFilter.compute_spectra_scalar_many).

        Per snapshot the same as :meth:`compute_spectra_scalar` -- high-pass
        filter, the result of one k as warm start of the next, area-weighted
        variance outside the mask -- but all snapshots of one wavenumber go
        through one :meth:`compute` call, so a V-cycle setup built for one k
        serves every snapshot. With batch_mode='loop' (default) the spectra
        are bit for bit those of compute_spectra_scalar per snapshot.

        Parameters
        ----------
        data : np.ndarray
            Scalar fields, shape (..., nx, ny) with at least one leading axis.
        mask : np.ndarray, optional
            True excludes a point from the spectra, shape (nx, ny) or (n2d,);
            the same for every snapshot (it does not change the operator).
        demean : bool
            Remove the area-weighted mean of each snapshot first.
        vcycle_above : float | None
            As in TriangularFilter.compute_spectra_scalar_many: V-cycle for
            filter scales 2 pi / k above this, Jacobi below; the
            preconditioner in effect on entry is restored.
        batch_mode, chunk_size, on_fail, return_info
            Passed to :meth:`compute` (see there and
            TriangularFilter.compute_spectra_scalar_many).

        Returns
        -------
        np.ndarray
            Shape (..., len(k) + 1): column 0 the area-weighted mean square of
            each snapshot, columns 1.. the variance at each wavelength. With
            ``return_info``: ``(spectra, info)``, info arrays
            lead + (len(k), n_stages).
        """
        data = np.asarray(data)
        lead, mask, not_mask, selected_area, (work,) = self._spectra_many_setup(
            [data], mask, demean, on_fail, batch_mode, chunk_size)
        nt, nr, grid = work.shape[0], len(k), (self._nx, self._ny)

        spectra = np.zeros((nt, nr + 1))
        for t in range(nt):
            spectra[t, 0] = np.sum(selected_area * (np.square(work[t]))[not_mask]) / np.sum(
                selected_area)

        infos, x0 = [], None
        pc_entry = self.get_preconditioner()
        try:
            for i in range(nr):
                if vcycle_above is not None:
                    want = "vcycle" if 2.0 * np.pi / float(np.max(k[i])) > vcycle_above else "jacobi"
                    if self.get_preconditioner() != want:
                        self.set_preconditioner(want)
                res = self.compute(n, k[i], work.reshape((nt,) + grid), x0=x0,
                                   batch_mode=batch_mode, chunk_size=chunk_size,
                                   on_fail=on_fail, return_info=return_info)
                filtered = res[0] if return_info else res
                if return_info:
                    infos.append(res[1])
                # Warm start of the next k, as in compute_spectra_scalar; a
                # failed (NaN) snapshot restarts from its data instead.
                x0 = np.where(np.isnan(filtered), work.reshape((nt,) + grid), filtered)
                filtered = filtered.reshape(nt, self._n2d)
                for t in range(nt):
                    ttu_diff = filtered[t] - work[t]
                    ttu_diff[mask] = 0.0
                    spectra[t, i + 1] = np.sum(
                        selected_area * (np.square(ttu_diff))[not_mask]) / np.sum(selected_area)
        finally:
            if self.get_preconditioner() != pc_entry:
                self.set_preconditioner(pc_entry)

        return self._spectra_many_result(spectra, infos, lead, nr, return_info)

    def compute_spectra_velocity_many(
        self,
        n: int,
        k: Iterable | np.ndarray,
        ux: np.ndarray,
        vy: np.ndarray,
        mask: np.ndarray | None = None,
        *,
        demean: bool = False,
        vcycle_above: float | None = None,
        batch_mode: str = "loop",
        chunk_size: int | None = None,
        on_fail: str = "raise",
        return_info: bool = False,
    ):
        """
        Kinetic-energy spectra for many snapshots, wavenumber-outer (S4b;
        the lat-lon counterpart of
        TriangularFilter.compute_spectra_velocity_many). Per snapshot as
        :meth:`compute_spectra_velocity`; u and v of all snapshots are two
        fields each of one batch (same operator), filtered in one
        :meth:`compute` call per wavenumber. Arguments as in
        :meth:`compute_spectra_scalar_many`; ``ux``, ``vy`` of equal shape
        (..., nx, ny). ``info`` arrays: lead + (len(k), 2, n_stages).
        """
        ux, vy = np.asarray(ux), np.asarray(vy)
        lead, mask, not_mask, selected_area, (uw, vw) = self._spectra_many_setup(
            [ux, vy], mask, demean, on_fail, batch_mode, chunk_size)
        nt, nr, grid = uw.shape[0], len(k), (self._nx, self._ny)
        uv = np.stack([uw, vw], axis=1)                    # lanes (nt, 2, n2d)

        spectra = np.zeros((nt, nr + 1))
        for t in range(nt):
            spectra[t, 0] = np.sum(
                selected_area * (np.square(uw[t]) + np.square(vw[t]))[not_mask]
            ) / np.sum(selected_area)

        infos, x0 = [], None
        pc_entry = self.get_preconditioner()
        try:
            for i in range(nr):
                if vcycle_above is not None:
                    want = "vcycle" if 2.0 * np.pi / float(np.max(k[i])) > vcycle_above else "jacobi"
                    if self.get_preconditioner() != want:
                        self.set_preconditioner(want)
                res = self.compute(n, k[i], uv.reshape((nt, 2) + grid), x0=x0,
                                   batch_mode=batch_mode, chunk_size=chunk_size,
                                   on_fail=on_fail, return_info=return_info)
                filtered = res[0] if return_info else res
                if return_info:
                    infos.append(res[1])
                x0 = np.where(np.isnan(filtered), uv.reshape((nt, 2) + grid), filtered)
                filtered = filtered.reshape(nt, 2, self._n2d)
                for t in range(nt):
                    ttu_diff = filtered[t, 0] - uw[t]
                    ttv_diff = filtered[t, 1] - vw[t]
                    ttu_diff[mask] = 0.0
                    ttv_diff[mask] = 0.0
                    spectra[t, i + 1] = np.sum(
                        selected_area * (np.square(ttu_diff) + np.square(ttv_diff))[not_mask]
                    ) / np.sum(selected_area)
        finally:
            if self.get_preconditioner() != pc_entry:
                self.set_preconditioner(pc_entry)

        return self._spectra_many_result(spectra, infos, lead, nr, return_info)
