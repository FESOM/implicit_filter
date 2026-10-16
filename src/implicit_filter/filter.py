from abc import ABC, abstractmethod
from typing import Tuple, Iterable

import jax
import numpy as np

_VCYCLE_OPTION_DEFAULTS = {
    "degree": 3, "alpha": 4.0, "n_cycles": 1, "max_levels": 6,
    "max_coarse": 1000, "seed": 42, "lam_safety": 1.1, "strength": "symmetric",
}


class Filter(ABC):
    """
    Abstract base class for filters
    """

    def __init__(self, *initial_data, **kwargs):
        for dictionary in initial_data:
            for key in dictionary:
                setattr(self, key, dictionary[key])
        for key in kwargs:
            setattr(self, key, kwargs[key])

    def get_backend(self) -> str:
        """
        Report the currently selected backend as ``'cpu'`` or ``'gpu'``.

        The returned value is always accepted by :meth:`set_backend`, so the
        two round-trip. JAX stores a platform *priority list* (e.g.
        ``'gpu,cpu'``); this reports the platform that would actually be
        preferred rather than that raw string.
        """
        import jax
        platforms = jax.config.jax_platforms
        if not platforms:
            return "gpu"
        return "cpu" if platforms.split(",")[0].strip().lower() == "cpu" else "gpu"

    def set_backend(self, backend: str):
        """
        Force JAX to use a specific backend (e.g. 'cpu' or 'gpu').
        This is useful if you want to run on CPU while the GPU is busy.

        With the split CUDA plugin (``jax[cuda12]``) installed, ``'gpu'``
        selects the concrete ``cuda`` platform (JAX's ``"gpu"`` alias also
        probes a ROCm stub whose failure would abort GPU selection). JAX
        fixes its platform set on first array use, so call this before the
        first compute in the process.

        Only ``'cpu'`` and ``'gpu'`` are accepted (case and surrounding
        whitespace are ignored); anything else raises ``NotImplementedError``,
        as it did before the JAX migration. If no GPU is present, JAX falls
        back to the CPU on its own.

        Raises
        ------
        NotImplementedError
            If ``backend`` is not ``'cpu'`` or ``'gpu'``.
        """
        import importlib.util
        import jax
        name = backend.strip().lower() if isinstance(backend, str) else backend
        if name not in ("cpu", "gpu"):
            raise NotImplementedError(f"Backend {backend} is not supported.")
        if name == "cpu":
            jax.config.update("jax_platforms", "cpu")
        elif importlib.util.find_spec("jax_cuda12_plugin") is not None:
            # With the split CUDA plugin, JAX's "gpu" alias also probes a
            # ROCm stub whose failure is fatal in an explicit platform
            # list; name the concrete platform instead.
            jax.config.update("jax_platforms", "cuda,cpu")
        else:
            jax.config.update("jax_platforms", "gpu,cpu")
        # Cached V-cycle arrays live on the previously selected device.
        self.vcycle_cache = {}

    def get_preconditioner(self) -> str:
        """
        Report the active CG preconditioner: ``'jacobi'`` (default),
        ``'none'`` or ``'vcycle'``.
        """
        return getattr(self, "preconditioner_name", "jacobi")

    def set_preconditioner(self, preconditioner: str | None = "jacobi", **options):
        """
        Select the preconditioner used by the CG solver.

        Parameters
        ----------
        preconditioner : str | None
            ``'jacobi'`` (default) is the one-level diagonal preconditioner.
            ``'none'`` (or ``None``) disables preconditioning: plain CG.
            ``'vcycle'`` enables the multilevel V-cycle preconditioner
            (requires the ``implicit_filter[vcycle]`` extra), which removes
            the convergence failures of Jacobi-CG for stiff configurations,
            e.g. biharmonic filters at large filter-scale-to-resolution
            ratios. Only scalar (spatially uniform) filter scales are
            supported by the V-cycle.
        **options
            Advanced V-cycle knobs overriding evidence-backed defaults:
            ``degree`` (Chebyshev degree per pre/post smooth, 3),
            ``alpha`` (spectral interval divisor, 4.0),
            ``n_cycles`` (V-cycles per CG iteration, 1),
            ``max_levels`` (hierarchy depth, 6),
            ``max_coarse`` (direct-solve threshold, 1000),
            ``seed`` (hierarchy/power-iteration seed, 42),
            ``lam_safety`` (safety factor on the smoothing bound, 1.1),
            ``strength`` (pyamg strength-of-connection, 'symmetric').

        Notes
        -----
        The preconditioner choice is runtime state (like the backend): it is
        not persisted by :meth:`save_to_file`.
        """
        preconditioner = "none" if preconditioner is None else preconditioner.lower()
        if preconditioner not in ("none", "jacobi", "vcycle"):
            raise ValueError(f"Unknown preconditioner {preconditioner!r}; "
                             "expected 'none', 'jacobi' or 'vcycle'")
        unknown = set(options) - set(_VCYCLE_OPTION_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown V-cycle option(s) {sorted(unknown)}; "
                             f"valid: {sorted(_VCYCLE_OPTION_DEFAULTS)}")
        merged = {**_VCYCLE_OPTION_DEFAULTS, **options}
        if merged["degree"] < 1 or merged["n_cycles"] < 1 \
                or merged["max_levels"] < 1 or merged["max_coarse"] < 1:
            raise ValueError("degree, n_cycles, max_levels and max_coarse "
                             "must be positive integers")
        if not merged["alpha"] > 1.0:
            raise ValueError("alpha must be > 1 (the Chebyshev interval is "
                             "[lam_max/alpha, lam_max])")
        if preconditioner == "vcycle":
            from implicit_filter.utils._vcycle import _require_pyamg
            _require_pyamg()
        self.preconditioner_name = preconditioner
        self.preconditioner_options = merged
        self.vcycle_cache = {}

    @abstractmethod
    def compute(self, n: int, k: float | np.ndarray, data: np.ndarray, x0: np.ndarray | None = None) -> np.ndarray:
        """
        Compute the filtered data using a specified filter size.
        Data must be placed on mesh nodes

        Parameters:
        ------------
        n : int
            Order of filter, one is recommended

        k : float | np.ndarray
            Wavelength of the filter.
            Float can be passed to be applied for entire mesh or array with scales for each node.
            Size of the array must match the size of the input data

        data : np.ndarray
            NumPy array containing data to be filtered.

        x0 : np.ndarray | None, optional
            Optional initial guess for the CG solver. Can be provided to accelerate convergence.
            Defaults to None.

        Returns:
        --------
        np.ndarray
            NumPy array with filtered data.
        """
        pass

    @abstractmethod
    def compute_velocity(
        self, n: int, k: float | np.ndarray, ux: np.ndarray, vy: np.ndarray, ux0: np.ndarray | None = None, vy0: np.ndarray | None = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the filtered velocity data using a specified filter size.
        Data must be placed on mesh nodes

        Parameters:
        -----------
        n : int
            Order of filter, one is recommended

        k : float | np.ndarray
            Wavelength of the filter.
            Float can be passed to be applied for entire mesh or array with scales for each node.
            Size of the array must match the size of the input data

        ux : np.ndarray
            NumPy array containing eastward velocity component to be filtered.

        vy : np.ndarray
            NumPy array containing northwards velocity component to be filtered.

        ux0 : np.ndarray | None, optional
            Optional initial guess for the x-component CG solver. Defaults to None.
            
        vy0 : np.ndarray | None, optional
            Optional initial guess for the y-component CG solver. Defaults to None.

        Returns:
        --------
        Tuple[np.ndarray, np.ndarray]:
            Tuple containing NumPy arrays with filtered data ux and uy velocities on mesh nodes.
        """
        pass

    @abstractmethod
    def compute_spectra_scalar(
        self,
        n: int,
        k: Iterable | np.ndarray,
        data: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Computes power spectra for given wavelengths.
        Data must be placed on mesh nodes

        If one want's to use spatialy varying filter scale, k should be
        list of numpy arrays with size mathing the input data.

        For details refer to https://arxiv.org/abs/2404.07398
        Parameters:
        -----------
        n : int
            Order of filter, one is recommended

        k : Iterable | np.ndarray
            List of wavelengths to be filtered.

        data : np.ndarray
            NumPy array containing data to be filtered.

        mask : np.ndarray | None
            Mask applied to data while computing spectra.
            True means selected data won't be used for computing spectra.
            This mask won't be used during filtering.

        Returns:
        --------
        np.ndarray:
            Array containing power spectra for given wavelengths.
        """
        pass

    @abstractmethod
    def compute_spectra_velocity(
        self,
        n: int,
        k: Iterable | np.ndarray,
        ux: np.ndarray,
        vy: np.ndarray,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Computes power spectra for given wavelengths.
        Data must be placed on mesh nodes

        If one want's to use spatialy varying filter scale, k should be
        list of numpy arrays with size mathing the input data.

        For details refer to https://arxiv.org/abs/2404.07398
        Parameters:
        -----------
        n : int
            Order of filter, one is recommended

        k : Iterable | np.ndarray
            List of wavelengths to be filtered.

        ux : np.ndarray
            NumPy array containing an eastward velocity component to be filtered.

        vy : np.ndarray
            NumPy array containing a northwards velocity component to be filtered.

        mask : np.ndarray | None
            Mask applied to data while computing spectra.
            True means selected data won't be used for computing spectra.
            This mask won't be used during filtering.

        Returns:
        --------
        np.ndarray:
            Array containing power spectra for given wavelengths.
        """
        pass

    # ------------------------------------------------------------- batching
    # Shared by TriangularFilter and LatLonFilter (plan step S3.3a, 16.10.):
    # everything about a batch of fields ("lanes") that does not depend on
    # the operator. A subclass supplies the single-field solve (solve_lane)
    # and the vmapped solve of a chunk of lanes (solve_chunk).

    @staticmethod
    def _check_batch_args(on_fail, batch_mode, chunk_size):
        """ValueError for an unknown on_fail / batch_mode or a bad chunk_size."""
        if on_fail not in ("raise", "nan"):
            raise ValueError(f"on_fail={on_fail!r} is not valid; expected 'raise' or 'nan'")
        if batch_mode not in ("loop", "vmap"):
            raise ValueError(f"batch_mode={batch_mode!r} is not valid; expected 'loop' or 'vmap'")
        if chunk_size is not None and (int(chunk_size) != chunk_size or chunk_size < 1):
            raise ValueError(f"chunk_size must be a positive integer or None, got {chunk_size!r}")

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
        from implicit_filter.utils.utils import SolverNotConvergedError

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
        import warnings

        if failed:
            # stacklevel 7: compute -> _filter_lanes -> solve -> the subclass's
            # _compute_batch(_loop) -> _batch_* -> here, so that the warning
            # points at the caller of compute().
            warnings.warn(
                f"{len(failed)} of {n_lanes} batch lanes could not be filtered and "
                f"were set to NaN (on_fail='nan'): lanes {failed[:10]}"
                f"{' ...' if len(failed) > 10 else ''}",
                RuntimeWarning, stacklevel=7)

    @staticmethod
    def _single_info(records, n_stages):
        """``info`` of a single field: the stage records as arrays of shape
        (n_stages,), ``failed`` as a 0-d array (always False)."""
        from implicit_filter.utils._stage_solve import stack_stage_info
        return {key: v[0] for key, v in stack_stage_info([records], n_stages).items()}

    def _batch_loop(self, solve_lane, n_stages, ttu, x0, on_fail, return_info):
        """
        Batch of fields through the single-field path, one field at a time.

        ``solve_lane(field, x0, info)`` is the subclass's single-field solve
        (``info``: None or a list it appends one record per stage to), so each
        result is bit for bit what ``compute`` returns for that field alone:
        same residual gate per stage, same retry, same compiled solves (no
        recompilation across lanes). Nothing runs in parallel across lanes;
        this is the reference for the vmap path and the low-memory way to
        batch (plan step S3.1, Lena 16.10.).

        Parameters
        ----------
        ttu : np.ndarray, shape (B, n_size)
            Lanes, already flattened by :meth:`_filter_lanes`.
        x0 : np.ndarray, shape (B, n_size), optional
            Warm start per lane.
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
        from implicit_filter.utils._stage_solve import stack_stage_info
        from implicit_filter.utils.utils import SolverNotConvergedError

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
                results.append(solve_lane(ttu[t], None if x0 is None else x0[t], lane_info))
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
            return np.stack(results), stack_stage_info(lane_infos, n_stages)
        return np.stack(results)

    def _batch_vmap(self, solve_chunk, n_stages, ttu, x0, on_fail, return_info, chunk_size):
        """
        Batch of fields solved together, chunk by chunk (batch_mode='vmap',
        plan step S3.2a, 16.10.).

        Same contract as :meth:`_batch_loop`. ``solve_chunk(ttu_c, x0_c,
        skip)`` is the subclass's vmapped solve of one chunk of lanes; it gets
        the lanes already known to fail (``skip``, non-finite input) and
        returns ``(out, records, errors)``: the chunk's fields (NaN for failed
        lanes), one list of stage records per lane (None if failed) and
        ``{lane: SolverNotConvergedError}`` for lanes that failed in a stage.
        Results agree with the loop to rounding, not bit for bit (batched
        reductions).

        chunk_size : int, optional
            At most this many lanes are solved together (memory: every lane
            holds its own CG and V-cycle vectors). None: all at once. A last,
            smaller chunk is a new array shape and compiles once more.
        """
        from implicit_filter.utils._stage_solve import stack_stage_info
        from implicit_filter.utils.utils import SolverNotConvergedError

        n_lanes = ttu.shape[0]
        bad = self._check_batch_input(ttu, on_fail)
        step = n_lanes if chunk_size is None else int(chunk_size)

        outs, lane_infos, errors = [], [], {}
        for start in range(0, n_lanes, step):
            stop = min(start + step, n_lanes)
            skip = np.zeros(stop - start, dtype=bool)
            skip[bad[(bad >= start) & (bad < stop)] - start] = True
            out_c, recs_c, errs_c = solve_chunk(
                ttu[start:stop], None if x0 is None else x0[start:stop], skip)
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
            return out, stack_stage_info(lane_infos, n_stages)
        return out

    @staticmethod
    def _filter_lanes(data, x0, field_shape, solve, return_info):
        """The batch part of ``compute``: ``data`` of shape (..., *field_shape)
        becomes lanes (B, prod(field_shape)), ``solve(lanes, x0_lanes)`` (the
        subclass's loop or vmap path) filters them, and the result -- and
        ``info``, whose arrays get the leading shape -- is put back into the
        shape of ``data``. ``x0`` must have the shape of ``data``."""
        n_field = int(np.prod(field_shape))
        lead = data.shape[:data.ndim - len(field_shape)]
        x0_lanes = None
        if x0 is not None:
            x0 = np.asarray(x0)
            if x0.shape != data.shape:
                raise ValueError(f"x0 must have the shape of data {data.shape}, got {x0.shape}")
            x0_lanes = x0.reshape(-1, n_field)
        res = solve(data.reshape(-1, n_field), x0_lanes)
        if not return_info:
            return res.reshape(data.shape)
        out, info = res
        return out.reshape(data.shape), {key: v.reshape(lead + v.shape[1:])
                                         for key, v in info.items()}

    @staticmethod
    def _spectra_many_result(spectra, infos, lead, nr, return_info):
        """For the ``compute_spectra_*_many`` methods (S4, 16.10.): spectra
        (nt, nr + 1) back to lead + (nr + 1,); with return_info also the
        per-wavenumber infos of compute(), stacked on a wavenumber axis right
        after the leading axes: arrays lead + (nr, ...)."""
        spectra = spectra.reshape(lead + (nr + 1,))
        if not return_info:
            return spectra
        info = {}
        for key in infos[0]:
            arr = np.stack([inf[key] for inf in infos], axis=1)   # (nt, nr, ...)
            info[key] = arr.reshape(lead + (nr,) + arr.shape[2:])
        return spectra, info

    def __getstate__(self):
        # Only include names that start with '_'
        return {k: v for k, v in vars(self).items() if k.startswith("_")}

    def save_to_file(self, file: str):
        """
        Persist internal state to NPZ file.

        Parameters
        ----------
        file : str
            Output file path (.npz extension recommended)

        Notes
        -----
        Attributes that were never populated (e.g. the element operators when
        the filter was prepared with ``filter_elements=False``) are omitted
        rather than written as ``None``. NPZ cannot store ``None`` without
        pickling, and the resulting file would not be readable by
        :meth:`load_from_file`, which loads with ``allow_pickle=False``.
        Omitted attributes are restored as ``None`` on load.
        """
        state = {k: v for k, v in self.__getstate__().items() if v is not None}
        np.savez(file, **state)

    @classmethod
    def load_from_file(cls, file: str):
        """
        Instantiate filter from saved state file.

        Parameters
        ----------
        file : str
            Input file path created by save_to_file()

        Returns
        -------
        Filter
            Reconstructed filter instance with restored state
        """
        return cls(**dict(np.load(file, allow_pickle=True)))
