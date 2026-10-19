Many fields, CPU and GPU: practical guide
=========================================

This page collects practical advice for filtering many fields (time steps,
velocity components, vertical levels) and for running on a GPU. The numbers
are **rough**: single measurements on the NESH cluster (Kiel, October 2026;
CPU nodes Intel Xeon Sapphire Rapids/Cascade Lake, GPU nodes NVIDIA H100 PCIe
80 GB), filter order ``n = 4`` on elements, V-cycle preconditioner,
``tol = 1e-6``, synthetic k⁻³ test fields, double-gyre meshes with 30 k,
120 k, 478 k and 1.9 M elements. Treat them as orders of magnitude, not as
benchmarks for other machines.

Filter many fields in one call
------------------------------

``compute`` accepts a batch of fields with any number of leading axes,
``data.shape == (..., N)``, e.g. ``(time, N)`` or ``(time, level, N)``. All
fields of a batch share **one** operator, i.e. the mesh and mask given to
``prepare``: vertical levels with a different wet area (bathymetry) need one
filter instance per level, prepared with that level's mask.

For spectra use the ``compute_spectra_*_many`` methods. They loop over the
wavenumbers outside and over the fields inside, so the V-cycle setup for one
``k`` is built once and serves every field. This matters, because the setup
is expensive:

* setup + compilation per ``k`` on the GPU at a wavelength of 1000 km:
  ≈ 2 s (30 k elements), ≈ 5 s (478 k), ≈ 11 s (1.9 M);
* over a whole spectrum the setup was about 60 % of the time of the first
  call per ``k`` (setup + one solve) on the 478 k and 1.9 M element meshes.
  With 2 fields per ``k`` the cost per field is ≈ 1.6–1.8× higher than with
  64 fields per ``k``.

Pass as many fields per call as memory allows (see below), e.g. all days of
one year of one vertical level.

``batch_mode``: ``'loop'`` or ``'vmap'``
----------------------------------------

``'loop'`` (default)
    Field by field through the single-field path. Every result is bit for
    bit that of ``compute`` on the single field; memory as for one field.

``'vmap'``
    Each filter stage is solved for all fields at once. Results agree with
    ``'loop'`` to rounding (measured: relative difference ≤ 3e-12). Each
    field is checked on its own; fields that miss the tolerance are retried
    one by one with the single-field code.

**Recommendation: use ``batch_mode='vmap'`` on a GPU and keep ``'loop'`` on
a CPU.** Speed-up loop/vmap per field, measured on NESH:

=============================  ======================  =====================
Mesh (elements)                GPU H100, 8–32 fields   CPU 1 core, 8 fields
=============================  ======================  =====================
30 k                           ×2.6 – ×18              V-cycle ×1.24,
                                                       Jacobi ×0.85 (slower)
478 k                          ×1.0 – ×1.4             not measured
1.9 M                          ×1.1 (8 fields)         not measured
=============================  ======================  =====================

On a GPU a single small-mesh field leaves most of the device idle, so
``'vmap'`` gains a lot there; on large meshes one field already nearly fills
the device and the gain is small. With one field per call on the large meshes ``'vmap'``
was 2–4 % slower than ``'loop'``.

Memory and ``chunk_size``
-------------------------

With ``'vmap'`` every field holds its own solver vectors: ≈ 120–140 bytes per
element and field (≈ 15–17 float64 vectors), e.g. ≈ 65 MB per field on the
478 k mesh and ≈ 230 MB per field on the 1.9 M mesh. Hundreds of fields fit
on an 80 GB GPU, and the throughput on large meshes stops improving beyond
about 8 fields. ``chunk_size`` (solve at most that many fields together) is
therefore only needed for very large batches.

Retries and ``return_info``
---------------------------

At large filter scales (wavelength ≈ 1000 km and more) the tol/10 retry does
occur (seen on all four meshes). ``on_fail='nan'`` returns a field that
cannot be filtered as NaN instead of raising; ``return_info=True`` reports
per field and stage the relative residual, whether the retry ran, and the
V-cycle iterations.

Jacobi or V-cycle per scale
---------------------------

At small filter scales the Jacobi preconditioner is cheaper than the
V-cycle (no setup). Measured crossover for ``n = 4`` on the 478 k mesh
(older environment): wavelength ≈ 30 km on the CPU (≈ 5 grid spacings) and
≈ 160 km on the GPU; on the 30 k mesh it was higher (≈ 120 km CPU, ≈ 540 km
GPU). The crossover depends on mesh and device.
``compute_spectra_*_many(..., vcycle_above=L)`` switches at ``L``; on the GPU
this saved about a third of the time of a spectrum, on the CPU < 1 %.

Prepare on the CPU, solve on the GPU
------------------------------------

``prepare`` is slow on the GPU. Prepare on a CPU node and save the filter;
on the GPU node load it and set the preconditioner again, because the
preconditioner is **not** stored by ``save_to_file``.

Rough CPU times for ``prepare`` (elements): 16 s (30 k elements, 9 MB file),
35 s (478 k, 140 MB), ≈ 600 s (1.9 M, 560 MB). Loading takes < 1 s.

.. code-block:: python

    # CPU node
    from implicit_filter import FesomFilter
    flter = FesomFilter()
    flter.prepare_from_file("fesom.mesh.diag.nc", filter_elements=True)  # + your mesh options
    flter.save_to_file("filter_cache.npz")

    # GPU node
    import jax
    from implicit_filter import FesomFilter
    jax.config.update("jax_platforms", "cuda,cpu")   # see "Selecting the GPU"
    flter = FesomFilter.load_from_file("filter_cache.npz")
    flter.set_preconditioner("vcycle")                # not stored in the file
    # k = 2 * pi / wavelength; fields shaped (n_days, n_elements)
    spectra = flter.compute_spectra_scalar_many(4, k, fields, on="elements",
                                                batch_mode="vmap")

Selecting the GPU
-----------------

In our NESH environment ``set_backend("gpu")`` failed (it probed for a ROCm
device). What worked was setting the JAX platforms **after** importing
``implicit_filter`` and **before** the first array is created::

    import jax
    import implicit_filter
    jax.config.update("jax_platforms", "cuda,cpu")

The cause was not investigated; it may be specific to that installation.
Check with ``jax.default_backend()`` that the computation really runs on
``'gpu'``.
