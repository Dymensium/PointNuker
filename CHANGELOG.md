# Changelog

All notable changes to PointNuker are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-06-28

### Fixed
- **DBSCAN no longer hangs or runs out of memory on GB-scale PLY files.**
  Open3D's exact `cluster_dbscan` builds a neighbor list for every point at
  once, so dense multi-million-point clouds exhausted memory and appeared
  frozen, especially with a large `eps`. Cluster detection now runs on a
  voxel-downsampled copy (capped at ~1,000,000 points) and maps the result back
  to every original point via voxel membership. Memory stays bounded, and the
  GS-safe 1:1 index mapping holds.
- **GUI no longer freezes during heavy processing.** Worker threads previously
  touched Tkinter widgets directly, which is not thread-safe and could deadlock
  the UI on Windows. Worker threads now route all UI updates (`log`, status,
  progress, message boxes, button state) to the main thread through a
  thread-safe queue drained on a timer.

### Changed
- **DBSCAN `eps` is now scale-aware.** The default `eps` changed from a fixed
  `1.50` m (meaningless across scenes and a frequent cause of the memory
  blow-up) to `0.0` = "auto": on load, PointNuker estimates `eps`/`min_points`
  from the cloud's nearest-neighbor spacing. The bounded estimator (one KD-tree
  plus a sampled set of kNN queries) stays safe on huge clouds, and the
  "Auto-suggest params (kNN)" assistant now shares it.
- **Large-cloud handling no longer blocks with a yes/no prompt.** Because
  detection auto-downsamples, clouds above the detection target proceed without
  interruption; a confirmation appears only for huge clouds (> 50,000,000
  points), where even the downsample preparation is heavy. This release also
  corrects the memory estimate shown.
- **Heavy compute now uses every logical CPU core.** PointNuker sets the
  thread-count environment variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
  `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`) to
  `os.cpu_count()` before importing NumPy/Open3D, and sets Open3D's runtime
  thread count when the API is available. Startup logs the chosen thread count.

### Removed
- Obsolete DBSCAN memory lower-bound estimator and the static 1,000,000-point
  warn/auto-skip thresholds, superseded by the auto-downsampling detection path.
