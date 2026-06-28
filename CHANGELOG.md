# Changelog

All notable changes to PointNuker are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-06-28

### Fixed
- **DBSCAN no longer hangs or runs out of memory on GB-scale PLY files.**
  Open3D's exact `cluster_dbscan` builds a neighbor list for every point at
  once, so dense multi-million-point clouds (especially with a large `eps`)
  exhausted memory and appeared frozen. Cluster detection now runs on a
  voxel-downsampled copy (capped at ~1,000,000 points) and the result is mapped
  back to every original point via voxel membership, so memory stays bounded and
  the GS-safe 1:1 index mapping is preserved.
- **GUI no longer freezes during heavy processing.** Worker threads previously
  touched Tkinter widgets directly, which is not thread-safe and could deadlock
  the UI on Windows. All UI updates (`log`, status, progress, message boxes,
  button state) from worker threads are now marshaled to the main thread through
  a thread-safe queue drained on a timer.

### Changed
- **DBSCAN `eps` is now scale-aware.** The default `eps` changed from a fixed
  `1.50` m (meaningless across scenes and a frequent cause of the memory
  blow-up) to `0.0` = "auto": on load, `eps`/`min_points` are estimated from the
  cloud's nearest-neighbor spacing. The estimator is bounded (one KD-tree + a
  sampled set of kNN queries) so it is safe on huge clouds, and is now shared
  with the "Auto-suggest params (kNN)" assistant.
- **Large-cloud handling no longer blocks with a yes/no prompt.** Because
  detection auto-downsamples, clouds above the detection target proceed without
  interruption; a confirmation is shown only for extremely large clouds
  (> 50,000,000 points), where even the downsample preparation is heavy. The
  memory estimate shown was also corrected.
- **Heavy compute now uses every logical CPU core.** Thread-count environment
  variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`) are set to `os.cpu_count()`
  before NumPy/Open3D are imported, and Open3D's runtime thread count is set when
  the API is available. The chosen thread count is logged at startup.

### Removed
- Obsolete DBSCAN memory lower-bound estimator and the static 1,000,000-point
  warn/auto-skip thresholds, superseded by the auto-downsampling detection path.

## [1.0] - 2025-09-25

### Added
- Initial public release.
- GS-safe saving that preserves all original PLY vertex properties
  (e.g., spherical harmonics, opacity, scale, rotation, etc.).
- Mode 1 (Pipeline): radius/statistical outlier removal with safe rollback,
  optional AABB crop, preview tools, progress bar & logs.
- Mode 2 (Cluster Finder): DBSCAN largest-cluster selection; one-click export
  of the current selection; persistent parameters.
- Real-time previewer windows (Open3D) for ORIGINAL/CURRENT/CLEANED.
- View-only orientation helpers (Flip X 180°, Swap Y/Z) to fix "up" direction.
- Modernized UI (ttkbootstrap if installed; fallback to clam theme).
