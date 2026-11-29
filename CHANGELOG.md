# Changelog

All notable changes to ysc-flowhmr are recorded here.  The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), the version follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html), and the released
version is `version.py`.

## [0.4.0] - 2026-11-29

The hardening round: three internal seams, one version string, one gate, one
frame-rate convention, and one source of truth behind every export.

### Added

- `version.py` as the only version string, re-exported as
  `ysc_flowhmr.__version__` so a running install can name its build.
- `tests/gate.py`: one command, seven check groups (`schema`, `numerics`,
  `time`, `export`, `perf`, `robust`, `clean`), `--lane` / `--all` /
  `--list`, a skip reason per group, and an exit code CI can read.  `perf`
  records s/frame, peak VRAM and peak RSS into `tests/perf_history.jsonl` and
  compares with the previous run of the same clip instead of a fixed line.
- Three internal seams: `flowhmr_core/identity.py` (the fields a cache key is
  built from), `flowhmr_core/vram.py` (the single VRAM/RAM admission point),
  and `flowhmr_core/worker/` (heavy work in a cancellable subprocess).
- `tests/perf_run.py`: the 16 frame benchmark that writes `tests/perf/latest.json`
  (sampling and decode only, so one run stays under five minutes), plus the
  `tests/perf_history.jsonl` record the perf group compares against.
- `tests/comfy_stub.py`: one `folder_paths` double for every test module.

### Changed

- `requirements.txt` gives a compatible range per dependency instead of a bare
  name, with the reason for each bound; matplotlib is marked as the optional
  visualization path it already is.
- Frame-rate convention: the source frame rate is read or declared, every
  time-derived quantity is computed against it, and the report states it; a
  clip is no longer stamped with the model's frame rate.
- Export truth source: the SMPL-H parameter NPZ (raw rot6d) is the only source
  of truth, and GLB / CSV / JSON are views that can be rebuilt from it.

### Fixed

- Test isolation: the cache and token tests pinned `sys.modules` and never
  restored it, so `python -m unittest discover -s tests` failed as soon as a
  later module imported the stubbed adapter or the empty node registry.
