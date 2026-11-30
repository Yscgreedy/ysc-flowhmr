# Changelog

All notable changes to ysc-flowhmr are recorded here.  The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), the version follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html), and the released
version is `version.py`.

## [Unreleased]

Public-release preparation.  No node behavior changed; everything below is what a
fresh clone sees.

### Added

- `pyproject.toml`: the pack's registry entry (`[project]` + `[tool.comfy]`), with
  the same version string as `version.py` and the same ranges as
  `requirements.txt`.  `tests/test_utilities_report.py` now compares the two
  versions, so a release cannot bump one without the other.
- `.github/workflows/ci.yml`: `python -m unittest discover -s tests` on 3.10 and
  3.13, Windows and Linux, plus `tests/gate.py --all` on Linux.  Nothing there
  needs weights, a GPU or Blender; the groups that do report `skip`.
- `CONTRIBUTING.md`, `SECURITY.md`, an issue form and a pull request template.
- `third_party/README.md`: which tree each source came from, its license file,
  its byte count, what was trimmed out of it and how to refetch it.
- `.gitattributes`: text normalized to LF in the index, weights and fixtures kept
  binary, tests and CI config left out of `git archive`.

### Changed

- `third_party/` is cut down to the files inference reads: training, evaluation,
  notebook, demo and dataset-list files are gone.  7,900,623 B -> 1,864,351 B
  (7.53 MiB -> 1.78 MiB).  No file inside a package was edited, and `dinov3/` is
  untouched because `torch.hub` runs its `hubconf.py`, which imports
  `dinov3.eval.*`.
- `NOTICE.md` covers the bundled trees, names the copyright holder, and states the
  one that matters: `third_party/vggt-omega/` is noncommercial research only, so
  the pack as a whole is too while that folder is present.
- README gained an install section, a preview strip, a licensing table and links;
  the byte counts in 2.2 / 9.2 and the "third_party is 7.53 MiB" claim are the
  recomputed ones.

### Fixed

- No machine-specific path is left in the repository: the two absolute source
  trees in `examples/workflow_api.json` are empty again (the bundled tree is what
  an empty input resolves to), the Blender executable in `tests/gate_export.py`
  comes from `FLOWHMR_BLENDER` or `PATH`, the output folder in
  `tests/test_metrics_reference.py` defaults to this install's `output/flowhmr`,
  the GPU lock in `tests/perf_run.py` defaults to the system temp dir, and the
  sample clips in `tests/test_sam2_source.py` / `tests/test_segment_seam.py` are
  arguments instead of one machine's project folder.
- `docs/custom_venv.md` uses `%COMFY%` / `%VENV%` instead of one machine's paths.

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
