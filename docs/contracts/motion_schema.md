# motion_schema.md - truth source, frame conventions, and ULP bounds

Executable key contracts live in `tests/test_motion_keys.py` (`MOTION_KEYS` and `motionops.DERIVED_KEYS`). Never duplicate that key table here.

## Truth source

- `rot6d` (raw 6D rotation, not re-orthonormalised) is the only rotation truth. Views needing rotation matrices rebuild from `rot6d`, never the reverse.
- `poses`, `betas`, and `Rh` in NPZ exports are compatibility fields for external SMPL tools. Nothing inside this pack may depend on them being present; `read_npz` falls back to `poses` only when `rot6d` is absent (reporting `truth: poses`).
- GLB, CSV, and JSON are derived views and may carry no information the parameters do not have.

## Cross-device rebuild tolerance

"Rebuilt from NPZ" is bit-for-bit identical to "exported from motion" only on the same device and dtype. Rebuilding a CUDA export on CPU differs by up to 2 ULP due to floating-point rounding order (`CrossDeviceRebuildTest` in `tests/gate_export.py` pins this bound). Comparisons across devices must either rebuild on the export device or compare within 2 ULP.

## NPZ layout and coordinate frame

- Exports compose root rotation and translation (`trans`, `pelvis_world`, `smooth_root_pos`) with a 180-degree Y turn to match the desktop app / `convert_npz_to_fbx`. `read_npz` inverts this turn so in-memory motions stay in model frame (`+X` left, `+Y` up, `+Z` forward).
- **Layout 2** turns `rot6d` together with `poses`/`trans` (Layout 1 left `rot6d` 180 degrees off and is read-only for backward compatibility). Readers must reject unknown `schema_version` values rather than guessing. `schema_version` and `producer_version` are file metadata and never enter the motion dict.

## Key and seam invariants

- `source_span` (written by `Motion Trim` when a clip is actually sliced, read by `Motion Concat` via `.get()`) is intentionally excluded from `MOTION_KEYS` because no arithmetic pass indexes it and no exporter persists it.
- `visibility` is a cross-pass mask, not a truth source; any pass reading it must return the input bit-for-bit when absent.
- `FlowHMRMotionConcat` (`nodes/postprocess.py:_join`) must join `rot6d` via shortest-arc `motionops.blend_rot6d`, drop `motionops.DERIVED_KEYS`, keep or drop `ground` explicitly with a console notice, and append `segment_bounds` rather than recomputing them.
- Goldens (`tests/make_golden.py --check`) store only inputs and motion keys with `max abs diff == 0`, never derived views.
