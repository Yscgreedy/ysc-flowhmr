# motion_schema.md - the motion dict, and what is truth

Status: W0 declaration, E3 adds the truth-source rule and the npz schema (2026-11-29).
The npz schema version, the round-trip gate and the take keys belong to lane E3; the
seam pass belongs to L-D; the key table is guarded by `tests/test_motion_keys.py`.

## Truth source

- The golden data is the SMPL-H parameter set.  `rot6d` - the raw 6D rotation, not
  re-orthonormalised - is the only truth (D-09).  A view that needs a rotation matrix
  rebuilds it from `rot6d` and never the other way round.
- `poses` / `betas` / `Rh` are compatibility fields written for readers of the
  older layout: `poses` is the re-orthonormalised axis-angle of the same rotations -
  the same pose, in the file's frame (see "The file's frame" below), never a second
  pose 180 degrees away - and `betas` the same numbers as `shapes`.  They are
  derived, they are allowed to be absent, and nothing may depend on them being
  present.  D-09 keeps them because the desktop app and the external SMPL tools read
  `poses` and nothing else.
- `read_npz` reads `rot6d` as stored, then takes the export frame's root yaw back
  off both it and `trans`.  That is a change of basis - a 180 degree turn about Y is
  its own inverse and moves no other bit - so the rotation is still not
  re-orthonormalised: a clip returns as the model produced it.  Only a file without
  `rot6d` - one another tool wrote - goes through `poses`, which costs one
  re-orthonormalisation per joint and moves the numbers; the summary says
  `truth: poses` so a caller can see which path ran, and the Export / Load reports
  print it.
- GLB / CSV / JSON are views.  They may be rebuilt from the parameters alone and may
  carry no information the parameters do not have.

## When a rebuilt view is bit for bit

"Rebuilt from the npz" is byte-identical to "exported from the motion" on one
device, not in general.  `save_glb` blends the shape vector on the body's device
(`body.j_template + blend_shapes(betas, body.j_shapedirs)`) and builds the rotation
matrices on the motion's device, so the same parameters go through a different
sequence of roundings per device; `read_npz` hands back cpu tensors, which is
where a downstream consumer starts.

- **Same device, same dtype: bit for bit.**  `tests/gate_export.py` puts the rebuild
  back on the device the export ran on and compares the bytes.
- **A cpu rebuild of a cuda export: up to 2 ulp.**  Measured on the G2 clip: 3381 of
  119434 float32 values differ, max |d| = 1.1920928955078125e-07 = 1 ulp, the JSON
  `nodes` / `accessors` min/max move with them, and 3404 of the 477736 binary bytes
  change.  `CrossDeviceRebuildTest` pins that bound and says out loud that it
  records the fact - it is not the same-device promise made looser.
- The bound is measured against the largest magnitude in the file, not each value's
  own: a component that is a cancellation (a 1e-5 child offset, a quaternion near
  zero) sits many representable steps away while staying inside one step of the
  numbers it was subtracted from.

Nothing that compares files may assume byte identity across devices: a digest, a
cache key or a retest either rebuilds on the export's device or compares the values
within 2 ulp.

## The npz layout

`export.save_npz` writes the layout it writes into `schema_version`, and the build's
`version.py` string into `producer_version`.  `export.NPZ_FIELDS` and
`export.NPZ_OPTIONAL_FIELDS` declare the keys; `tests/gate_export.py` compares that
declaration with the archive the writer just produced, so a key cannot be dropped or
added without the declaration moving with it.

- **Layout 2** is what this build writes: the whole file in one frame, the root
  rotation included.  **Layout 1** wrote `poses` and `trans` in that frame but left
  `rot6d` in the model frame, so a reader that took the truth source got the root 180
  degrees from the compatibility view beside it.  Layout 1 still reads, with its root
  left as it was written - a clip exported by the release before this one comes back
  bit for bit, which is what makes the change safe to migrate.
- A file **without** `schema_version` is the layout the desktop app and this pack wrote
  before E3.  It still reads: everything up to that point wrote the same parameter keys.
- A file with a number this build does not know is refused with a clear error.  The same
  keys may mean something else in a layout this build does not know, and a reader that
  guesses would hand back a motion that measures wrong.
- `schema_version` and `producer_version` are file metadata, not motion keys.  They
  never appear in the motion dict.

## The file's frame

The parameters are written in the desktop app's convention: the root rotation is
composed with a 180 degree turn about Y (the model works in +X left, +Y up, +Z
forward), and the translation - with every other position on the root path,
`pelvis_world` and `smooth_root_pos` - is turned the same way.  That is why a file
can go straight into the upstream `convert_npz_to_fbx` without a turn of its own,
and why the two ends are interchangeable.

One frame, not two: `poses` and `Rh` are derived from the turned rotations, so the
compatibility view and the truth source describe the same pose.  `read_npz` takes
the whole turn back off - the root's yaw on the rotation, the yaw on the
translation - so the motion it returns is in the model's frame, which is where every
other pass in this pack works.  The file and the model are two views of one clip and
neither is allowed to disagree with the other; a file that says the root twice, 180
degrees apart, is the bug layout 2 closed.

Besides the fixed fields, the writer stores the optional channels the motion carries:
`foot_contacts`, `local_joints_positions`, `smooth_root_pos`, `pelvis_world`,
`ground`, and the take map - `take_id`, `segment_index`, `segment_bounds` as an
`(n, 2)` int array.

## The keys

`role` is the same word `tests/test_motion_keys.py` uses: `required` is written by
every decode, `derived` is written by the decode and dropped again by any smoothing
pass (`motionops.DERIVED_KEYS`), `optional` is added by a later node and may be
absent.  A reader that indexes `optional` or `derived` directly is wrong; it must use
`motion.get(...)` or `motionops.require_keys`.

| key | role | shape / dtype | meaning |
|---|---|---|---|
| `rot6d` | required | `(B, T, 52, 6)` float | local joint rotations, **the truth source** |
| `root_rot6d` | required | `(B, T, 6)` float | `rot6d[:, :, 0]`, kept so readers need no slice |
| `body_rot6d` | required | `(B, T, 51, 6)` | `rot6d[:, :, 1:]` |
| `shapes` | required | `(B, 1, 10)` float | SMPL-H betas, mean over the clip |
| `local_joints_positions` | derived | `(B, T, 52, 3)` | joints before the world pass; stale after smoothing |
| `smooth_root_pos` | derived | `(B, T, 3)` | integrated root path |
| `pelvis_world` | derived | `(B, T, 3)` | pelvis in world space, before smoothing |
| `trans` | optional | `(B, T, 3)` float | world translation that puts the rest pelvis on the path |
| `foot_contacts` | optional | `(B, T, 4)` float | ankle/toe, left then right, per frame |
| `fps` | optional | float | time base of `T` - see below |
| `ground` | optional | `(B, T)` float | support plane height in metres, the one ground definition every later pass shares |
| `visibility` | optional | dict of `(T,)` float32 | per-part in-frame score in `[0, 1]` from `flowhmr_core.truncation.compute_visibility`: `upper_body`, `lower_body`, `left_foot`, `right_foot`, `left_hand`, `right_hand`, plus `edge_truncated` `(T, 4)` bool and `in_frame` `(T,)`. The postprocess passes read it with `motion.get(...)` |
| `body_reference` | optional | str | which body variant the betas belong to |
| `take_id` | optional | int | the take's number, the N of `name__takeN__segI`; 0 for a fresh decode (D-11) |
| `segment_index` | optional | int | index of the last span in `segment_bounds`; 0 when nobody cut the clip |
| `segment_bounds` | optional | list of `[start, stop)` int pairs | the spans in the motion's own frame axis; Concat records them, Resample and Trim drop them |

A cut piece also carries `source_span`, and it is deliberately not a row above: no
pass indexes it, so the table's rule for indexed keys does not reach it.  `Motion
Trim` writes it on a clip it actually cut - the `(start, end)` window in the shot's
frame axis, added to the window the input already carried - and `Motion Concat`
reads it with `motion.get(...)` to know how many frames two takes really share, so a
`seam_blend` longer than that seam blends the frames that are there instead of four
that are not.  A trim that hands the clip back whole writes nothing, and no exporter
stores it: it is where the piece was cut from, not part of the motion's truth.

52 is root, the 21 body joints and the 30 finger joints: `motionops.FINGER_START` = 22
is where the fingers start, and the filter / limits passes split the same axis there.
`smpl.JOINT_NAMES` is the order.  The npz `poses` field is the same `(T, 52, 3)`.

`visibility` is a cross-pass mask, not a truth source: it says which parts of the
current shot can be trusted, and a pass that reads it must still return the input
bit for bit when it is absent.  A reader may also be handed the same dict through
a node socket (`FLOWHMR_VISIBILITY`) instead of finding it on the motion; the
two are the same object.

Count check: the plan text says "13 keys"; the table declared 12 at W0 and declares 15
since E3 added the take keys.  `betas` is not a motion key - it is the npz alias of
`shapes` - so the plan's count was never this table's.  The table and
`test_motion_keys.py` are the ledger: a key the code indexes without a row here fails
the suite.

## Time base

`fps` is the rate the frames actually were, not what the model was trained at.
`model.fps` is the model's own rate and may not be stamped onto a result whose source
was 24 or 60 fps: either resample to the model rate or recompute every time-derived
quantity with the real `dt`, and say which in the report.  Lane F0 owns the reader that
establishes the source rate.

## Where segments meet

`FlowHMRMotionConcat` joins two motions channel by channel.  Since W0 the per-channel
join goes through `nodes/postprocess.py: _join(first, second, blend_frames)`:

- `rot6d` is joined by `motionops.blend_rot6d` over the overlap (shortest arc), never
  by mixing components; `root_rot6d` and `body_rot6d` are rebuilt from it.
- every other tensor channel is concatenated, or crossfaded over the sampled frames.
- `motionops.DERIVED_KEYS` are dropped from the result: after a join they describe
  neither segment.
- the `ground` track keeps its own length or is dropped, and the node prints which
  happened - a later `floor_mode="motion"` depends on it.
- the take map is appended, never recomputed: `segment_bounds` is the input's spans
  followed by each following take's spans shifted by the frames the seam already shared,
  and `segment_index` / `take_id` name the result.  Two chained calls and one call
  with three takes land on the same map.

The seam pass (L-D) replaces the body of `_join`; it may rewrite the overlap frames of
one channel but it may not add or remove keys, and it may not change the key set the
table above declares.

## Goldens

A golden is the numbers this build produced for a fixed input, stored as npz and
compared bit for bit (`tests/make_golden.py --check`, max abs diff must be 0).  A
golden may contain only inputs and these keys; it may not contain a derived view
(GLB/CSV/JSON) - a view that disagrees with the parameters is a view bug, not a
baseline.
