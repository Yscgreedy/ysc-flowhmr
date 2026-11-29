# motion_schema.md - the motion dict, and what is truth

Status: W0 declaration, frozen 2026-11-29.  The NPZ schema version and the
round-trip gate belong to lane E3; the seam pass belongs to L-D; the key table is
guarded by `tests/test_motion_keys.py`.

## Truth source

- The golden data is the SMPL-H parameter set.  `rot6d` - the raw 6D rotation, not
  re-orthonormalised - is the only truth.  A view that needs a rotation matrix
  rebuilds it from `rot6d` and never the other way round.
- `shapes`, `trans`, `fps` are parameters of that same set; `poses` / `betas` are
  compatibility fields written for readers of the older layout.  They are derived,
  they are allowed to be absent, and nothing may depend on them being present.
- GLB / CSV / JSON are views.  They may be rebuilt from the parameters alone and may
  carry no information the parameters do not have.

## The keys

`role` is the same word `tests/test_motion_keys.py` uses: `required` is written by
every decode, `derived` is written by the decode and dropped again by any smoothing
pass (`motionops.DERIVED_KEYS`), `optional` is added by a later node and may be
absent.  A reader that indexes `optional` or `derived` directly is wrong; it must use
`motion.get(...)` or `motionops.require_keys`.

| key | role | shape / dtype | meaning |
|---|---|---|---|
| `rot6d` | required | `(B, T, 22, 6)` float | local joint rotations, **the truth source** |
| `root_rot6d` | required | `(B, T, 6)` float | `rot6d[:, :, 0]`, kept so readers need no slice |
| `body_rot6d` | required | `(B, T, 21, 6)` float | `rot6d[:, :, 1:]` |
| `shapes` | required | `(B, 1, 10)` float | SMPL-H betas, mean over the clip |
| `local_joints_positions` | derived | `(B, T, 22, 3)` | joints before the world pass; stale after smoothing |
| `smooth_root_pos` | derived | `(B, T, 3)` | integrated root path |
| `pelvis_world` | derived | `(B, T, 3)` | pelvis in world space, before smoothing |
| `trans` | optional | `(B, T, 3)` float | world translation that puts the rest pelvis on the path |
| `foot_contacts` | optional | `(B, T, 4)` float | ankle/toe, left then right, per frame |
| `fps` | optional | float | time base of `T` - see below |
| `ground` | optional | `(B, T)` float | support plane height in metres, the one ground definition every later pass shares |
| `body_reference` | optional | str | which body variant the betas belong to |

22 is root plus the 21 body joints; fingers start at `motionops.FINGER_START` and are
reached through the LBS layer, not through this dict.

Count check: the plan text says "13 keys", the declared table has 12.  The table above
is the code's, and `test_motion_keys.py` fails if the code grows a key the table does
not declare.  Whether the 13th is `betas` (the compatibility alias of `shapes`) is an
open question for E3; it is not a key the decode writes.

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

The seam pass (L-D) replaces the body of `_join`; it may rewrite the overlap frames of
one channel but it may not add or remove keys, and it may not change the key set the
table above declares.

## Goldens

A golden is the numbers this build produced for a fixed input, stored as npz and
compared bit for bit (`tests/make_golden.py --check`, max abs diff must be 0).  A
golden may contain only inputs and these keys; it may not contain a derived view
(GLB/CSV/JSON) - a view that disagrees with the parameters is a view bug, not a
baseline.
