# Provenance and licensing

## Vendored source (Apache-2.0)

These files are copied from [FlowHMR](https://github.com/flowhmr/flowhmr) and
adapted only where the surrounding package changed:

| File | Upstream |
| --- | --- |
| `flowhmr_core/network/hymotion_mmdit_for_v2m.py` | `flowhmr/network/hymotion_mmdit_for_v2m.py` |
| `flowhmr_core/network/token_refiner.py` | `flowhmr/network/token_refiner.py` |
| `flowhmr_core/network/mmdit/*` | `flowhmr/network/mmdit/*` |
| `flowhmr_core/lbs_function.py` | `flowhmr/core/bodymodels/lbs_function.py` |
| `flowhmr_core/geometry.py` | `flowhmr/core/math/geometry.py` |
| `flowhmr_core/matrix.py` | `flowhmr/core/math/matrix.py` |
| `assets/motion_stats.json` | `assets/motion_stats.json` |
| `flowhmr_core/body_boxes.py` | `flowhmr/utils/sam2_body_boxes.py` |
| `flowhmr_core/sam2_adapter.py` | `flowhmr/utils/sam2_crossing_inputs.py`, `sam2_builder.py` |

Adaptations: imports resolve through `flowhmr_core.compat` instead of the
training tree, the four context/text encoder inputs cast to the encoder's own dtype instead of a
hard `.float()`, and the single token refiner restores the weight dtype after its
float32 accumulation, so bfloat16 weights work. No numerical logic
was rewritten. `LICENSE` holds the upstream
Apache-2.0 text.

## Written for this plugin

`flowhmr_core/paths.py`, `config.py`, `smpl.py`, `motion_pipeline.py`,
`motionops.py`, `yolo.py`, `sam3d_adapter.py`, `vggt_adapter.py`,
`torso.py`, `tracker.py`, `hamer_adapter.py`, `export.py`, `rig_names.py`, `compat.py`,
and everything under `nodes/`.

The two SAM 2.1 files keep the upstream crop policy and propagation
structure but drop the desktop runtime's temp-file manifest, ByteTrack
fragment merge and worker subprocess, because ComfyUI already holds the
frames and the graph carries the result.

## Weights are not redistributed

- **FlowHMR weights** — published as `license: other`. Not relicensed here.
- **SAM 3D Body**, **VGGT-Omega**, **DINOv3** — Meta models, gated on Hugging
  Face, distributed under their own terms.  Their *source* trees are vendored
  under `third_party/` (see below); their weights are not, and never are.  The
  DINOv3 backbone weights arrive inside `sam-3d-body/model.ckpt`
  (`Dinov3Backbone` builds with `pretrained=False`), so no separate DINOv3
  weight file is needed or shipped.
- **SMPL-H / MANO** — registration-gated research licenses from
  `mano.is.tue.mpg.de`. The plugin only reads a file the user installed; it
  never ships or copies them.
- **YOLOX-L** — Apache-2.0 from Megvii.
- **HaMeR** — separate license from the authors; used by the hand refinement node.
- **SAM 2.1** — Apache-2.0 from Meta; the plugin loads the official package and
  your own `sam2.1_hiera_small.pt`.

Anything you publish that contains SMPL-H derived meshes or motions inherits
those terms.

## Bundled source trees (`third_party/`)

Copied from upstream and cut down to the files inference reads — byte counts,
what was dropped and how to refetch it are in
[`third_party/README.md`](third_party/README.md).

| Tree | Upstream | License file | Commercial use |
| --- | --- | --- | --- |
| `third_party/sam-3d-body/` | SAM 3D Body, Meta Superintelligence Labs | `LICENSE` (SAM License) | permitted, under that license |
| `third_party/vggt-omega/` | VGGT-Ω, Meta FAIR | `LICENSE` (FAIR Noncommercial Research License v1) | **noncommercial research only** |
| `third_party/dinov3/` | `facebookresearch/dinov3` | `LICENSE.md` (DINOv3 License) | permitted, under that license |
| `third_party/hamer_inference/` | HaMeR, rev `3a01849f4148352e9260b69bf28b65d1671a4905` | `LICENSE.md` (MIT) | permitted |
| `third_party/geocalib_inference/` | `cvg/GeoCalib`, rev `1dedb29f94fc11b896c5f572005978aeebccd67f` | `LICENSE` (Apache-2.0) | permitted |

The DINOv3, SAM and VGGT-Ω licenses all say the same thing about redistribution:
the material may be passed on, but only under that license and only with a copy
of it attached.  Each folder keeps its copy, so a clone carries the terms with
the code.

**`third_party/vggt-omega/` is noncommercial.**  Its license restricts use to
"Noncommercial Research Uses" and forbids commercial use of the material *or of
its outputs*.  While that folder is in the tree, this pack is a noncommercial
research build whatever `LICENSE` says above it in the file list.  Remove the
folder and point `vggt_source` at your own checkout to make that go away; the
camera nodes are the only reader, and the `FlowHMR Model Paths` report names
which tree every source resolved to.

## Copyright

`Copyright (c) 2026 Yscgreedy`.  The plugin code written for this repository —
everything under `nodes/`, and the `flowhmr_core/` modules `NOTICE` lists as
written for this plugin — is licensed Apache-2.0 (`LICENSE`).  Vendored and
bundled material keeps the terms recorded above.