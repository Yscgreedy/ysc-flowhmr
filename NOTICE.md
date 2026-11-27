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
  Face, distributed under their own terms.  Only DINOv3's source tree is
  vendored here: the backbone weights arrive inside `sam-3d-body/model.ckpt`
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