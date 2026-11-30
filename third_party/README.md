# Bundled source trees

Five upstream trees, kept here so `sam3d_source`, `hamer_source` and
`vggt_source` can stay empty in a workflow.  Nothing in this folder is ours:
each tree keeps its own `LICENSE`, and `flowhmr_core/sources.py` resolves one
in this order — the path on the node, then this folder, then
`FLOWHMR_LEGACY_ROOT`.

| Tree | Package imported | License | Bytes | Read by |
| --- | --- | --- | --- | --- |
| `sam-3d-body/` | `sam_3d_body` | SAM License (Meta) | 388,906 | `flowhmr_core/sam3d_adapter.py` |
| `dinov3/` | `dinov3` via `torch.hub` | DINOv3 License (Meta) | 1,151,020 | `sam_3d_body/models/backbones/dinov3.py` |
| `vggt-omega/` | `vggt_omega` | FAIR Noncommercial Research License v1 | 123,492 | `flowhmr_core/vggt_adapter.py` |
| `hamer_inference/` | `hamer` | MIT | 44,252 | `flowhmr_core/hamer_adapter.py` |
| `geocalib_inference/` | `geocalib` | Apache-2.0 | 156,681 | gravity/camera path |

Total 1,864,351 B = 1.78 MiB.

## What was trimmed

The trees were cut down to the files inference reads.  Training, evaluation,
notebook, demo and dataset-list files are gone — 6,036,272 B (5.76 MiB) of the
7.9 MiB that were here:

| Tree | Removed |
| --- | --- |
| `vggt-omega/` | `training/` (incl. `valid_seqs/*.txt`), `eval/`, `demo_gradio.py`, `visual_util.py`, `reproduction.md`, `requirements_demo.txt`, `pyproject.toml` |
| `sam-3d-body/` | `notebook/`, `tools/`, `data/`, `assets/`, `demo.py` |

No file inside a package was edited, so the code still imports exactly as
upstream wrote it; only the READMEs inside those trees may now link to a removed
image or notebook.  `dinov3/` is untouched on purpose:
`hubconf.py` imports `dinov3.eval.*`, so `torch.hub.load` needs the eval tree
present even though only the ViT backbone is built.  `tests/test_source_import.py`
imports all three packages from here, which is what keeps the trimmed copy honest.

## Licensing

The DINOv3, SAM and VGGT-Ω licenses all say the same thing about redistribution:
you may pass the material on, but only under that license and with a copy of it
attached — which is what these folders do.

**`vggt-omega/` is noncommercial.** Its license restricts use to
"Noncommercial Research Uses" and forbids commercial use of the material or of
its outputs.  While that folder is present, the pack as a whole is a
noncommercial research build.  If that does not fit: delete the folder and point
`vggt_source` at your own checkout — the camera nodes are the only reader, and
`FlowHMR Model Paths` reports which tree each source resolved to, so the switch
is visible without reading code.

## Refreshing a tree

Pin the commit you actually built against; `hamer_inference/revision.txt` and
`geocalib_inference/manifest.json` already record theirs.

```bash
git clone --depth 1 https://github.com/facebookresearch/dinov3  dinov3
git clone --depth 1 https://github.com/cvg/GeoCalib             geocalib_inference
git clone --depth 1 https://github.com/geopavlakos/hamer        hamer_inference
```

SAM 3D Body and VGGT-Ω name no clone URL in the tree; take them from the release
page you downloaded the weights from and record the commit here when you do.
