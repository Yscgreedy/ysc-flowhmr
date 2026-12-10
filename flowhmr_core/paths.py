"""Resolve FlowHMR weight locations from ComfyUI model folders.

Nothing here downloads or writes.  Files are looked up in the registered
ComfyUI folders first, then in any extra roots supplied through the
`FLOWHMR_MODELS_ROOT` environment variable (os.pathsep separated), so an
existing FlowHMR install can be reused in place.
"""

import os
from pathlib import Path

try:
    import folder_paths
except ImportError:  # running the core outside ComfyUI for headless checks
    folder_paths = None

FOLDER_FLOWHMR = "flowhmr"
FOLDER_PERCEPTION = "flowhmr_perception"
FOLDER_BODY = "flowhmr_body"
FOLDER_HAMER = "hamer"
FOLDER_GEOMETRY = "geometry_estimation"

FLOWHMR_CKPT = "flowhmr_latest.ckpt"
FLOWHMR_BASE_CKPT = "flowhmr_base.ckpt"
FLOWHMR_CONFIG = "config.yml"

SAM3D_ROOT = "sam-3d-body-dinov3"
SAM3D_CKPT = "model.ckpt"
SAM3D_MHR = "assets/mhr_model.pt"

VGGT_CKPT = "vggt_omega_1b_512.pt"
YOLOX_CKPT = "yolox_l.pth"
SAM2_CKPT = "sam2/sam2.1_hiera_small.pt"
GEOCALIB_CKPT = "geocalib/pinhole.tar"
MOGE2_CKPT = "moge_2_vitl_normal_fp16.safetensors"
HAMER_CKPT = "hamer.ckpt"
# Only the HaMeR hand refinement needs these; the body path never loads them.
MANO_LEFT = "mano_v1_2/models/MANO_LEFT.pkl"
MANO_RIGHT = "mano_v1_2/models/MANO_RIGHT.pkl"
MANO_FILES = (MANO_LEFT, MANO_RIGHT)
J_REGRESSOR = "smpl_neutral_J_regressor.pt"

# Body reference name -> candidate relative paths, first match wins.  The
# official AMASS neutral file is preferred because FlowHMR was trained on it;
# the MANO site bundles ship the same geometry under upper-case names, and
# their first 16 shape components match the 16 basis reference byte for byte.
BODY_VARIANTS = {
    "neutral": (
        "smplh/neutral/model.npz",
        "smplh/SMPLH_NEUTRAL.npz",
        "smplh/SMPLH_NEUTRAL.pkl",
    ),
    "male": (
        "smplh/male/model.npz",
        "smplh/SMPLH_male.pkl",
        "smplh/SMPLH_MALE.pkl",
        "smplh/SMPLH_MALE.npz",
        "mano_v1_2/models/SMPLH_male.pkl",
    ),
    "female": (
        "smplh/female/model.npz",
        "smplh/SMPLH_female.pkl",
        "smplh/SMPLH_FEMALE.pkl",
        "smplh/SMPLH_FEMALE.npz",
        "mano_v1_2/models/SMPLH_female.pkl",
    ),
}


def _registered_roots():
    roots = []
    if folder_paths is not None:
        for name in (FOLDER_FLOWHMR, FOLDER_PERCEPTION, FOLDER_BODY, FOLDER_HAMER, FOLDER_GEOMETRY):
            for path in folder_paths.get_folder_paths(name):
                roots.append(Path(path))
    for item in os.environ.get("FLOWHMR_MODELS_ROOT", "").split(os.pathsep):
        if item.strip():
            roots.append(Path(item.strip()))
    unique, seen = [], set()
    for root in roots:
        key = str(root).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def _candidates(relative, folders):
    """Yield every plausible absolute path for a model file, in priority order."""
    relatives = [relative]
    # An original FlowHMR tree keeps weights under "models/"; accept both shapes.
    if not relative.startswith("models/"):
        relatives.append(f"models/{relative}")
    for root in _registered_roots():
        for rel in relatives:
            yield root / rel
        for folder in folders:
            for rel in relatives:
                yield root / folder / rel


def find_file(relative, folders):
    for candidate in _candidates(relative, folders):
        if candidate.is_file():
            return candidate
    return None


def find_dir(relative, folders):
    for candidate in _candidates(relative, folders):
        if candidate.is_dir():
            return candidate
    return None


HAMER_MODEL_CONFIG = "model_config.yaml"
HAMER_MEAN_PARAMS = "mano_mean_params.npz"


def resolve_hamer():
    """HaMeR checkpoint trio plus the MANO hand model it validates against."""
    root = None
    for candidate in _candidates(HAMER_CKPT, (FOLDER_HAMER,)):
        if candidate.is_file():
            root = candidate.parent
            break
    if root is None:
        raise FileNotFoundError(f"hamer.ckpt not found under models/{FOLDER_HAMER}")
    assets = {
        "checkpoint": str(root / HAMER_CKPT),
        "config": str(root / HAMER_MODEL_CONFIG),
        "mean": str(root / HAMER_MEAN_PARAMS),
        "mano": str(find_file(MANO_RIGHT, (FOLDER_BODY,)) or ""),
    }
    for key in ("config", "mean"):
        if not Path(assets[key]).is_file():
            raise FileNotFoundError(f"HaMeR is missing {Path(assets[key]).name} next to hamer.ckpt")
    if not assets["mano"]:
        raise FileNotFoundError(f"MANO_RIGHT.pkl not found under models/{FOLDER_BODY}/mano_v1_2")
    return assets

def resolve_body_variant(variant="auto"):
    """The path a body request lands on plus the variant name it actually is.

    The name travels with the loaded body and into every npz header, so a motion
    read back later can be pointed at the same row of the body loader's combo.
    """
    if variant and variant != "auto":
        for relative in BODY_VARIANTS[variant]:
            found = find_file(relative, (FOLDER_BODY,))
            if found:
                return found, variant
        raise FileNotFoundError(
            f"SMPL-H body model {variant!r} not found under models/{FOLDER_BODY}/smplh/.")
    for name in ("neutral", "male", "female"):
        for relative in BODY_VARIANTS[name]:
            found = find_file(relative, (FOLDER_BODY,))
            if found:
                return found, name
    raise FileNotFoundError(
        f"No SMPL-H body model found under models/{FOLDER_BODY}/smplh/. "
        "Accepted: neutral/model.npz, SMPLH_male.pkl, SMPLH_female.pkl.")


def resolve_body(variant="auto"):
    return resolve_body_variant(variant)[0]


def available_bodies():
    return [name for name in BODY_VARIANTS if any(find_file(rel, (FOLDER_BODY,)) for rel in BODY_VARIANTS[name])]


def optional_report():
    """Model availability summary for the info node; reads metadata only."""
    rows = []
    for label, relative, folders, required in (
        ("FlowHMR latest", FLOWHMR_CKPT, (FOLDER_FLOWHMR,), True),
        ("FlowHMR base (torso)", FLOWHMR_BASE_CKPT, (FOLDER_FLOWHMR,), False),
        ("YOLOX-L", YOLOX_CKPT, (FOLDER_PERCEPTION,), True),
        ("SAM 3D Body", f"{SAM3D_ROOT}/{SAM3D_CKPT}", (FOLDER_PERCEPTION,), True),
        ("SAM 3D MHR head", f"{SAM3D_ROOT}/{SAM3D_MHR}", (FOLDER_PERCEPTION,), True),
        ("VGGT-Omega", VGGT_CKPT, (FOLDER_PERCEPTION,), False),
        ("MoGe-2 (intrinsics)", MOGE2_CKPT, (FOLDER_GEOMETRY, FOLDER_PERCEPTION), False),
        ("SAM 2.1 (crossing)", SAM2_CKPT, (FOLDER_PERCEPTION,), False),
        ("SMPL J regressor", J_REGRESSOR, (FOLDER_BODY, "body_models"), True),
        ("HaMeR", HAMER_CKPT, (FOLDER_HAMER,), False),
    ):
        found = find_file(relative, folders)
        rows.append({"name": label, "required": required, "found": bool(found),
                     "path": str(found) if found else "", "relative": relative})
    mano = [path for path in (find_file(name, (FOLDER_BODY,)) for name in MANO_FILES) if path]
    rows.append({"name": "MANO hands", "required": False, "found": len(mano) == len(MANO_FILES),
                 "path": str(mano[0]) if mano else "", "relative": MANO_LEFT})
    for name, relatives in BODY_VARIANTS.items():
        found = next((path for path in (find_file(rel, (FOLDER_BODY,)) for rel in relatives) if path), None)
        rows.append({"name": f"SMPL-H {name}", "required": name == "neutral", "found": bool(found),
                     "path": str(found) if found else "", "relative": relatives[0]})
    return rows


def search_roots():
    return [str(root) for root in _registered_roots()]