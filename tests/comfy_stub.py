"""Just enough of ComfyUI's model registry for INPUT_TYPES() to run.

discover imports every test file into one process, and nodes/_support binds
folder_paths once, when it is imported.  A second, thinner stub cannot take
effect after that: whichever test module came first would decide what every
later node schema sees.  install() is therefore idempotent, and it replaces a
stub that lacks the model list rather than keeping it.

The node registry imports comfy_api for the V3 types, which live in ComfyUI
itself; install() appends that root to sys.path.  Appended, not prepended: the
only thing the tests need from it is comfy_api, and nothing there may shadow a
module this pack already imports.
"""

import sys
import types
from pathlib import Path


def _stub(root):
    module = types.ModuleType("folder_paths")
    module.models_dir = str(root / "models")
    module.get_filename_list = lambda name: []
    module.get_folder_paths = lambda name: []
    module.get_full_path = lambda name, value: None
    module.get_output_directory = lambda: str(root / "output")
    module.get_input_directory = lambda: str(root / "input")
    module.get_temp_directory = lambda: str(root / "temp")
    module.add_model_folder_path = lambda *args, **kwargs: None
    return module


def _api_root(root):
    """ComfyUI's root, where comfy_api/ sits."""
    parents = root.parents
    return parents[1] if len(parents) > 1 else root


def install(root):
    module = sys.modules.get("folder_paths")
    if module is None or not hasattr(module, "get_filename_list"):
        module = sys.modules["folder_paths"] = _stub(root)
    api_root = str(_api_root(root))
    if (Path(api_root) / "comfy_api").is_dir() and api_root not in sys.path:
        sys.path.append(api_root)
    return module
