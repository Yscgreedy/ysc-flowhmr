"""Just enough of ComfyUI's model registry for INPUT_TYPES() to run.

discover imports every test file into one process, and nodes/_support binds
folder_paths once, when it is imported.  A second, thinner stub cannot take
effect after that: whichever test module came first would decide what every
later node schema sees.  install() is therefore idempotent, and it replaces a
stub that lacks the model list rather than keeping it.
"""

import sys
import types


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


def install(root):
    module = sys.modules.get("folder_paths")
    if module is None or not hasattr(module, "get_filename_list"):
        module = sys.modules["folder_paths"] = _stub(root)
    return module
