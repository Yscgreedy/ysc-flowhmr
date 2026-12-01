"""Just enough of ComfyUI's model registry for INPUT_TYPES() to run.

discover imports every test file into one process, and nodes/_support binds
folder_paths once, when it is imported.  A second, thinner stub cannot take
effect after that: whichever test module came first would decide what every
later node schema sees.  install() is therefore idempotent, and it replaces a
stub that lacks the model list rather than keeping it.

The node registry imports comfy_api for the V3 types, which live in ComfyUI
itself; install() appends that root to sys.path.  Appended, not prepended: the
only thing the tests need from it is comfy_api, and nothing there may shadow a
module this pack already imports.  That root is found by position - the plugin
sits in <ComfyUI>/custom_nodes/<plugin> - so a checkout anywhere else gets one
RuntimeError naming the path it looked for, instead of thirteen ModuleNotFound
errors from the test modules that import comfy_api themselves.

install() also puts the process in ComfyUI's cpu configuration before anything
imports comfy.model_management: the suite never needs a GPU, and that module asks
the device for its VRAM the moment it is imported.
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
    """ComfyUI's root, where comfy_api/ sits: the plugin lives in custom_nodes/."""
    parents = root.parents
    return parents[1] if len(parents) > 1 else root


def _not_installed(root, api_root):
    return RuntimeError(
        "comfy_api is not here: this suite runs inside a ComfyUI install, with the "
        "plugin at <ComfyUI>/custom_nodes/ysc-flowhmr, so that <ComfyUI>/comfy_api "
        "is importable.\n"
        f"  looked for: {api_root / 'comfy_api'}\n"
        f"  plugin at:  {root}\n"
        "  to run it: clone ComfyUI, put this directory in its custom_nodes/, then run "
        "'python -m unittest discover -s tests' from there - .github/workflows/ci.yml "
        "builds exactly that layout.")


def _cpu_mode():
    """Put this process in ComfyUI's cpu configuration, the way --cpu would.

    comfy.cli_args only reads the command line when comfy.options.args_parsing is
    on, and only main.py turns it on: a plain import parses an empty argv, so
    appending to sys.argv on its own changes nothing.  This parses a clean
    ["--cpu"] instead - unittest's own arguments would be refused - and it has to
    happen before the first nodes/* import, because model_management reads
    args.cpu while it is being imported and goes straight for the device
    (total_vram = get_total_memory(get_torch_device())), which is an AssertionError
    on a build without CUDA.  Unconditional on purpose, no "if no cuda" branch:
    local and CI have to run the same configuration, or a green local run says
    nothing about the runner.
    """
    if "comfy.cli_args" in sys.modules:
        return sys.modules["comfy.cli_args"].args
    import comfy.options
    was = comfy.options.args_parsing
    argv = sys.argv
    comfy.options.enable_args_parsing(True)
    sys.argv = [argv[0] if argv else "unittest", "--cpu"]
    try:
        import comfy.cli_args
    finally:
        sys.argv = argv
        comfy.options.enable_args_parsing(was)
    return comfy.cli_args.args


def install(root):
    api_root = Path(_api_root(root))
    if not (api_root / "comfy_api").is_dir():
        raise _not_installed(root, api_root)
    if str(api_root) not in sys.path:
        sys.path.append(str(api_root))
    _cpu_mode()
    module = sys.modules.get("folder_paths")
    if module is None or not hasattr(module, "get_filename_list"):
        module = sys.modules["folder_paths"] = _stub(root)
    return module
