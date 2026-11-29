"""ysc-flowhmr: video motion capture as ComfyUI nodes.

Weights are not downloaded.  Put them in the ComfyUI model folders this module
registers, then run `FlowHMR Model Paths` to confirm what the pipeline sees.
"""

import os

import folder_paths

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
from .version import __version__

MODEL_FOLDERS = {
    "flowhmr": "flowhmr",
    "flowhmr_perception": "flowhmr_perception",
    "flowhmr_body": "flowhmr_body",
    "hamer": "hamer",
}

for name, folder in MODEL_FOLDERS.items():
    folder_paths.add_model_folder_path(name, os.path.join(folder_paths.models_dir, folder))

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "__version__"]
