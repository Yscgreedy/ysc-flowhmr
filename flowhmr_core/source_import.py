"""Load an upstream source tree without putting it on sys.path.

SAM 3D Body, VGGT-Omega and HaMeR ship as checkouts whose root holds one
top-level package (`third_party/sam-3d-body` -> `sam_3d_body`, `vggt-omega` ->
`vggt_omega`, `hamer_inference` -> `hamer`).  The adapters used to insert that
root at the front of `sys.path` and import the bare name; the insert was never
taken back, so for the rest of the process an unrelated bare import could
resolve against another tree's top level.  Loading the package from its
`__init__.py` registers the same name for its own submodules, which is all the
`from <package>... import ...` lines downstream need, and leaves `sys.path`
exactly as it was found.
"""

import importlib.util
import sys
from pathlib import Path


def ensure_package(root, package):
    """Import `<root>/<package>` under its own name, or return the loaded module."""
    loaded = sys.modules.get(package)
    if loaded is not None:
        return loaded
    directory = Path(root).expanduser().resolve() / package
    if not directory.is_dir():
        raise FileNotFoundError(f"{directory.parent} does not contain a '{package}' package")
    spec = importlib.util.spec_from_file_location(
        package, directory / "__init__.py", submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    # Registered before the body runs so the tree can import its own submodules
    # by name; a body that raises leaves nothing for the next call to inherit.
    sys.modules[package] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for name in [key for key in sys.modules if key == package or key.startswith(package + ".")]:
            del sys.modules[name]
        raise
    return module
