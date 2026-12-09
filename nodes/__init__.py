"""Node registry for ysc-flowhmr.

ComfyUI's loader takes NODE_CLASS_MAPPINGS or comfy_entrypoint, never both
(nodes.py), so this module exposes only the entrypoint.  Every node declares its
own schema now, so the registry is just the io.ComfyNode subclasses the twelve
modules hold; node_classes() is that list without the async for the tests.
"""

from comfy_api.latest import ComfyExtension, io

from . import body, contact, exporting, loading, metrics, motion, perception, postprocess, segmentation, sole, truncation, utilities, visualize

MODULES = (loading, perception, segmentation, truncation, motion, body, postprocess, contact, sole, exporting, visualize, utilities, metrics)


def _collect():
    """Every node class in MODULES order, by attribute name."""
    classes = []
    for module in MODULES:
        for attribute in sorted(dir(module)):
            value = getattr(module, attribute)
            if isinstance(value, type) and issubclass(value, io.ComfyNode):
                classes.append(value)
    return classes


NODES = tuple(_collect())


def node_classes():
    """The registry as a list, for the parity test and for the entrypoint."""
    return list(NODES)


class FlowHMRExtension(ComfyExtension):
    async def get_node_list(self):
        return node_classes()


async def comfy_entrypoint():
    return FlowHMRExtension()


__all__ = ["comfy_entrypoint", "node_classes"]
