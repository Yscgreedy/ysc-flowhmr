"""Writers for the decoded motion, and the reader that closes the loop."""

import os

import folder_paths

from comfy_api.latest import io

from ..flowhmr_core import export
from ..flowhmr_core import tokens as token_files
from . import _support

CATEGORY = "YSC/FlowHMR/Export"

Motion = io.Custom("FLOWHMR_MOTION")
Body = io.Custom("FLOWHMR_BODY")
Tensor = io.Custom("TENSOR")


def _source(path, primary):
    """Resolve a written file: absolute, or a name under input/ or output/.

    Each reader passes the folder it writes to.  That folder is searched first,
    so a name that exists as both a motion npz and a token npz lands on the one
    this node can actually read.
    """
    name = path.strip().strip('"')
    if not name:
        raise ValueError("filename is empty: point it at an npz written by one of the Export nodes")
    if not os.path.splitext(name)[1]:
        name = f"{name}.npz"
    if os.path.isabs(name):
        return _support.require(name if os.path.isfile(name) else None, f"{name} does not exist")
    for root in (folder_paths.get_input_directory(), folder_paths.get_output_directory()):
        for folder in (primary, "", "flowhmr", "flowhmr_tokens"):
            candidate = os.path.join(root, folder, name)
            if os.path.isfile(candidate):
                return candidate
    raise FileNotFoundError(f"{name} is not under input/ or output/ (or their flowhmr/) either: "
                            "pass an absolute path")


def _target(path, prefix, extension):
    if not path.strip():
        base = "flowhmr"
    else:
        base = path.strip()
    if not os.path.splitext(base)[1]:
        base = f"{base}{extension}"
    if not os.path.isabs(base):
        base = os.path.join(folder_paths.get_output_directory(), prefix, base)
    os.makedirs(os.path.dirname(base), exist_ok=True)
    return base


class FlowHMRExportNPZ(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRExportNPZ",
            display_name="Export SMPL-H NPZ",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                Body.Input("body"),
                io.String.Input("filename", default="motion"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
            ],
            outputs=[
                io.String.Output("path"),
                io.String.Output("report"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, motion, body, filename, index) -> io.NodeOutput:
        path = _target(filename, "flowhmr", ".npz")
        fps = float(motion.get("fps", 30.0)) or 30.0
        export.save_npz(motion, body, path, fps, index)
        frames = int(motion["rot6d"].shape[1])
        report = (f"{os.path.basename(path)} | {frames} frames, {frames / fps:.3f} s | "
                  f"fps {fps:g} | mocap_framerate {fps:g} | the rate the decode settled on | "
                  f"schema {export.SCHEMA_VERSION} | producer {export.PRODUCER_VERSION} | "
                  f"truth rot6d (poses is the compatibility view) | "
                  f"fields {', '.join(export.npz_fields(motion))}")
        spans = motion.get("segment_bounds")
        if spans:
            report += " | spans " + " ".join(f"[{int(start)},{int(stop)})" for start, stop in spans)
        return io.NodeOutput(path, report)


class FlowHMRExportTokens(io.ComfyNode):
    """Write the SAM 3D tokens so a later graph can skip the perception pass.

    The tokens are the whole of what the MMDiT conditions on: 3072 floats per
    frame plus the hand boxes Hand Refine crops with.  On a 48 frame shot that
    is 590 KB against 18.7 s of GPU work and 3.5 GB of weights.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRExportTokens",
            display_name="FlowHMR Export Tokens",
            category=CATEGORY,
            inputs=[
                Tensor.Input("tokens"),
                Tensor.Input("hand_boxes"),
                io.String.Input("filename", default="tokens"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Float.Input("fps", default=30.0, min=0.0, max=240.0, step=0.01, optional=True,
                               tooltip="Only recorded in the file: the tokens do not depend on the frame rate."),
            ],
            outputs=[
                io.String.Output("path"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, tokens, hand_boxes, filename, index, fps=30.0) -> io.NodeOutput:
        path = _target(filename, token_files.CACHE_DIR, ".npz")
        return io.NodeOutput(token_files.save(path, tokens, hand_boxes, fps=fps, index=int(index)))


class FlowHMRLoadTokens(io.ComfyNode):
    """The other half: tokens off disk, straight into Assemble FlowHMR Feature.

    Both of SAM 3D Body Tokens' outputs come back, so the load node replaces
    that one node in an existing graph and nothing downstream notices.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRLoadTokens",
            display_name="FlowHMR Load Tokens",
            category=CATEGORY,
            inputs=[
                io.String.Input("filename", default="tokens.npz",
                                tooltip="Absolute path, or a name looked up under input/, output/, or their flowhmr_tokens/ folder."),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
            ],
            outputs=[
                Tensor.Output("tokens"),
                Tensor.Output("hand_boxes"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, filename, index) -> io.NodeOutput:
        payload, info = token_files.read(_source(filename, token_files.CACHE_DIR), int(index))
        report = (f"{info['file']} | {info['frames']} frames x {payload['tokens'].shape[-1]} | "
                  f"hand_boxes {tuple(payload['hand_boxes'].shape)} | {info['fps']:g} fps | "
                  f"source {info['source'] or 'unrecorded'} | created {info['created'] or 'unrecorded'} | "
                  f"{info['size_kb']} KB | keys {', '.join(info['keys'])}")
        return io.NodeOutput(payload["tokens"], payload["hand_boxes"], report)


class FlowHMRExportJSON(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRExportJSON",
            display_name="Export Motion JSON",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                Body.Input("body"),
                io.String.Input("filename", default="motion"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Boolean.Input("include_joints", default=True),
            ],
            outputs=[
                io.String.Output("path"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, motion, body, filename, index, include_joints) -> io.NodeOutput:
        path = _target(filename, "flowhmr", ".json")
        return io.NodeOutput(export.save_json(motion, body, path, float(motion.get("fps", 30.0)), index, include_joints))


class FlowHMRExportCSV(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRExportCSV",
            display_name="Export Joints CSV",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                Body.Input("body"),
                io.String.Input("filename", default="joints"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
            ],
            outputs=[
                io.String.Output("path"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, motion, body, filename, index) -> io.NodeOutput:
        path = _target(filename, "flowhmr", ".csv")
        return io.NodeOutput(export.save_joints_csv(motion, body, path, index))


class FlowHMRExportGLB(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRExportGLB",
            display_name="Export Skinned GLB",
            category=CATEGORY,
            inputs=[
                Motion.Input("motion"),
                Body.Input("body"),
                io.String.Input("filename", default="skeleton"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Float.Input("scale", default=1.0, min=0.01, max=10.0, step=0.01),
                io.Combo.Input("rig", options=list(export.PROFILES), default="smplh", optional=True,
                               tooltip="Bone names written into the GLB: mixamo / rigify / vrm make a retarget constraint set line up without hand mapping."),
            ],
            outputs=[
                io.String.Output("path"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, motion, body, filename, index, scale, rig="smplh") -> io.NodeOutput:
        path = _target(filename, "flowhmr", ".glb")
        return io.NodeOutput(export.save_glb(motion, body, path, float(motion.get("fps", 30.0)), index, scale, rig))


class FlowHMRLoadMotionNPZ(io.ComfyNode):
    """Read a motion back from an SMPL-H npz.

    Export is lossy for anything that reads only `poses`: an axis-angle file
    re-orthonormalises every 6D rotation on the way back in.  This node prefers
    the raw `rot6d` the writer stores beside it, so a clip that goes out and
    comes back measures the same way, and post-processing can iterate on a file
    instead of re-running the graph.  The report says which side of the schema
    the file is on - a schema number and the truth it was read through.
    """

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRLoadMotionNPZ",
            display_name="FlowHMR Load Motion NPZ",
            category=CATEGORY,
            inputs=[
                io.String.Input("filename", default="flowhmr_motion.npz",
                                tooltip="Absolute path, or a name looked up under input/, output/, or their flowhmr/ subfolder."),
                io.Float.Input("fps", default=0.0, min=0.0, max=240.0, step=0.01, optional=True,
                               tooltip="0 keeps the rate stored in the file."),
                io.Int.Input("index", default=0, min=0, max=63, step=1, optional=True,
                             tooltip="Which motion to take when the file holds a batch."),
                Body.Input("body", optional=True,
                           tooltip="Body model this motion will be deformed with. Wire it and the report says whether the file's body_reference matches the loader's variant instead of leaving you to guess."),
            ],
            outputs=[
                Motion.Output("motion"),
                io.String.Output("report"),
            ],
        )

    @classmethod
    def execute(cls, filename, fps=0.0, index=0, body=None) -> io.NodeOutput:
        path = _source(filename, "flowhmr")
        motion, info = export.read_npz(path, int(index), float(fps))
        schema = info["schema_version"]
        note = ""
        if body is not None and body.variant != info["body_reference"]:
            note = (f" | MISMATCH: file says body {info['body_reference']}, the loader holds "
                    f"{body.variant} - set SMPLH Body Loader variant={info['body_reference']}")
        elif body is not None:
            note = f" | body {body.variant} matches the loader"
        report = (f"{info['file']} | {info['frames']} frames, {info['seconds']} s @ {info['fps']} fps | "
                  f"schema {schema if schema is not None else 'none (pre-schema file)'} | "
                  f"producer {info['producer_version'] or 'unrecorded'} | truth {info['truth']} | "
                  f"betas {int(motion['shapes'].shape[-1])} | body {info['body_reference']}{note} | "
                  f"{'with' if info['contacts'] else 'no'} contacts | "
                  f"{'with' if info['ground'] else 'no'} ground | keys {', '.join(info['keys'])}")
        return io.NodeOutput(motion, report)
