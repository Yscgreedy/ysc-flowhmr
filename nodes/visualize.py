"""Preview nodes: overlays and plots rendered straight back into IMAGE."""

import cv2
import numpy as np
import torch

from comfy_api.latest import io

from ..flowhmr_core import motionops
from ..flowhmr_core.smpl import JOINT_NAMES
from . import _support

CATEGORY = "YSC/FlowHMR/Visualize"

BONES = (
    (0, 1), (0, 2), (1, 4), (2, 5), (4, 7), (5, 8), (7, 10), (8, 11),
    (0, 3), (3, 6), (6, 9), (9, 12), (12, 15), (9, 13), (9, 14),
    (13, 16), (14, 17), (16, 18), (17, 19), (18, 20), (19, 21),
)

JOINTS = io.Custom("JOINTS")
BOXES = io.Custom("FLOWHMR_BOXES")
CAMERA = io.Custom("FLOWHMR_CAMERA")
MOTION = io.Custom("FLOWHMR_MOTION")


class FlowHMRDrawSkeleton(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRDrawSkeleton",
            display_name="Draw Skeleton",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                JOINTS.Input("joints"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Int.Input("thickness", default=2, min=1, max=12, step=1),
                io.Int.Input("radius", default=3, min=0, max=16, step=1),
                io.Combo.Input("mode", options=["orthographic", "camera"], default="orthographic"),
                io.Float.Input("distance", default=2.5, min=0.5, max=20.0, step=0.1),
                CAMERA.Input("camera", optional=True),
            ],
            outputs=[
                io.Image.Output("image"),
            ],
        )

    @classmethod
    def execute(cls, image, joints, index, thickness, radius, mode, distance, camera=None) -> io.NodeOutput:
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        track = joints[index] if joints.dim() == 4 else joints
        track = track.detach().cpu().numpy()
        projected = _project(track, width, height, camera if mode == "camera" else None, distance)
        out = []
        for frame_index, frame in enumerate(frames):
            canvas = frame.copy()
            points = projected[min(frame_index, projected.shape[0] - 1)]
            for start, end in BONES:
                _line(canvas, points[start], points[end], thickness)
            if radius:
                for point in points[:22]:
                    _disc(canvas, point, radius)
            out.append(canvas)
        return io.NodeOutput(_support.frames_to_image(out))


class FlowHMRDrawBoxes(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRDrawBoxes",
            display_name="Draw Person Boxes",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                BOXES.Input("boxes"),
                io.Int.Input("thickness", default=2, min=1, max=12, step=1),
            ],
            outputs=[
                io.Image.Output("image"),
            ],
        )

    @classmethod
    def execute(cls, image, boxes, thickness) -> io.NodeOutput:
        frames = _support.frames_view(image)
        height, width = frames[0].shape[:2]
        boxes = _support.boxes_to_xyxy(boxes, width, height).numpy()
        out = []
        for index, frame in enumerate(frames):
            canvas = frame.copy()
            box = boxes[min(index, len(boxes) - 1)]
            left, top, right, bottom = [int(round(value)) for value in box]
            _rect(canvas, left, top, right, bottom, thickness)
            out.append(canvas)
        return io.NodeOutput(_support.frames_to_image(out))


class FlowHMRMotionCurve(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRMotionCurve",
            display_name="Motion Curve Plot",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Combo.Input("channels", options=["root_velocity", "root_height", "foot_contacts",
                                                    "joint_rotation_norm"],
                               default="root_velocity"),
                io.Int.Input("height", default=320, min=128, max=1024, step=32),
                io.Int.Input("width", default=960, min=256, max=2048, step=32),
            ],
            outputs=[
                io.Image.Output("image"),
            ],
        )

    @classmethod
    def execute(cls, motion, index, channels, height, width) -> io.NodeOutput:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(figsize=(width / 100.0, height / 100.0), dpi=100)
        figure.patch.set_facecolor("white")
        if channels == "root_velocity":
            _plot_velocity(axes, motion, index)
        elif channels == "root_height":
            _plot_height(axes, motion, index)
        elif channels == "foot_contacts":
            _plot_contacts(axes, motion, index)
        else:
            _plot_rotation(axes, motion, index)
        axes.legend(loc="upper right", fontsize=8)
        axes.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.canvas.draw()
        buffer = np.asarray(figure.canvas.buffer_rgba())[..., :3]
        plt.close(figure)
        return io.NodeOutput(torch.from_numpy(buffer.astype(np.float32) / 255.0)[None])


class FlowHMRRootTrajectory(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRRootTrajectory",
            display_name="Root Trajectory Plot",
            category=CATEGORY,
            inputs=[
                MOTION.Input("motion"),
                io.Int.Input("index", default=0, min=0, max=63, step=1),
                io.Int.Input("size", default=640, min=128, max=2048, step=32),
            ],
            outputs=[
                io.Image.Output("image"),
                io.Float.Output("travel_m"),
            ],
        )

    @classmethod
    def execute(cls, motion, index, size) -> io.NodeOutput:
        path = _root_path(motion, index)
        canvas = np.full((size, size, 3), 255, dtype=np.uint8)
        margin = max(8, size // 20)
        span = max(float(np.abs(path).max()), 1e-3)
        scale = (size - 2 * margin) / (2 * span)
        centre = np.array([size / 2, size / 2])
        points = centre + path[:, [0, 2]] * scale
        for start, end in zip(points[:-1], points[1:]):
            _line(canvas, start, end, max(1, size // 256), color=(30, 90, 200))
        if len(points):
            _disc(canvas, points[0], max(3, size // 100), color=(20, 160, 60))
            _disc(canvas, points[-1], max(3, size // 100), color=(200, 40, 40))
        travel = float(np.linalg.norm(np.diff(path[:, [0, 2]], axis=0), axis=-1).sum())
        return io.NodeOutput(torch.from_numpy(canvas.astype(np.float32) / 255.0)[None], travel)


def _project(track, width, height, camera, distance):
    """Root-relative weak perspective, or a pinhole projection through the camera."""
    if camera is None:
        centred = track - track[:, 0:1]
        span = float(np.abs(centred[..., [0, 1]]).max()) or 1.0
        scale = min(width, height) * 0.42 / span
        # Internal FlowHMR coordinates face -Z (+X is body-right, -X is body-left),
        # so a front orthographic overlay maps +X to screen-left.
        x = width / 2 - centred[..., 0] * scale
        y = height / 2 - centred[..., 1] * scale
        return np.stack([x, y], axis=-1)

    rotation = camera["rotation"]
    rotation = rotation if isinstance(rotation, np.ndarray) else rotation.numpy()
    intrinsic = camera.get("intrinsic")
    if intrinsic is None:
        # A static camera carries no intrinsics; assume a square-pixel pinhole
        # whose focal length matches the frame so the body fills the view.
        focal = float(max(width, height))
        intrinsic = np.array([[focal, 0.0, width / 2.0],
                              [0.0, focal, height / 2.0],
                              [0.0, 0.0, 1.0]])
    elif not isinstance(intrinsic, np.ndarray):
        intrinsic = intrinsic.numpy()
    if intrinsic.ndim == 3:
        intrinsic = intrinsic[0]

    frames = track.shape[0]
    if rotation.shape[0] != frames:
        picks = np.linspace(0, rotation.shape[0] - 1, frames).round().astype(int)
        rotation = rotation[picks]
    centred = track - track[:, 0:1]
    # World -> camera rotation, then park the body in front of the lens.
    camera_space = np.einsum("fij,fkj->fki", rotation, centred)
    camera_space[..., 2] += distance
    depth = np.maximum(camera_space[..., 2], 1e-3)
    x = intrinsic[0, 0] * camera_space[..., 0] / depth + intrinsic[0, 2]
    # SMPL-H is Y-up; image rows grow downward, so the vertical axis flips here.
    y = intrinsic[1, 1] * -camera_space[..., 1] / depth + intrinsic[1, 2]
    return np.stack([x, y], axis=-1)


def _line(canvas, start, end, thickness, color=(240, 60, 60)):
    p0 = (int(round(float(start[0]))), int(round(float(start[1]))))
    p1 = (int(round(float(end[0]))), int(round(float(end[1]))))
    cv2.line(canvas, p0, p1, tuple(int(c) for c in color), max(1, int(thickness)), lineType=cv2.LINE_AA)


def _disc(canvas, point, radius, color=(30, 110, 220)):
    center = (int(round(float(point[0]))), int(round(float(point[1]))))
    cv2.circle(canvas, center, max(1, int(radius)), tuple(int(c) for c in color), -1, lineType=cv2.LINE_AA)


def _rect(canvas, left, top, right, bottom, thickness, color=(60, 220, 90)):
    cv2.rectangle(canvas, (int(left), int(top)), (int(right), int(bottom)),
                  tuple(int(c) for c in color), max(1, int(thickness)))


def _root_path(motion, index):
    trans = motion.get("trans")
    if trans is not None:
        track = trans[index] if trans.dim() == 3 else trans
        if track.shape[0] == 1:
            track = track.expand(motion["rot6d"].shape[1], -1)
        return track.detach().cpu().numpy()
    motion = motionops.require_keys(motion, ("pelvis_world",), hint=motionops.TRANS_HINT)
    return motion["pelvis_world"][index].detach().cpu().numpy()


def _plot_velocity(axes, motion, index):
    track = _root_path(motion, index)
    fps = float(motion.get("fps", 30.0))
    velocity = np.diff(track, axis=0) * fps
    axes.plot(velocity[:, 0], label="x (m/s)")
    axes.plot(velocity[:, 2], label="z (m/s)")
    axes.set_title("root velocity")
    axes.set_xlabel("frame")


def _plot_height(axes, motion, index):
    track = _root_path(motion, index)
    axes.plot(track[:, 1], label="root y (m)")
    axes.set_title("root height")
    axes.set_xlabel("frame")


def _plot_contacts(axes, motion, index):
    motion = motionops.require_keys(
        motion, ("foot_contacts",),
        hint="pick another channel, or wire FlowHMR Foot Contact IK so the contacts are computed")
    contacts = motion["foot_contacts"][index].detach().cpu().float().numpy()
    for column in range(contacts.shape[-1]):
        axes.plot(contacts[:, column], label=f"contact {column}")
    axes.set_ylim(-0.1, 1.1)
    axes.set_title("foot contacts")
    axes.set_xlabel("frame")


def _plot_rotation(axes, motion, index):
    rot6d = motion["rot6d"][index].detach().cpu().float()
    norm = rot6d.reshape(rot6d.shape[0], rot6d.shape[1], 3, 2).norm(dim=-1).mean(dim=-1)
    for joint in (0, 3, 12, 15, 18, 19):
        axes.plot(norm[:, joint].numpy(), label=JOINT_NAMES[joint])
    axes.set_title("rotation magnitude")
    axes.set_xlabel("frame")
