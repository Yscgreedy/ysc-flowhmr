"""Preview nodes: overlays and plots rendered straight back into IMAGE."""

import math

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

BONE_RGB = (240, 60, 60)
JOINT_RGB = (30, 110, 220)
GRID_RGB = (80, 80, 80)

JOINTS = io.Custom("JOINTS")
BOXES = io.Custom("FLOWHMR_BOXES")
CAMERA = io.Custom("FLOWHMR_CAMERA")
MOTION = io.Custom("FLOWHMR_MOTION")
BODY = io.Custom("FLOWHMR_BODY")


def _resolve_joints_track(joints, motion, body, index):
    if joints is not None:
        track = joints[index] if joints.dim() == 4 else joints
        return track.detach().cpu().numpy()
    if motion is not None and body is not None:
        rot6d = motion["rot6d"]
        if index >= rot6d.shape[0]:
            raise IndexError(f"batch is {rot6d.shape[0]}, cannot pick {index}")
        rot6d_i = rot6d[index:index + 1]
        shapes_i = motion["shapes"][index:index + 1]
        trans = motion.get("trans")
        trans_i = None if trans is None else trans[index:index + 1]
        body = body.to(rot6d_i.device)
        with torch.inference_mode():
            evaluated = body.joints(rot6d_i, shapes_i, trans_i)
        return evaluated[0].detach().cpu().numpy()
    raise ValueError("FlowHMRPreview3D requires either joints or both motion and body")


class FlowHMRPreview3D(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="FlowHMRPreview3D",
            display_name="Preview Skeleton (2D / 3D)",
            category=CATEGORY,
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("layout", options=["side_by_side_3d", "overlay"], default="side_by_side_3d"),
                JOINTS.Input("joints", optional=True,
                             tooltip="Pre-evaluated 3D joints. Optional when motion and body are wired."),
                MOTION.Input("motion", optional=True,
                             tooltip="Optional motion (used with body when joints is unwired)."),
                BODY.Input("body", optional=True,
                           tooltip="Optional SMPL-H body (used with motion when joints is unwired)."),
                BOXES.Input("boxes", optional=True,
                            tooltip="Tracked person boxes; fits the 2D overlay skeleton to each frame's box height and bottom."),
                CAMERA.Input("camera", optional=True),
                io.Int.Input("index", default=0, min=0, max=63, step=1, optional=True),
                io.Combo.Input("mode", options=["orthographic", "camera"], default="orthographic", optional=True),
                io.Float.Input("distance", default=2.5, min=0.5, max=20.0, step=0.1, optional=True),
                io.Int.Input("thickness", default=2, min=1, max=12, step=1, optional=True),
                io.Int.Input("radius", default=3, min=0, max=16, step=1, optional=True),
                io.Float.Input("yaw_start_deg", default=15.0, min=-360.0, max=360.0, step=1.0, optional=True),
                io.Float.Input("yaw_step_deg", default=5.0, min=-45.0, max=45.0, step=0.5, optional=True),
                io.Int.Input("height", default=720, min=256, max=1440, step=16, optional=True),
            ],
            outputs=[
                io.Image.Output("image"),
            ],
        )

    @classmethod
    def execute(cls, image, layout="side_by_side_3d", joints=None, motion=None, body=None,
                boxes=None, camera=None, index=0, mode="orthographic", distance=2.5,
                thickness=2, radius=3, yaw_start_deg=15.0, yaw_step_deg=5.0, height=720) -> io.NodeOutput:
        frames = _support.frames_view(image)
        source_height, source_width = frames[0].shape[:2]
        track = _resolve_joints_track(joints, motion, body, int(index))
        if boxes is not None and mode == "orthographic":
            overlay = _fit_to_boxes(track, boxes, source_width, source_height)
        else:
            overlay = _project(track, source_width, source_height, camera if mode == "camera" else None, distance)
        if layout == "overlay":
            out = []
            for frame_index, frame in enumerate(frames):
                canvas = frame.copy()
                _draw_skeleton(canvas, overlay[min(frame_index, overlay.shape[0] - 1)], thickness, radius)
                out.append(canvas)
            return io.NodeOutput(_support.frames_to_image(out))
        # Round to an even width so H.264 / VHS_VideoCombine encoders accept the output.
        left_width = max(2, int(round(source_width * height / source_height / 2.0)) * 2)
        left_scale = np.array([left_width / source_width, height / source_height], dtype=np.float32)
        body_y = track[:, :22, 1]
        clip_span = max(float(np.percentile(body_y.max(axis=1) - body_y.min(axis=1), 90)), 1.4)
        clip_min = float(np.percentile(body_y.min(axis=1), 10))
        floor_offset = 0.0 if abs(clip_min) < 0.5 else clip_min
        out = []
        for frame_index, frame in enumerate(frames):
            canvas = cv2.resize(frame, (left_width, height))
            _draw_skeleton(canvas, overlay[min(frame_index, overlay.shape[0] - 1)] * left_scale,
                           max(1, height // 256), max(2, height // 160))
            yaw = math.radians(yaw_start_deg + frame_index * yaw_step_deg)
            out.append(np.hstack([
                canvas,
                _skeleton_view(track[min(frame_index, len(track) - 1)], yaw, height,
                               clip_span=clip_span, floor_offset=floor_offset),
            ]))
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


def _orthographic(track, width, height):
    """Root-relative weak perspective that fits the body to the frame."""
    centred = track - track[:, 0:1]
    span = float(np.abs(centred[..., [0, 1]]).max()) or 1.0
    scale = min(width, height) * 0.42 / span
    # Internal FlowHMR coordinates face -Z (+X is body-right, -X is body-left),
    # so a front orthographic overlay maps +X to screen-left.
    x = width / 2 - centred[..., 0] * scale
    y = height / 2 - centred[..., 1] * scale
    return np.stack([x, y], axis=-1)


def _fit_to_boxes(track, boxes, width, height):
    """Scale each frame's skeleton into its person box and stand it on the box bottom."""
    boxes = _support.boxes_to_xyxy(boxes, width, height).numpy()
    out = []
    for index, points in enumerate(track):
        box = boxes[min(index, len(boxes) - 1)]
        # The head and ankle joints sit inside the body, so reach past them for
        # the crown and the sole: only those two heights span the box.
        top = max(float(points[15, 1]) + 0.22, float(points[:, 1].max()) + 0.05)
        bottom = min(float(min(points[7, 1], points[8, 1])) - 0.07, float(points[:, 1].min()))
        scale = (box[3] - box[1]) / max(top - bottom, 1e-3)
        middle = (float(points[:, 0].min()) + float(points[:, 0].max())) * 0.5
        x = (box[0] + box[2]) * 0.5 - (points[:, 0] - middle) * scale
        y = box[3] - (points[:, 1] - bottom) * scale
        out.append(np.stack([x, y], axis=-1))
    return np.stack(out, axis=0)


def _skeleton_view(points, yaw, size, *, clip_span=None, floor_offset=0.0):
    """One square panel: a frame's skeleton turned to yaw, standing on a tilted 1 m grid."""
    canvas = np.full((size, size, 3), 24, dtype=np.uint8)
    ground = size * 0.80
    span = clip_span if clip_span is not None else max(float(points[:22, 1].max() - points[:22, 1].min()), 1.4)
    scale = size * 0.62 / max(span, 1e-3)
    # FlowHMR faces -Z, so add pi to yaw so yaw=0 looks at the dancer's front.
    cos_y, sin_y = math.cos(yaw + math.pi), math.sin(yaw + math.pi)
    elev = math.radians(16.0)
    cos_e, sin_e = math.cos(elev), math.sin(elev)

    def screen(batch):
        """Turn about Y, tilt by camera elevation, and project orthographically."""
        rx = batch[:, 0] * cos_y + batch[:, 2] * sin_y
        rz = -batch[:, 0] * sin_y + batch[:, 2] * cos_y
        up = batch[:, 1] * cos_e - rz * sin_e
        return np.stack([size * 0.5 + rx * scale, ground - up * scale], axis=-1)

    # Scroll the 0.25 m floor grid opposite root XZ travel so stepping reads clearly.
    step = 0.25
    ox = -(float(points[0, 0]) % step)
    oz = -(float(points[0, 2]) % step)
    xs = [k * step + ox for k in range(-4, 5)]
    zs = [k * step + oz for k in range(-4, 5)]
    segments = ([[[x, 0.0, -1.0], [x, 0.0, 1.0]] for x in xs]
                + [[[-1.0, 0.0, z], [1.0, 0.0, z]] for z in zs])
    for start, end in screen(np.asarray(segments, dtype=np.float32).reshape(-1, 3)).reshape(-1, 2, 2):
        _line(canvas, start, end, 1, color=GRID_RGB)

    body = points[:22].copy()
    body[:, 0] -= points[0, 0]
    body[:, 2] -= points[0, 2]
    body[:, 1] -= floor_offset
    depth = -body[:, 0] * sin_y + body[:, 2] * cos_y
    shade = 0.45 + 0.55 * (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-3)
    points_2d = screen(body)
    thickness = max(2, size // 220)
    for start, end in sorted(BONES, key=lambda bone: (depth[bone[0]] + depth[bone[1]]) * 0.5):
        _line(canvas, points_2d[start], points_2d[end], thickness,
              color=_shade(BONE_RGB, float(shade[start] + shade[end]) * 0.5))
    for joint in range(22):
        _disc(canvas, points_2d[joint], max(2, size // 160), color=_shade(JOINT_RGB, float(shade[joint])))
    return canvas


def _draw_skeleton(canvas, points, thickness, radius):
    for start, end in BONES:
        _line(canvas, points[start], points[end], thickness)
    if radius:
        for point in points[:22]:
            _disc(canvas, point, radius)


def _shade(color, shade):
    return tuple(int(round(value * shade)) for value in color)


def _project(track, width, height, camera, distance):
    """Root-relative weak perspective, or a pinhole projection through the camera."""
    if camera is None:
        return _orthographic(track, width, height)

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
    # The same -Z facing as the orthographic view puts body-right (+X) on the left.
    x = intrinsic[0, 0] * -camera_space[..., 0] / depth + intrinsic[0, 2]
    # SMPL-H is Y-up; image rows grow downward, so the vertical axis flips here.
    y = intrinsic[1, 1] * -camera_space[..., 1] / depth + intrinsic[1, 2]
    return np.stack([x, y], axis=-1)


def _line(canvas, start, end, thickness, color=BONE_RGB):
    p0 = (int(round(float(start[0]))), int(round(float(start[1]))))
    p1 = (int(round(float(end[0]))), int(round(float(end[1]))))
    cv2.line(canvas, p0, p1, tuple(int(c) for c in color), max(1, int(thickness)), lineType=cv2.LINE_AA)


def _disc(canvas, point, radius, color=JOINT_RGB):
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
