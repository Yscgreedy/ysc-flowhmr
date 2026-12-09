"""FlowHMR motion sampler: features in, SMPL-H motion out.

This is the inference half of upstream `flowhmr/pipeline/pipeline_v2m.py`.
Training losses, the GRPO path, and the dataset code are gone; the sampling
loop, the 491 dim motion codec, and the checkpoint geometry are preserved.
"""

import json
from pathlib import Path

import torch

from .compat import load_object
from .inpainting import (DEFAULT_GAMMA, DEFAULT_MAX_GRAD_NORM, GuidedFlowConfig,
                         guidance_callable)
from .motionops import require_keys
from .config import LATENT_DIM, MOTION_COMPONENTS, NUM_JOINTS, load_config, validate_config

# euler is upstream's configured default; the rest trade model calls for accuracy.
SOLVERS = ("euler", "midpoint", "heun", "rk4")

# Time base.  One latent step is 1/fps seconds of clip: fps comes from the
# checkpoint, so a clip shot at another rate either walks onto that grid or goes
# in as it is with its own rate stamped on the result.
FPS_MODES = ("auto", "strict", "off")
# 29.97 and 30.00 are the same clip; 2% is below the one frame a retime reads.
FPS_TOLERANCE = 0.02


def resolve_rate(explicit, model_fps):
    """The rate the incoming frames really sit at, and where that number came from."""
    rate = float(explicit)
    if rate > 0.0:
        return rate, "declared"
    return float(model_fps), "assumed"


def subsample_index(frames, ratio):
    """The frames that land on a grid `ratio` times coarser than the clip's own.

    An integer ratio (60, 120) is a plain stride, so the kept frames are exactly
    the ones a camera running at the model rate would have taken.  Anything else
    is the even spread FlowHMRLatentResample already uses.
    """
    stride = round(ratio)
    if abs(ratio - stride) < 1e-6:
        return torch.arange(0, int(frames), int(stride))
    count = max(1, int(round(frames / ratio)))
    return torch.linspace(0, frames - 1, count).round().long()


def frames_normalize(frames, rate, model_fps, mode="auto"):
    """Walk a clip shot at `rate` onto the model's time base.

    Over the model rate the frames are subsampled, so the network sees the
    sampling it was trained on.  Under it they go in untouched and the real rate
    goes into the result: "auto" never invents the frames that are missing, and
    "strict" only does the half of that job which drops frames today.

    -> (index or None, effective_fps, fps_basis, note)
    """
    frames = int(frames)
    model_fps = float(model_fps)
    if mode not in FPS_MODES:
        raise ValueError(f"Unknown fps_mode {mode!r}; expected one of {FPS_MODES}")
    rate = float(rate) if float(rate) > 0.0 else model_fps
    if mode == "off":
        return None, model_fps, "off", "fps_mode=off: frames and time base left at the model rate"
    if abs(rate - model_fps) <= FPS_TOLERANCE * model_fps:
        return None, model_fps, "model", ""
    if rate > model_fps:
        index = subsample_index(frames, rate / model_fps)
        if index.numel() >= frames:
            return None, model_fps, "model", ""
        return index, model_fps, "subsampled", (f"kept {int(index.numel())} of {frames} frames: "
                                                f"{rate:g} fps put on the {model_fps:g} fps grid")
    return None, rate, "domain-shift", (f"{rate:g} fps kept as shot: no frames are resynthesised "
                                        f"to reach the trained {model_fps:g} fps")


def frame_budget(frames, fps, max_frame, model_fps):
    """The frame cap read as what it means: seconds of clip.

    max_frame counts frames, but the number exists to bound a duration (360
    frames at the trained 30 fps is 12 s).  A slower clip runs out of time while
    still fitting the count, so the report has to say which one gave.
    """
    frames = int(frames)
    fps = float(fps) if float(fps) > 0.0 else float(model_fps)
    seconds = frames / fps
    limit = float(max_frame) / float(model_fps)
    return {"frames": frames, "max_frames": int(max_frame), "seconds": seconds,
            "limit_seconds": limit, "over": seconds > limit,
            "by_frames": frames > int(max_frame)}


MEAN_STD_COMPONENTS = (
    ("smooth_root_vel", "smooth_root_vel", ()),
    ("smooth_root_pos", "smooth_root_pos", ()),
    ("local_joints_positions", "local_joints_positions", (52, 3)),
    ("global_rot_data", "global_rot_data", (52, 6)),
    ("local_rot_data", "local_rot_data", (52, 6)),
    ("rep_shapes", "shapes", ()),
    ("rep_foot_contacts", "foot_contacts", ()),
)


def _component_splits():
    return [width for _, width in MOTION_COMPONENTS]


def _length_to_mask(lengths, max_len):
    if lengths.ndim == 1:
        lengths = lengths.unsqueeze(1)
    return torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths


def _as_latent_batch(value, batch, frames, device, name):
    """(B, T, 491) from (T, 491) or (1/B, T, 491), broadcast over the seed batch."""
    tensor = (value.to(device=device, dtype=torch.float32) if torch.is_tensor(value)
              else torch.as_tensor(value, dtype=torch.float32, device=device))
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 3 or tensor.shape[-1] != LATENT_DIM:
        raise ValueError(f"{name} must be (T, {LATENT_DIM}) or (B, T, {LATENT_DIM}), got {tuple(tensor.shape)}")
    if tensor.shape[1] != frames:
        raise ValueError(f"{name} has {tensor.shape[1]} frames, the feature has {frames}")
    if tensor.shape[0] == 1 and batch > 1:
        tensor = tensor.expand(batch, -1, -1)
    if tensor.shape[0] != batch:
        raise ValueError(f"{name} has batch {tensor.shape[0]}, the sampler is running {batch}")
    return tensor


def _profile_shapes(stats, subject_profile):
    """Normalized (16,) betas from a SubjectProfile, or None when it has none."""
    if not isinstance(subject_profile, dict):
        return None
    shapes = subject_profile.get("shapes")
    if shapes is None:
        return None
    if stats is None:
        raise ValueError("subject_profile.shape anchoring needs the model's motion statistics")
    tensor = torch.as_tensor(shapes.detach().cpu() if torch.is_tensor(shapes) else shapes,
                             dtype=torch.float32).reshape(-1)
    if tensor.numel() < 16:
        tensor = torch.cat([tensor, torch.zeros(16 - tensor.numel(), dtype=torch.float32)])
    mean, std = stats["rep_shapes"]
    return (tensor[:16].to(device=mean.device) - mean.reshape(-1)) / std.reshape(-1)


def _manual_seed_noise(shape, seed, device):
    """The ODE's starting state, float32 whatever the net runs at.

    Only the network's own forward pass is worth bf16; the step arithmetic that
    accumulates on top of it is not, and a bf16 state would round every step.
    """
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(shape, generator=generator, dtype=torch.float32).to(device=device)


PREFIXES = ("motion_transformer.", "model.motion_transformer.", "network.",
            "module.motion_transformer.", "")


def _locate_weights(checkpoint, target_keys):
    """Find the sub-dictionary that holds the MMDiT weights.

    Official checkpoints wrap the tensors as {"model_state_dict": {...}, "epoch": ...}
    and prefix every key with "motion_transformer.".  The wrapping and the prefix
    have differed between releases, so both are detected rather than assumed:
    every nested dict is scored by how many of its (prefix-stripped) keys are
    tensors the built network actually asks for.
    """
    best_overlap, best_weights = 0, None
    stack = [checkpoint]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        for prefix in PREFIXES:
            stripped = {key[len(prefix):]: value for key, value in node.items()
                        if isinstance(key, str) and key.startswith(prefix)
                        and isinstance(value, torch.Tensor)}
            overlap = len(stripped.keys() & target_keys)
            if overlap > best_overlap:
                best_overlap, best_weights = overlap, stripped
        stack.extend(value for value in node.values() if isinstance(value, dict))
    if not best_weights:
        raise ValueError("Checkpoint contains no motion transformer weights")
    return best_weights


class FlowHMRModel:
    """Loaded MMDiT plus the motion statistics it decodes with."""

    def __init__(self, network, stats, config, checkpoint_path, dtype, device, compiled=False):
        self.network = network
        self.stats = stats
        self.config = config
        self.checkpoint_path = str(checkpoint_path)
        self.dtype = dtype
        self.device = device
        self.compiled = bool(compiled)
        self.validation_steps = int(config["train_pipeline_args"]["infer_noise_scheduler_cfg"]["validation_steps"])
        self.fps = float(config["train_pipeline_args"].get("fps", 30.0))
        self.pred_type = config["train_pipeline_args"].get("pred_type", "x1")
        self.motion_style = config["train_pipeline_args"].get("motion_style", "basic")
        self.max_frame = int(config.get("max_frame", 360))
        self._splits = _component_splits()
        self._names = [name for name, _ in MOTION_COMPONENTS]

    @property
    def latent_dim(self):
        return LATENT_DIM

    def parameters(self):
        return self.network.parameters()

    def to(self, device, dtype=None):
        self.network.to(device=device, dtype=dtype or self.dtype)
        self.device = torch.device(device)
        self.dtype = dtype or self.dtype
        # Statistics stay float32: they denormalise a 491 dim vector, not model activations.
        self.stats = {key: (mean.to(device=device, dtype=torch.float32), std.to(device=device, dtype=torch.float32))
                      for key, (mean, std) in self.stats.items()}
        return self

    def activate(self, device):
        """Move the weights onto `device` if they are somewhere else."""
        device = torch.device(device)
        if device == self.device:
            return self
        self.to(device)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    # ---------------------------------------------------------------- sampling

    def _conditioning(self, feature, cfg_scale, length, repeat, dtype, vtxt=None):
        """One row per seed, then the unconditional half of CFG behind them.

        The rows are laid out as [unconditional..., conditional...] before the
        sampling loop starts: `velocity` halves the batch to pair the two, so a
        row built per seed first would pair one seed's unconditional prediction
        with the next seed's conditional one and the difference would be noise.

        `vtxt` is the learned-conditioning slot: every graph before Stage C
        leaves it None and gets the same zeros upstream does, while a future
        fine-tune can pass a tensor here without a second conditioning path.
        """
        feat = feature["feature"].to(device=self.device, dtype=dtype)
        camera = feature["camera_R"].to(device=self.device, dtype=dtype)
        if feat.dim() == 2:
            feat = feat.unsqueeze(0)
        if camera.dim() == 2:
            camera = camera.unsqueeze(0)
        frames = feat.shape[1]
        ctxt = {"feature": feat, "camera_R": camera}
        if repeat > 1:
            ctxt = {key: value.repeat((repeat,) + (1,) * (value.dim() - 1)) for key, value in ctxt.items()}
        if cfg_scale > 1.0:
            # The unconditional row keeps the camera and drops the feature, as upstream does.
            ctxt = {key: torch.cat([torch.zeros_like(value) if key == "feature" else value, value], dim=0)
                    for key, value in ctxt.items()}
        rows = ctxt["feature"].shape[0]
        mask = _length_to_mask(torch.tensor([length], device=self.device), frames)
        mask = mask.repeat((rows,) + (1,) * (mask.dim() - 1))
        if vtxt is None:
            vtxt = torch.zeros((rows, 1, self.network.vtxt_input_dim), device=self.device, dtype=dtype)
        else:
            vtxt = self._external_vtxt(vtxt, rows, dtype)
        return ctxt, vtxt, mask

    def _external_vtxt(self, value, rows, dtype):
        """A caller-supplied vtxt, broadcast to the conditioning rows."""
        tensor = (value.to(device=self.device, dtype=dtype) if torch.is_tensor(value)
                  else torch.as_tensor(value, dtype=dtype, device=self.device))
        if tensor.dim() == 1:
            tensor = tensor.reshape(1, 1, -1)
        elif tensor.dim() == 2:
            tensor = tensor.unsqueeze(1)
        if tensor.dim() != 3 or tensor.shape[-1] != self.network.vtxt_input_dim:
            raise ValueError(f"vtxt must end in ({self.network.vtxt_input_dim},), got {tuple(tensor.shape)}")
        if tensor.shape[0] == 1 and rows > 1:
            tensor = tensor.expand(rows, -1, -1)
        if tensor.shape[0] != rows:
            raise ValueError(f"vtxt has {tensor.shape[0]} rows, the conditioning has {rows}")
        return tensor

    def sample(self, feature, steps=None, cfg_scale=1.0, seed=0, batch_seeds=None, solver="euler",
               progress_callback=None, latent_mask=None, reference_latent=None,
               offscreen_cfg_scale=None, subject_profile=None, guidance=None, vtxt=None):
        """Flow integration of the 491 dim latent; euler reproduces upstream exactly.

        The optional Stage A/B arguments default to None and leave every
        operation below untouched, so a graph that asks for none of them gets
        the same bits it got before they existed:

        * ``latent_mask`` / ``reference_latent`` hold the visible dimensions on
          the rectified-flow trajectory ``(1 - t) eps + t x1`` while the rest
          evolve under the MMDiT prior.
        * ``offscreen_cfg_scale`` gives released dimensions their own CFG
          strength, so incomplete visual tokens do not over-drive them.
        * ``subject_profile`` locks ``471:487`` to the profile's normalized betas.
        * ``guidance`` is a Stage B callable (or a GuidedFlowConfig) returning a
          gradient in x1 space; it runs under ``torch.enable_grad`` while the
          MMDiT itself stays under ``torch.no_grad`` (or inference mode when no
          guidance is active).
        * ``vtxt`` is a caller-supplied conditioning tensor; None keeps the
          zeros every earlier graph used, so Stage C can pass a learned vtxt
          through the same slot without touching the loop.
        """
        if solver not in SOLVERS:
            raise ValueError(f"Unknown solver {solver!r}; expected one of {SOLVERS}")
        steps = int(steps or self.validation_steps)
        seeds = list(batch_seeds) if batch_seeds else [int(seed)]
        dtype = self.dtype
        frames = feature["feature"].shape[-2] if feature["feature"].dim() == 3 else feature["feature"].shape[0]
        length = int(frames)

        noise = torch.cat([
            _manual_seed_noise((1, frames, self.latent_dim), value, self.device) for value in seeds
        ], dim=0)
        mask = (None if latent_mask is None else
                _as_latent_batch(latent_mask, noise.shape[0], frames, self.device, "latent_mask"))
        reference = (None if reference_latent is None else
                     _as_latent_batch(reference_latent, noise.shape[0], frames, self.device,
                                      "reference_latent"))
        profile_shapes = (_profile_shapes(getattr(self, "stats", None), subject_profile)
                          if subject_profile else None)
        if profile_shapes is not None:
            if reference is not None:
                reference = reference.clone()
                reference[..., 471:487] = profile_shapes
            if mask is not None:
                mask = mask.clone()
                mask[..., 471:487] = 1.0

        cfg_map = None
        if mask is not None and offscreen_cfg_scale is not None and cfg_scale > 1.0:
            cfg_map = mask * float(cfg_scale) + (1.0 - mask) * float(offscreen_cfg_scale)

        ctxt, vtxt, mask_temporal = self._conditioning(feature, cfg_scale, length, noise.shape[0],
                                                       dtype, vtxt)

        do_cfg = cfg_scale > 1.0
        x = noise
        grid = torch.linspace(0, 1, steps + 1, device=self.device, dtype=torch.float32)
        t_eps = 1.0 / steps

        # Unwrap torch.compile OptimizedModule when present so invariant
        # conditioning + attention masks/plans are built once outside the ODE loop.
        orig_network = getattr(self.network, "_orig_mod", self.network)
        prepared = None

        guided = guidance is not None
        gamma, max_grad_norm = 1.0, 1.0
        if guided:
            # Duck-typed as well as isinstance: a test process that imported the
            # package by two paths gets two GuidedFlowConfig classes, and the
            # configuration is data either way.
            config_like = (isinstance(guidance, GuidedFlowConfig) or
                           (not callable(guidance) and hasattr(guidance, "intent")
                            and hasattr(guidance, "guidance_scale")))
            if config_like:
                gamma = float(getattr(guidance, "gamma", DEFAULT_GAMMA))
                max_grad_norm = float(getattr(guidance, "max_grad_norm", DEFAULT_MAX_GRAD_NORM))
                guidance = guidance_callable(self, guidance, latent_mask=mask,
                                             reference_latent=reference,
                                             subject_profile=subject_profile)
            else:
                gamma, max_grad_norm = DEFAULT_GAMMA, DEFAULT_MAX_GRAD_NORM
        last_x1 = {}

        def velocity(t, value):
            # A multi-stage solver evaluates past the last grid point; the x1 form
            # divides by (1 - t), so the evaluation time stops one step short of 1.
            t = t.clamp(max=1.0 - t_eps)
            x_input = torch.cat([value, value], dim=0) if do_cfg else value
            # The state stays float32; only the forward pass pays for the half precision.
            forward_kwargs = {"prepared_conditioning": prepared} if prepared is not None else {}
            pred = self.network(
                x=x_input.to(dtype),
                ctxt_input=ctxt,
                vtxt_input=vtxt,
                timesteps=t.expand(x_input.shape[0]).to(dtype),
                x_mask_temporal=mask_temporal,
                ctxt_mask_temporal=mask_temporal,
                **forward_kwargs,
            ).float()
            if self.pred_type == "velocity":
                out = pred
            elif self.pred_type == "x1":
                out = (pred - x_input) / (1.0 - t).clamp_min(t_eps)
            elif self.pred_type == "x1raw":
                out = pred - (torch.cat([noise, noise], dim=0) if do_cfg else noise)
            else:
                raise ValueError(f"Unsupported pred_type {self.pred_type!r}")
            if do_cfg:
                base, text = out.chunk(2, dim=0)
                scale = cfg_map if cfg_map is not None else cfg_scale
                out = base + scale * (text - base)
            if guided:
                if self.pred_type in ("x1", "x1raw"):
                    estimate = pred
                    if do_cfg:
                        base, text = estimate.chunk(2, dim=0)
                        estimate = base + (cfg_map if cfg_map is not None else cfg_scale) * (text - base)
                else:
                    estimate = value + (1.0 - t).clamp_min(0.0) * out
                last_x1["value"] = estimate
            return out

        # Steps run over a 460M parameter net: keeping the graph would cost more
        # memory than the weights themselves.  Guidance is the one exception:
        # it needs a grad-enabled island around its own loss, which is not
        # allowed to live inside an InferenceMode context, so that case swaps
        # the outer context to no_grad and still never backprops through the net.
        with (torch.no_grad() if guided else torch.inference_mode()):
            if hasattr(orig_network, "prepare_conditioning"):
                prepared = orig_network.prepare_conditioning(
                    bsz=ctxt["feature"].shape[0],
                    motion_len=frames,
                    ctxt_input=ctxt,
                    vtxt_input=vtxt,
                    x_mask_temporal=mask_temporal,
                    ctxt_mask_temporal=mask_temporal,
                    dtype=dtype,
                )
            for index in range(steps):
                t, dt = grid[index], grid[index + 1] - grid[index]
                if solver == "euler":
                    x = x + dt * velocity(t, x)
                elif solver == "midpoint":
                    first = velocity(t, x)
                    x = x + dt * velocity(t + dt * 0.5, x + dt * 0.5 * first)
                elif solver == "heun":
                    first = velocity(t, x)
                    x = x + dt * 0.5 * (first + velocity(t + dt, x + dt * first))
                else:
                    first = velocity(t, x)
                    second = velocity(t + dt * 0.5, x + dt * 0.5 * first)
                    third = velocity(t + dt * 0.5, x + dt * 0.5 * second)
                    x = x + dt / 6.0 * (first + 2.0 * second + 2.0 * third
                                        + velocity(t + dt, x + dt * third))
                if mask is not None and reference is not None:
                    # The visible half is a measurement, so it rides the same
                    # straight path the model is integrating and is re-anchored
                    # after every step; only the released half drifts.
                    t_next = grid[index + 1]
                    trajectory = (1.0 - t_next) * noise + t_next * reference
                    x = x * (1.0 - mask) + trajectory * mask
                if guided:
                    x = _apply_guidance(guidance, x, last_x1.get("value"), grid[index + 1],
                                        gamma, max_grad_norm, mask)
                if progress_callback is not None:
                    progress_callback(index + 1, steps)
            if profile_shapes is not None:
                x = x.clone()
                x[..., 471:487] = profile_shapes

        return x.detach()

    # ---------------------------------------------------------------- time base

    def timebase(self, feature, source_fps=0.0, mode="auto"):
        """Put a feature sequence on the model's time base.

        The conditioning carries one row per frame and nothing in the tensor says
        what rate they were shot at, so the rate arrives beside it and the frames
        that land on the trained grid are picked here.
        """
        frames = int(feature["feature"].shape[-2])
        rate, declared = resolve_rate(source_fps, self.fps)
        index, effective, basis, note = frames_normalize(frames, rate, self.fps, mode)
        if declared == "assumed":
            # Nothing said what rate these frames were shot at, so the trained one
            # stands in for it and the report says the number was assumed.
            basis = "assumed" if basis == "model" else basis
            assume = (f"source_fps not wired: {self.fps:g} fps assumed, so a clip shot at another "
                      f"rate is taken at this one")
            note = "; ".join(part for part in (note, assume) if part)
        if index is not None:
            context = feature["feature"]
            camera = feature["camera_R"]
            # camera_R arrives as (T, 9) from a loader and as (1, T, 9) once a pass
            # has batched it; the frames are one axis in from the end either way.
            feature = {**feature,
                       "feature": context.index_select(context.dim() - 2, index.to(context.device)),
                       "camera_R": camera.index_select(camera.dim() - 2, index.to(camera.device))}
        return feature, {"source_fps": rate, "effective_fps": effective, "fps_basis": basis,
                         "frames": frames, "kept": int(index.numel()) if index is not None else frames,
                         "note": note}

    # ---------------------------------------------------------------- decoding

    def _denorm(self, key, value, slice_index=None):
        mean, std = self.stats[key]
        if slice_index is not None:
            mean, std = mean[..., slice_index], std[..., slice_index]
        return value * std + mean

    def encode_latent(self, motion, step_seconds=None):
        """Motion fields -> the (B, T, 491) normalized latent decode_latent inverts.

        Every slice is the exact inverse of its decode: the same statistics,
        the same component order, and the same root-time convention.  Two
        quantities have no inverse by construction and are written as their
        decode's fixed point: the first root velocity (decode starts the track
        at zero and never reads it) and a per-frame shape track (decode keeps
        the temporal mean only).  Both are exact when the motion came out of
        ``decode_latent``, which is what the inpainting pass re-encodes.
        """
        if step_seconds is not None and abs(1.0 / float(step_seconds) - self.fps) <= 1e-9 * self.fps:
            step_seconds = None
        joints = motion.get("local_joints_positions")
        root = motion.get("smooth_root_pos")
        if not torch.is_tensor(joints) or not torch.is_tensor(root):
            raise ValueError("encode_latent needs local_joints_positions and smooth_root_pos")
        if joints.dim() == 3:
            joints = joints.unsqueeze(0)
        if root.dim() == 2:
            root = root.unsqueeze(0)
        if joints.dim() != 4 or joints.shape[-2:] != (NUM_JOINTS, 3):
            raise ValueError(f"local_joints_positions must be (B, T, {NUM_JOINTS}, 3), "
                             f"got {tuple(joints.shape)}")
        batch, frames = joints.shape[:2]
        if root.shape[:2] != (batch, frames) or root.shape[-1] != 3:
            raise ValueError(f"smooth_root_pos must be (B, T, 3), got {tuple(root.shape)}")
        joints = joints.to(device=self.device, dtype=torch.float32)
        root = root.to(device=self.device, dtype=torch.float32)

        rotations = motion.get("rot6d")
        if not torch.is_tensor(rotations):
            root_rot, body_rot = motion.get("root_rot6d"), motion.get("body_rot6d")
            if torch.is_tensor(root_rot) and torch.is_tensor(body_rot):
                rotations = torch.cat([root_rot[:, :, None], body_rot], dim=2)
        if not torch.is_tensor(rotations):
            raise ValueError("encode_latent needs rot6d (or root_rot6d and body_rot6d)")
        if rotations.dim() == 3:
            rotations = rotations.unsqueeze(0)
        rotations = rotations.to(device=self.device, dtype=torch.float32)
        if rotations.shape[:2] != (batch, frames) or rotations.shape[-2:] != (NUM_JOINTS, 6):
            raise ValueError(f"rot6d must be (B, T, {NUM_JOINTS}, 6), got {tuple(rotations.shape)}")

        shapes = self._per_frame(motion.get("shapes"), batch, frames, 16, "shapes")
        contacts = self._per_frame(motion.get("foot_contacts"), batch, frames, 4, "foot_contacts")

        velocity = torch.zeros((batch, frames, 2), device=self.device, dtype=torch.float32)
        if frames > 1:
            delta = root[:, 1:, [0, 2]] - root[:, :-1, [0, 2]]
            if step_seconds is None:
                velocity[:, 1:] = delta * self.fps
            else:
                velocity[:, 1:] = delta / float(step_seconds)

        parts = [
            self._norm("smooth_root_vel", velocity, [0, 2]),
            self._norm("smooth_root_pos", root[..., 1:2], [1]),
            self._norm("local_joints_positions", joints),
            self._norm("local_rot_data", rotations),
            self._norm("rep_shapes", shapes),
            self._norm("rep_foot_contacts", contacts),
        ]
        return torch.cat([part.reshape(batch, frames, -1) for part in parts], dim=-1)

    def _per_frame(self, value, batch, frames, width, name):
        """(B, T, width) from a per-clip, per-batch or per-frame component."""
        if not torch.is_tensor(value):
            raise ValueError(f"encode_latent needs {name}")
        tensor = value.to(device=self.device, dtype=torch.float32)
        if tensor.dim() == 1:
            tensor = tensor.reshape(1, 1, -1)
        elif tensor.dim() == 2:
            tensor = tensor.reshape(tensor.shape[0], 1, -1)
        if tensor.dim() != 3 or tensor.shape[-1] != width:
            raise ValueError(f"{name} must end in ({width},), got {tuple(tensor.shape)}")
        if tensor.shape[0] == 1 and batch > 1:
            tensor = tensor.expand(batch, -1, -1)
        if tensor.shape[1] == 1 and frames > 1:
            tensor = tensor.expand(-1, frames, -1)
        if tensor.shape[0] != batch or tensor.shape[1] != frames:
            raise ValueError(f"{name} covers {tuple(tensor.shape[:2])} of (batch, frames) {(batch, frames)}")
        return tensor

    def _norm(self, key, value, slice_index=None):
        mean, std = self.stats[key]
        if slice_index is not None:
            mean, std = mean[..., slice_index], std[..., slice_index]
        return (value - mean) / std

    def decode_latent(self, latent, step_seconds=None):
        """491 dim latent (B,T,491) -> motion fields.

        step_seconds is how much clip time one latent step spans; None is the
        checkpoint's own rate.  A caller that passes that rate explicitly gets the
        same bits as one that passes nothing, so a declared 30 fps clip and an
        undeclared one stay interchangeable.
        """
        if step_seconds is not None and abs(1.0 / float(step_seconds) - self.fps) <= 1e-9 * self.fps:
            step_seconds = None
        if latent.dim() == 2:
            latent = latent.unsqueeze(0)
        # The motion statistics live with the weights, so decoding follows them.
        latent = latent.to(device=self.device, dtype=torch.float32)
        batch, frames = latent.shape[:2]
        parts = torch.split(latent, self._splits, dim=-1)
        srv_xz, srp_y, ljp_flat, rot_flat, shapes_norm, fc_norm = parts

        srv_xz = self._denorm("smooth_root_vel", srv_xz, [0, 2])
        srp_y = self._denorm("smooth_root_pos", srp_y, [1])
        ljp = ljp_flat.reshape(batch, frames, NUM_JOINTS, 3)
        ljp = self._denorm("local_joints_positions", ljp)

        rot_data = rot_flat.reshape(batch, frames, NUM_JOINTS, 6)
        if self.motion_style != "basic":
            raise ValueError(f"Only motion_style 'basic' is supported, checkpoint uses {self.motion_style!r}")
        local_rot_data = self._denorm("local_rot_data", rot_data)
        root_rot6d = local_rot_data[:, :, 0]
        body_rot6d = local_rot_data[:, :, 1:]

        shapes = self._denorm("rep_shapes", shapes_norm)
        shapes = shapes.mean(dim=1, keepdim=True)
        foot_contacts = self._denorm("rep_foot_contacts", fc_norm)

        smooth_root_pos = torch.zeros(batch, frames, 3, device=latent.device, dtype=latent.dtype)
        if frames > 1:
            _integrate_root(smooth_root_pos, srv_xz, self.fps, step_seconds)
        smooth_root_pos[..., 1] = srp_y.squeeze(-1)

        pelvis_world = ljp[:, :, 0, :].clone()
        pelvis_world[..., 0] += smooth_root_pos[..., 0]
        pelvis_world[..., 2] += smooth_root_pos[..., 2]

        return {
            "rot6d": torch.cat([root_rot6d[:, :, None], body_rot6d], dim=2),
            "root_rot6d": root_rot6d,
            "body_rot6d": body_rot6d,
            "local_joints_positions": ljp,
            "foot_contacts": foot_contacts,
            "smooth_root_pos": smooth_root_pos,
            "pelvis_world": pelvis_world,
            "shapes": shapes,
        }

    def to_smplh(self, motion, body):
        """World translation that puts the rest pelvis on the predicted path.

        The result is (B, 1, 3): it broadcasts over frames and joints when the
        body model applies it, exactly like upstream's `trans` handling.
        """
        motion = require_keys(motion, ("pelvis_world",),
                              hint="this motion never went through a decode: it has no pelvis track")
        shapes = motion["shapes"]
        rest = body.j_template[None] + _blend_shapes(shapes.reshape(shapes.shape[0], -1).to(body.device), body.j_shapedirs)
        pelvis = motion["pelvis_world"]
        trans = pelvis - rest[:, 0:1, :].to(pelvis.device)
        return {**motion, "shapes": shapes, "trans": trans}


def _apply_guidance(guidance, x, x1_estimate, t_next, gamma, max_grad_norm, mask):
    """One clipped, normalized guided step on the current ODE state.

    The callable sees a leaf in x1 space under ``enable_grad`` and returns the
    gradient of its penalty there.  Only the dimensions the mask released are
    steered (``1 - mask``), the per-sample norm is clipped to
    ``max_grad_norm``, and the step is scaled by the trajectory time: x_t is
    ``(1 - t) eps + t x1``, so moving x1 by d moves the state by t d.
    """
    if x1_estimate is None:
        return x
    with torch.enable_grad():
        leaf = x1_estimate.detach().clone().requires_grad_(True)
        direction = guidance(leaf, t_next)
        if torch.is_tensor(direction) and direction.dim() == 0:
            # A loss instead of a direction is the other half of the hook.
            direction = torch.autograd.grad(direction, leaf, allow_unused=True)[0]
        elif direction is None:
            direction = leaf.grad
        if direction is None:
            return x
    direction = torch.nan_to_num(direction.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if mask is not None:
        direction = direction * (1.0 - mask)
    norm = direction.flatten(1).norm(dim=1).clamp_min(1e-8).reshape(-1, 1, 1)
    direction = direction * (norm.clamp(max=max_grad_norm) / norm)
    return x - (float(gamma) * float(t_next)) * direction


def _integrate_root(positions, velocity, fps, step_seconds):
    """x/z displacement: root velocity per frame times the clip time of one step.

    The trained branch divides by fps, exactly as it always has, so a 30 fps clip
    keeps the bits it had before the time base became a parameter.  A retimed clip
    multiplies by its own step instead of being read at the checkpoint's rate.
    """
    if step_seconds is None:
        positions[:, 1:, 0] = torch.cumsum(velocity[:, 1:, 0] / fps, dim=1)
        positions[:, 1:, 2] = torch.cumsum(velocity[:, 1:, 1] / fps, dim=1)
    else:
        step = float(step_seconds)
        positions[:, 1:, 0] = torch.cumsum(velocity[:, 1:, 0] * step, dim=1)
        positions[:, 1:, 2] = torch.cumsum(velocity[:, 1:, 1] * step, dim=1)


def _blend_shapes(shapes, shapedirs):
    count = min(shapes.shape[-1], shapedirs.shape[-1])
    return torch.einsum("bl,mkl->bmk", [shapes[..., :count], shapedirs[..., :count]])


def load_motion_stats(path):
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    stats = {}
    for name, key, shape in MEAN_STD_COMPONENTS:
        mean = torch.tensor(raw[key]["mean"], dtype=torch.float32)
        std = torch.tensor(raw[key]["std"], dtype=torch.float32)
        if shape:
            mean = mean.reshape(*shape)
            std = std.reshape(*shape)
        std = std.clamp(min=1e-5)
        stats[name] = (mean[None, None], std[None, None])
    return stats


def load_model(checkpoint_path, config_path=None, stats_path=None, device="cpu", dtype=torch.float32,
               compile_model=False):
    """Build the MMDiT, load the checkpoint, and attach the motion codec."""
    config = validate_config(load_config(config_path))
    network = load_object(config["network_module"], config["network_module_args"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    target = network.state_dict()
    state = _locate_weights(checkpoint, set(target))
    usable, skipped, resized = {}, [], []
    for key, value in state.items():
        if key not in target:
            skipped.append(key)
            continue
        if target[key].shape != value.shape:
            resized.append(f"{key} {list(target[key].shape)}->{list(value.shape)}")
            usable[key] = torch.empty_like(target[key])
            continue
        usable[key] = value
    missing, _ = network.load_state_dict(usable, strict=False)
    if resized:
        raise ValueError("Checkpoint geometry does not match the config: " + "; ".join(resized[:3]))
    if len(missing) > len(target) // 2:
        raise ValueError(f"{len(missing)} of {len(target)} network tensors are missing from the checkpoint")

    network.eval()
    network.to(device=device, dtype=dtype)
    if compile_model:
        if not hasattr(torch, "compile"):
            raise RuntimeError("torch.compile is not available in this PyTorch build")
        network = torch.compile(network, mode="reduce-overhead", dynamic=True)
    stats = load_motion_stats(stats_path or _default_stats_path())
    stats = {key: (mean.to(device), std.to(device)) for key, (mean, std) in stats.items()}
    return FlowHMRModel(network, stats, config, checkpoint_path, dtype, torch.device(device),
                        compiled=bool(compile_model))


def _default_stats_path():
    return Path(__file__).resolve().parent.parent / "assets" / "motion_stats.json"
