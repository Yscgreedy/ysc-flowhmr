"""FlowHMR checkpoint configuration.

The official checkpoints ship a 3 KB `config.yml` describing the MMDiT
geometry and the motion codec.  That file is authoritative when present; the
values below mirror `fafsaf1/flowhmr-0.46B` (revision 1eb105e) so a checkpoint
copied without its config still loads.
"""

import copy

try:
    import yaml
except ImportError:
    yaml = None

# Architecture of flowhmr_latest / flowhmr_base (identical geometry).
DEFAULT_CONFIG = {
    "max_frame": 360,
    "motion_fps": 30,
    "network_module": "flowhmr/network/hymotion_mmdit_for_v2m.HunyuanMotionMMDiT",
    "network_module_args": {
        "apply_rope_to_single_branch": True,
        "ctxt_input_dim": {"camera_R": 9, "feature": 3072},
        "dropout": 0.0,
        "feat_dim": 1024,
        "final_layer_cfg": {"act_type": "silu", "zero_init": True},
        "gradient_checkpointing": True,
        "input_dim": 491,
        "insert_start_token": False,
        "mask_mode": "narrowband_v2m",
        "mlp_ratio": 4.0,
        "narrowband_length": 2.0,
        "narrowband_tm_length": 0.0,
        "narrowband_tt_length": None,
        "narrowband_v2m_length": 3.0,
        "num_heads": 16,
        "num_layers": 18,
        "text_refiner_cfg": {"num_layers": 2},
        "text_refiner_module": "flowhmr/network/token_refiner.SingleTokenRefiner",
        "time_factor": 1000.0,
        "vtxt_input_dim": 768,
        "with_long_skip_connection": False,
    },
    "train_pipeline": "flowhmr/pipeline/pipeline_v2m.V2MPipeline",
    "train_pipeline_args": {
        "fps": 30.0,
        "infer_noise_scheduler_cfg": {"validation_steps": 20},
        "motion_style": "basic",
        "mean_std": "assets/motion_stats.json",
        "noise_scheduler_cfg": {"method": "euler"},
        "pred_type": "x1",
        "test_cfg": {"text_guidance_scale": 1.0},
        "train_cfg": {
            "cond_mask_prob": 0.0,
            "t_sample_P_mean": -0.8,
            "t_sample_P_std": 0.8,
            "timestep_sample_method": "logit_normal",
        },
        "train_frames": 360,
    },
}

# Motion codec: 491 dims, decoded in this order.
MOTION_COMPONENTS = (
    ("smooth_root_vel_xz", 2),
    ("smooth_root_pos_y", 1),
    ("local_joints_positions", 52 * 3),
    ("rotation_data", 52 * 6),
    ("shapes", 16),
    ("foot_contacts", 4),
)
LATENT_DIM = sum(width for _, width in MOTION_COMPONENTS)  # 491
NUM_JOINTS = 52
FEATURE_DIM = 3072
CAMERA_FEATURE_DIM = 9


def load_config(config_path=None):
    """Return the checkpoint config, preferring the file shipped with the weights."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    if config_path is None or yaml is None:
        return config
    with open(config_path, "r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Unreadable FlowHMR config: {config_path}")
    for key in ("network_module", "network_module_args", "train_pipeline", "train_pipeline_args",
                "max_frame", "motion_fps"):
        if key in loaded:
            config[key] = loaded[key]
    return config


def validate_config(config):
    """Catch the mismatches that would otherwise surface as a silent bad load."""
    args = config["network_module_args"]
    if args.get("input_dim") != LATENT_DIM:
        raise ValueError(f"network input_dim {args.get('input_dim')} != motion dim {LATENT_DIM}")
    ctxt = args.get("ctxt_input_dim")
    if not isinstance(ctxt, dict) or ctxt.get("feature") != FEATURE_DIM:
        raise ValueError(f"network ctxt_input_dim.feature must be {FEATURE_DIM}, got {ctxt}")
    return config
