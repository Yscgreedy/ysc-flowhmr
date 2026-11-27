"""Bone-name profiles so an exported GLB can be retargeted without hand mapping.

SMPL-H names ("left_shoulder", "left_index1") say nothing to a character rigged
for Mixamo, Rigify or VRM.  Renaming the joints at export time is what makes a
retarget constraint set or an auto-mapper line them up; the skeleton, the
skinning and the animation channels stay exactly the same.

Only names are translated.  A profile that lacks a bone falls back to its
SMPL-H name, so nothing is ever dropped from the file.
"""

PROFILES = ("smplh", "mixamo", "rigify", "vrm")

_MIXAMO_PREFIX = "mixamorig:"

_BODY = {
    "mixamo": {
        "pelvis": "Hips", "spine1": "Spine", "spine2": "Spine1", "spine3": "Spine2",
        "neck": "Neck", "head": "Head",
        "left_collar": "LeftShoulder", "right_collar": "RightShoulder",
        "left_shoulder": "LeftArm", "right_shoulder": "RightArm",
        "left_elbow": "LeftForeArm", "right_elbow": "RightForeArm",
        "left_wrist": "LeftHand", "right_wrist": "RightHand",
        "left_hip": "LeftUpLeg", "right_hip": "RightUpLeg",
        "left_knee": "LeftLeg", "right_knee": "RightLeg",
        "left_ankle": "LeftFoot", "right_ankle": "RightFoot",
        "left_foot": "LeftToeBase", "right_foot": "RightToeBase",
    },
    "rigify": {
        "pelvis": "spine", "spine1": "spine.001", "spine2": "spine.002", "spine3": "spine.003",
        "neck": "spine.004", "head": "spine.005",
        "left_collar": "shoulder.L", "right_collar": "shoulder.R",
        "left_shoulder": "upper_arm.L", "right_shoulder": "upper_arm.R",
        "left_elbow": "forearm.L", "right_elbow": "forearm.R",
        "left_wrist": "hand.L", "right_wrist": "hand.R",
        "left_hip": "thigh.L", "right_hip": "thigh.R",
        "left_knee": "shin.L", "right_knee": "shin.R",
        "left_ankle": "foot.L", "right_ankle": "foot.R",
        "left_foot": "toe.L", "right_foot": "toe.R",
    },
    "vrm": {
        "pelvis": "hips", "spine1": "spine", "spine2": "chest", "spine3": "upperChest",
        "neck": "neck", "head": "head",
        "left_collar": "leftShoulder", "right_collar": "rightShoulder",
        "left_shoulder": "leftUpperArm", "right_shoulder": "rightUpperArm",
        "left_elbow": "leftLowerArm", "right_elbow": "rightLowerArm",
        "left_wrist": "leftHand", "right_wrist": "rightHand",
        "left_hip": "leftUpperLeg", "right_hip": "rightUpperLeg",
        "left_knee": "leftLowerLeg", "right_knee": "rightLowerLeg",
        "left_ankle": "leftFoot", "right_ankle": "rightFoot",
        "left_foot": "leftToes", "right_foot": "rightToes",
    },
}

# finger order inside every profile: SMPL name stem -> (mixamo, rigify, vrm)
_FINGERS = {
    "index": ("Index", "f_index", "Index"),
    "middle": ("Middle", "f_middle", "Middle"),
    "pinky": ("Pinky", "f_pinky", "Little"),
    "ring": ("Ring", "f_ring", "Ring"),
    "thumb": ("Thumb", "thumb", "Thumb"),
}
_VRM_THUMB = ("Metacarpal", "Proximal", "Distal")
_VRM_OTHER = ("Proximal", "Intermediate", "Distal")


def _finger_name(profile, stem, side, joint):
    mixamo, rigify, vrm = _FINGERS[stem]
    label, initial = ("Left", "L") if side == "left" else ("Right", "R")
    if profile == "mixamo":
        return f"{_MIXAMO_PREFIX}{label}Hand{mixamo}{joint}"
    if profile == "rigify":
        return f"{rigify}.0{joint}.{initial}"
    prefix = side
    if stem == "thumb":
        return f"{prefix}{vrm}{_VRM_THUMB[joint - 1]}"
    return f"{prefix}{vrm}{_VRM_OTHER[joint - 1]}"


def bone_names(profile, joint_names):
    """Target names for every joint, in the same order as joint_names."""
    if profile not in PROFILES:
        raise ValueError(f"unknown rig profile {profile!r}; choose one of {PROFILES}")
    if profile == "smplh":
        return list(joint_names)
    body = _BODY[profile]
    names = []
    for source in joint_names:
        if source in body:
            name = body[source]
            names.append(_MIXAMO_PREFIX + name if profile == "mixamo" else name)
            continue
        parts = source.split("_")
        stem = parts[1].rstrip("123") if len(parts) == 2 else ""
        if stem in _FINGERS:
            side = parts[0]
            joint = int(source[-1])
            names.append(_finger_name(profile, stem, side, joint))
        else:
            names.append(source)
    return names
