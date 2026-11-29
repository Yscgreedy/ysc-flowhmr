"""Node registry for ysc-flowhmr.

ComfyUI's loader takes NODE_CLASS_MAPPINGS or comfy_entrypoint, never both
(nodes.py), so this module exposes only the entrypoint.  Nodes migrated to V3
are collected as they are; the ones still written against INPUT_TYPES go through
nodes/v3.py, and node_classes() is the same list without the async for the tests.
"""

from comfy_api.latest import ComfyExtension, io

from . import body, contact, exporting, loading, metrics, motion, perception, postprocess, segmentation, sole, utilities, visualize
from .v3 import as_comfy_node, legacy_view

MODULES = (loading, perception, segmentation, motion, body, postprocess, contact, sole, exporting, visualize, utilities, metrics)

DISPLAY_NAMES = {
    "FlowHMRModelLoader": "FlowHMR Model Loader",
    "FlowHMRBaseModelLoader": "FlowHMR Base Model Loader (Torso)",
    "SMPLHBodyLoader": "SMPL-H Body Loader",
    "FlowHMRModelReport": "FlowHMR Model Report",
    "FlowHMRModelUnload": "FlowHMR Unload Models",
    "YOLOXLoader": "YOLOX-L Loader",
    "PersonDetector": "Person Detector (YOLOX-L)",
    "FlowHMRPersonDetections": "Person Detections (All)",
    "FlowHMRPersonTracker": "Person Tracker (ByteTrack)",
    "SAM3DLoader": "SAM 3D Body Loader",
    "SAM3DFeatureExtract": "SAM 3D Body Tokens",
    "FlowHMRTokenCache": "FlowHMR Token Cache",
    "SAM2Loader": "SAM 2.1 Loader",
    "FlowHMRSAM2Segment": "SAM 2.1 Person Segment",
    "FlowHMRMaskBodyBoxes": "SAM 2.1 Body Boxes",
    "FlowHMRMaskOverlay": "SAM 2.1 Mask Overlay",
    "FlowHMRManualBoxes": "Manual Person Box",
    "FlowHMRBoxFromMask": "Person Box From Mask",
    "FlowHMRStaticCamera": "Static Camera",
    "FlowHMRVGGTCamera": "VGGT Camera Estimate",
    "FlowHMRCameraFeature": "Camera To Feature",
    "FlowHMRFeatureAssemble": "Assemble FlowHMR Feature",
    "FlowHMRPersonCrop": "Person Crop",
    "FlowHMRIntrinsics": "Camera Intrinsics",
    "FlowHMRStaticCameraCheck": "Static Camera Check (background motion)",
    "FlowHMRMotionMetrics": "FlowHMR Motion Metrics",
    "FlowHMRScaleToIoU": "FlowHMR Scale To IoU",
    "FlowHMRMotionSampler": "FlowHMR Motion Sampler",
    "FlowHMRMotionDecode": "FlowHMR Decode Latent",
    "FlowHMRLatentInfo": "FlowHMR Latent Info",
    "FlowHMRLatentResample": "FlowHMR Latent Resample",
    "FlowHMRLatentBlend": "FlowHMR Latent Blend",
    "FlowHMRLatentPick": "FlowHMR Latent Pick",
    "FlowHMRTorsoOptimize": "FlowHMR Torso Optimize",
    "FlowHMRHandRefine": "FlowHMR Hand Refine (HaMeR)",
    "FlowHMRMotionInfo": "FlowHMR Motion Info",
    "FlowHMRJointNames": "FlowHMR Joint Name",
    "FlowHMRMotionToJoints": "Motion To Joints",
    "FlowHMRMotionToMesh": "Motion To Mesh",
    "FlowHMRMotionBodyShape": "Motion Body Shape",
    "FlowHMRJointSelector": "Joint Selector",
    "FlowHMRMotionFilter": "Motion Filter",
    "FlowHMRFloorAlign": "Motion Floor Align",
    "FlowHMRFootLock": "Motion Foot Lock",
    "FlowHMRFingerLimits": "Motion Finger Limits",
    "FlowHMRFootContactIK": "Motion Foot Contact IK",
    "FlowHMRSoleLevel": "Motion Sole Level",
    "FlowHMRMotionTransform": "Motion Transform",
    "FlowHMRMotionResample": "Motion Resample",
    "FlowHMRMotionBlend": "Motion Blend",
    "FlowHMRMotionTrim": "Motion Trim",
    "FlowHMRMotionConcat": "Motion Concat",
    "FlowHMRMotionSegments": "Motion Segment Table",
    "FlowHMRExportNPZ": "Export SMPL-H NPZ",
    "FlowHMRExportTokens": "FlowHMR Export Tokens",
    "FlowHMRLoadTokens": "FlowHMR Load Tokens",
    "FlowHMRLoadMotionNPZ": "FlowHMR Load Motion NPZ",
    "FlowHMRExportJSON": "Export Motion JSON",
    "FlowHMRExportCSV": "Export Joints CSV",
    "FlowHMRExportGLB": "Export Skinned GLB",
    "FlowHMRDrawSkeleton": "Draw Skeleton",
    "FlowHMRDrawBoxes": "Draw Person Boxes",
    "FlowHMRMotionCurve": "Motion Curve Plot",
    "FlowHMRRootTrajectory": "Root Trajectory Plot",
}


def _collect():
    """Every node class in MODULES order: V3 classes as they are, V1 classes bridged."""
    classes = []
    for module in MODULES:
        for attribute in sorted(dir(module)):
            value = getattr(module, attribute)
            if not isinstance(value, type):
                continue
            if issubclass(value, io.ComfyNode):
                classes.append(value)
            elif hasattr(value, "FUNCTION"):
                classes.append(as_comfy_node(value, DISPLAY_NAMES.get(attribute, attribute)))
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


__all__ = ["comfy_entrypoint", "node_classes", "legacy_view"]
