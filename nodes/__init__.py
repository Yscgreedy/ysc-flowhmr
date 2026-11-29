"""Node registry for ysc-flowhmr."""

from . import body, contact, exporting, loading, metrics, motion, perception, postprocess, segmentation, sole, utilities, visualize

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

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
    "FlowHMRModelPaths": "FlowHMR Model Paths",
    "FlowHMRRigBoneMap": "FlowHMR Rig Bone Map",
    "FlowHMRFrameCount": "Image Batch Info",
    "FlowHMRSeed": "Seed",
    "FlowHMRPathJoin": "Path Join",
}

for module in MODULES:
    for attribute in dir(module):
        value = getattr(module, attribute)
        if not isinstance(value, type) or not hasattr(value, "FUNCTION"):
            continue
        NODE_CLASS_MAPPINGS[attribute] = value
        NODE_DISPLAY_NAME_MAPPINGS[attribute] = DISPLAY_NAMES.get(attribute, attribute)

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]