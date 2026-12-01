"""One command for the checks this pack has to pass before a merge.

    python tests/gate.py --list      # the groups, what each needs, and the lanes
    python tests/gate.py --all       # every group (plan section 7)
    python tests/gate.py --lane L-E  # the groups one lane owns

The suite the groups run is `python -m unittest discover -s tests`: the bare
`tests.<module>` form resolves to a different top-level package in this
interpreter's site-packages, so it is not used here (README 11.1).

Seven groups: schema, numerics, time, export, perf, robust, clean.  Each prints
one line so CI can grep "[fail]", and the run ends with a summary and an exit
code: 0 when every selected group passed or skipped, 1 when one of them failed.

A group whose fixture nobody has landed yet skips instead of failing, and says
what it needs on its own line: the golden npz come from tests/make_golden.py,
the perf numbers from a benchmark run, the worker tests from the subprocess lane.

    tests/perf/latest.json            {"frames": 16, "clip": "example_01",
                                       "s_per_frame": 2.1, "peak_vram_gb": 6.1,
                                       "peak_rss_gb": 4.2}

perf keeps no absolute line: every run appends its numbers to
tests/perf_history.jsonl and is compared with the previous run of the same clip.

The export probe writes its 16 frame GLB into a temporary folder, so nothing
lands in the plugin or in output/; it needs the SMPL-H body model and no
weights.  --models-root (or FLOWHMR_MODELS_ROOT) says where the models are.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import struct
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import comfy_stub

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
GOLDEN = TESTS / "golden"
PERF = TESTS / "perf"
PERF_HISTORY = TESTS / "perf_history.jsonl"

COMPONENT_TYPES = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
TYPE_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
UNSIGNED_JOINTS = (5121, 5123)

WEIGHT_TOLERANCE = 0.001     # WEIGHTS_0 rows sum to one
SEEK_TOLERANCE = 1e-5        # animation times against frames / fps, in seconds
PERF_WARN, PERF_FAIL = 1.25, 2.0   # times the previous run: warn, then fail
HALF_FILE_PATTERNS = ("*.part.npz", "*.tmp", "*.partial")


class Skip(Exception):
    """The fixture this group needs is not there yet: not a failure."""


class GateFailure(Exception):
    """The check ran and found something wrong."""


MODELS_ROOT = None   # --models-root, else FLOWHMR_MODELS_ROOT, else the ComfyUI folder next door


def _models_root():
    """Where the models are.  Nothing writes os.environ: a child process has to
    see the same environment a plain checkout would, or the clean group stops
    meaning "run this repo somewhere else"."""
    if MODELS_ROOT:
        return Path(MODELS_ROOT)
    from_env = os.environ.get("FLOWHMR_MODELS_ROOT")
    if from_env:
        return Path(from_env)
    candidate = _comfy_root() / "models"
    return candidate if candidate.is_dir() else None


def _short(path):
    """A path that reads from the plugin root, absolute when it lives outside it."""
    try:
        return str(Path(path).relative_to(ROOT))
    except ValueError:
        return str(path)


def _comfy_root():
    """The ComfyUI folder this plugin sits in, when it is one."""
    parents = ROOT.parents
    return parents[1] if len(parents) > 1 else ROOT


def _plugin(*names):
    """Import plugin modules without running the node registry."""
    if "ysc_flowhmr" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "ysc_flowhmr", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        sys.modules["ysc_flowhmr"] = importlib.util.module_from_spec(spec)
    return tuple(importlib.import_module("ysc_flowhmr." + name) for name in names)


# schema


def _run_unittest(pattern):
    """Run matching test modules through discover: (passed, ran, problem)."""
    command = [sys.executable, "-m", "unittest", "discover", "-s", str(TESTS), "-p", pattern]
    result = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
    output = (result.stdout or "") + (result.stderr or "")
    ran = next((line for line in reversed(output.splitlines()) if line.startswith("Ran ")), "")
    if result.returncode == 0:
        return True, ran, ""
    for line in output.splitlines():
        if line.startswith(("FAIL:", "ERROR:")):
            return False, ran, line.strip()
    return False, ran, (output.strip().splitlines() or ["no output"])[-1]


def check_schema():
    """Node I/O against the recorded example workflows."""
    passed, ran, problem = _run_unittest("test_workflow_contract.py")
    if not passed:
        raise GateFailure(f"{problem} ({ran.strip().lower() or 'no tests ran'})")
    return f"examples/*.json agree with the node schemas ({ran.strip().lower()})"


# numerics


def check_numerics():
    """Golden numbers, compared against the build that wrote them."""
    harness = TESTS / "make_golden.py"
    if not harness.is_file():
        raise Skip("tests/make_golden.py is not there yet (the golden harness comes with the seams)")
    if not sorted(GOLDEN.glob("*.npz")):
        raise Skip("tests/golden/ holds no case yet (python tests/make_golden.py writes them)")
    result = subprocess.run([sys.executable, str(harness), "--check"], cwd=str(ROOT),
                            capture_output=True, text=True)
    lines = [line.strip() for line in ((result.stdout or "") + (result.stderr or "")).splitlines()
             if line.strip()]
    if result.returncode:
        start = next((index for index, line in enumerate(lines) if line.startswith("FAIL ")), 0)
        raise GateFailure(" ".join(lines[start:start + 2]) or "a value moved")
    matched = sum(1 for line in lines if line.startswith("ok "))
    skipped = sum(1 for line in lines if line.startswith("skip "))
    exact = all("2 ulp" not in line for line in lines if line.startswith("ok "))
    precision = "bit for bit" if exact else "within 2 ulp"
    return f"{matched} case(s) {precision}" + (f", {skipped} skipped" if skipped else "")


# time


def check_time():
    """The time-base cases: a quantity has to keep its meaning per second.

    The numbers come from the metric lane's analytic cases rather than a gate of
    their own: a closed form on a synthetic track says more than a tolerance
    band, and there is nothing here to calibrate against an outside tool.
    """
    cases = TESTS / "test_metrics_analytic.py"
    if not cases.is_file():
        raise Skip(f"{_short(cases)} is not there yet (the metric lane writes the analytic cases)")
    passed, ran, problem = _run_unittest(cases.name)
    if not passed:
        raise GateFailure(f"{problem} ({ran.strip().lower() or 'no tests ran'})")
    return f"24/30/60 fps analytic cases pass ({ran.strip().lower()})"


# export


def _accessor(gltf, binary, index):
    """One accessor as a numpy array, honouring the buffer view stride."""
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    kind = np.dtype(COMPONENT_TYPES[accessor["componentType"]])
    width = TYPE_WIDTH[accessor["type"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = accessor["count"]
    stride = view.get("byteStride") or kind.itemsize * width
    if stride == kind.itemsize * width:
        values = np.frombuffer(binary, dtype=kind, count=count * width, offset=start)
    else:
        values = np.concatenate([np.frombuffer(binary, dtype=kind, count=width,
                                               offset=start + row * stride) for row in range(count)])
    return values.reshape(count, width) if width > 1 else values


def _glb_chunks(raw):
    """(json, binary) once the container itself has been checked."""
    if len(raw) < 12:
        raise GateFailure("shorter than a GLB header")
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        raise GateFailure(f"magic is {magic!r}")
    if version != 2:
        raise GateFailure(f"container version {version}")
    if length != len(raw):
        raise GateFailure(f"header says {length} bytes, file is {len(raw)}")
    chunks, offset = [], 12
    while offset + 8 <= len(raw):
        chunk_length, chunk_type = struct.unpack_from("<II", raw, offset)
        chunks.append((chunk_type, raw[offset + 8:offset + 8 + chunk_length]))
        offset += 8 + chunk_length + (-chunk_length % 4)
    if not chunks or chunks[0][0] != 0x4E4F534A:
        raise GateFailure("first chunk is not JSON")
    if len(chunks) < 2 or chunks[1][0] != 0x004E4942:
        raise GateFailure("no BIN chunk")
    return json.loads(chunks[0][1].decode("utf-8")), chunks[1][1]


def _glb_violations(path):
    """What in one GLB would make a viewer or a retargeter read it wrong."""
    gltf, binary = _glb_chunks(path.read_bytes())
    broken = []
    version = str(gltf.get("asset", {}).get("version", ""))
    if not version.startswith("2."):
        broken.append(f"asset.version {version!r} is not 2.x")
    primitives = [primitive for mesh in gltf.get("meshes", []) for primitive in mesh.get("primitives", [])]
    if not primitives:
        broken.append("no mesh primitive")
    for primitive in primitives:
        attributes = primitive.get("attributes", {})
        for required in ("POSITION", "JOINTS_0", "WEIGHTS_0"):
            if required not in attributes:
                broken.append(f"primitive has no {required}")
        if any(required not in attributes for required in ("POSITION", "JOINTS_0", "WEIGHTS_0")):
            continue
        position = gltf["accessors"][attributes["POSITION"]]
        if position.get("componentType") != 5126 or position.get("type") != "VEC3":
            broken.append(f"POSITION is componentType {position.get('componentType')} {position.get('type')}")
        for bound in ("min", "max"):
            value = position.get(bound)
            if not isinstance(value, list) or len(value) != 3:
                broken.append(f"POSITION {bound} is {value!r}, not an array of 3")
        joints = gltf["accessors"][attributes["JOINTS_0"]]
        if joints.get("componentType") not in UNSIGNED_JOINTS:
            broken.append(f"JOINTS_0 componentType {joints.get('componentType')} is not unsigned")
        weights = gltf["accessors"][attributes["WEIGHTS_0"]]
        if joints.get("count") != position.get("count") or weights.get("count") != position.get("count"):
            broken.append("JOINTS_0/WEIGHTS_0 count differs from POSITION")
            continue
        values = _accessor(gltf, binary, attributes["WEIGHTS_0"]).astype(np.float64)
        if weights.get("componentType") != 5126:
            scale = {5121: 255.0, 5123: 65535.0}.get(weights.get("componentType"))
            values = values / scale if scale else values
        worst = float(np.abs(values.sum(axis=1) - 1.0).max())
        if worst > WEIGHT_TOLERANCE:
            broken.append(f"WEIGHTS_0 rows sum to one within {worst:.4f}")
    rig_names, smpl = _plugin("flowhmr_core.rig_names", "flowhmr_core.smpl")
    skins = gltf.get("skins", [])
    if not skins:
        broken.append("no skin, so the joints import as loose nodes")
    for skin in skins:
        joints = skin.get("joints", [])
        if len(joints) != len(set(joints)):
            broken.append("a joint is listed twice in one skin")
        if any(joint >= len(gltf.get("nodes", [])) for joint in joints):
            broken.append("a skin bone names a node that does not exist")
        inverse = skin.get("inverseBindMatrices")
        if inverse is not None:
            accessor = gltf["accessors"][inverse]
            if accessor.get("type") != "MAT4" or accessor.get("count") != len(joints):
                broken.append(f"inverseBindMatrices is {accessor.get('type')} x {accessor.get('count')}"
                              f" for {len(joints)} joints")
        rig = (gltf.get("asset", {}).get("extras") or {}).get("rig")
        if rig:
            bones = rig_names.bone_names(rig, smpl.JOINT_NAMES)
            if len(bones) != len(joints):
                broken.append(f"rig {rig!r} has {len(bones)} bones, the skin has {len(joints)} joints")
    animations = gltf.get("animations", [])
    if not animations:
        broken.append("no animation")
    for animation in animations:
        extras = animation.get("extras", {})
        fps, frames = float(extras.get("fps", 0.0)), int(extras.get("frames", 0))
        if not fps or not frames:
            broken.append("animation has no fps/frames in extras")
        for index in sorted({sampler["input"] for sampler in animation.get("samplers", [])}):
            times = gltf["accessors"][index]
            for bound in ("min", "max"):
                if not isinstance(times.get(bound), list):
                    broken.append(f"animation input {index} has no {bound}")
                    break
            if not fps or not frames:
                continue
            values = _accessor(gltf, binary, index).astype(np.float64)
            if len(values) != frames:
                broken.append(f"animation input {index} has {len(values)} times for {frames} frames")
            elif float(np.abs(values - np.arange(frames) / fps).max()) > SEEK_TOLERANCE:
                broken.append(f"animation input {index} does not follow {fps} fps")
    return broken


def _probe_glb(folder):
    """A silent 16 frame export, written by the same writer the node calls."""
    paths, smpl, export = _plugin("flowhmr_core.paths", "flowhmr_core.smpl", "flowhmr_core.export")
    return _probe_glb_with(paths, smpl, export, folder)


def _probe_glb_with(paths, smpl, export, folder):
    root = _models_root()
    if root is None:
        raise Skip("no models folder: pass --models-root, set FLOWHMR_MODELS_ROOT, or install under ComfyUI")
    previous = os.environ.get("FLOWHMR_MODELS_ROOT")
    os.environ["FLOWHMR_MODELS_ROOT"] = str(root)
    try:
        try:
            body_path, variant = paths.resolve_body_variant("auto")
        except FileNotFoundError:
            raise Skip(f"no SMPL-H body model under {root}/flowhmr_body/smplh/")
        body = smpl.load_body(body_path, device="cpu", variant=variant)
    finally:
        if previous is None:
            os.environ.pop("FLOWHMR_MODELS_ROOT", None)
        else:
            os.environ["FLOWHMR_MODELS_ROOT"] = previous
    frames = 16
    rot6d = torch.zeros(1, frames, len(smpl.JOINT_NAMES), 6)
    rot6d[..., 0] = 1.0
    rot6d[..., 3] = 1.0
    motion = {"rot6d": rot6d, "shapes": torch.zeros(1, 1, 16), "trans": torch.zeros(1, frames, 3)}
    path = Path(folder) / "gate_probe.glb"
    export.save_glb(motion, body, path, fps=30.0)
    return path


def check_export():
    """The GLB a viewer or a retargeter reads, kept to the glTF rules."""
    recorded = sorted(GOLDEN.glob("export/*.glb"))
    if recorded:
        for path in recorded:
            violations = _glb_violations(path)
            if violations:
                raise GateFailure(f"{path.name}: " + "; ".join(violations[:4]))
        summary = f"{len(recorded)} recorded GLB follow the spec"
    else:
        with tempfile.TemporaryDirectory(prefix="flowhmr-gate-") as folder:
            path = _probe_glb(folder)
            violations = _glb_violations(path)
        if violations:
            raise GateFailure("16 frame export: " + "; ".join(violations[:4]))
        summary = ("16 frame export: POSITION min/max arrays, JOINTS_0 unsigned, "
                   "WEIGHTS_0 rows sum to one, rig matches")
    # The round trip is the other half: a spec clean GLB can still carry data the
    # parameters cannot rebuild, which is what gate_export.py checks.
    passed, ran, problem = _run_unittest("gate_export.py")
    if not passed:
        raise GateFailure(f"{problem} ({ran.strip().lower() or 'no tests ran'})")
    return f"{summary} | {ran.strip().lower() or 'round trip ok'}"


# perf


def _git_rev():
    """The commit the numbers belong to, for the history line."""
    try:
        result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT),
                                capture_output=True, text=True)
    except OSError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _previous_perf():
    """The newest history line, or None while the file has none."""
    if not PERF_HISTORY.is_file():
        return None
    for line in reversed(PERF_HISTORY.read_text(encoding="utf-8").splitlines()):
        if line.strip():
            try:
                return json.loads(line)
            except ValueError:
                return None
    return None


def _record_perf(entry):
    PERF_HISTORY.parent.mkdir(parents=True, exist_ok=True)
    with open(PERF_HISTORY, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


METRICS = ("s_per_frame", "peak_vram_gb", "peak_rss_gb")


def check_perf():
    """Collect s/frame, peak VRAM and RSS, and compare with the previous run.

    No absolute line on purpose: 2.2 s/frame was one machine on one day, and a
    slower card running a faster build would fail it.  What the gate can answer
    is whether this run got materially slower than the last one on the same
    clip: under 1.25x is fine, up to 2x is a warning, past that it is a failure.
    """
    if not torch.cuda.is_available() or not torch.cuda.device_count():
        raise Skip("no CUDA device here: the benchmark reads torch.cuda.max_memory_allocated")
    latest = PERF / "latest.json"
    if not latest.is_file():
        raise Skip(f"{_short(latest)} is not there yet: the 16 frame benchmark writes it")
    measured = json.loads(latest.read_text(encoding="utf-8"))
    if measured.get("error"):
        raise Skip(f"the benchmark could not run: {measured['error']}")
    if all(measured.get(key) is None for key in METRICS):
        raise Skip(f"{_short(latest)} has no measurement in it")
    entry = {"at": datetime.now().isoformat(timespec="seconds"), "rev": _git_rev(),
             "clip": measured.get("clip", "unknown"), "frames": measured.get("frames"),
             "steps": measured.get("steps")}
    entry.update({key: measured.get(key) for key in METRICS})
    previous = _previous_perf()
    _record_perf(entry)
    if previous is None:
        return f"first run on {entry['clip']}: baseline written to {PERF_HISTORY.name}, nothing to compare"
    if (previous.get("clip") != entry["clip"] or previous.get("frames") != entry["frames"]
            or previous.get("steps") != entry["steps"]):
        return (f"new baseline for {entry['clip']} {entry['frames']} frames x {entry['steps']} steps:"
                f" the last line was {previous.get('clip')} {previous.get('frames')} frames"
                f" x {previous.get('steps')} steps")
    slower, failed = [], []
    for key in METRICS:
        if not previous.get(key) or entry[key] is None:
            continue
        ratio = float(entry[key]) / float(previous[key])
        text = f"{key} {float(entry[key]):.2f} x{ratio:.2f}"
        if ratio > PERF_FAIL:
            failed.append(text)
        elif ratio > PERF_WARN:
            slower.append(text)
    if failed:
        raise GateFailure("past " + f"{PERF_FAIL:.1f}x the previous run: " + ", ".join(failed + slower))
    detail = ", ".join(slower)
    return f"{entry['frames']} frames: " + (f"WARN {detail}" if detail else ", ".join(
        f"{key} x{float(entry[key]) / float(previous[key]):.2f}" for key in METRICS
        if previous.get(key) and entry[key] is not None))


# robust


def check_robust():
    """OOM, cancel and version drift: none of them may take the run down."""
    if not (ROOT / "flowhmr_core" / "worker" / "__init__.py").is_file():
        raise Skip("flowhmr_core/worker/ is not there yet (S3 seam, the subprocess lane lands it)")
    cases = sorted(TESTS.glob("test_worker*.py"))
    if not cases:
        raise Skip("worker seam present, no injection tests yet (tests/test_worker*.py)")
    passed, ran, problem = _run_unittest("test_worker*.py")
    if not passed:
        raise GateFailure(f"{problem} ({ran.strip().lower() or 'no tests ran'})")
    return f"worker seam checks passed ({ran.strip().lower()})"


# clean


def check_clean():
    """No half written file left behind, and the suite leaves sys.modules alone."""
    roots = [path for path in (_comfy_root() / "output", TESTS / "test_out") if path.is_dir()]
    leftovers = [path for root in roots for pattern in HALF_FILE_PATTERNS
                 for path in root.rglob(pattern)]
    if leftovers:
        names = ", ".join(_short(path) for path in leftovers[:4])
        raise GateFailure(f"{len(leftovers)} half written file(s): {names}")
    passed, ran, problem = _run_unittest("test_*.py")
    if not passed:
        raise GateFailure(f"unittest discover: {problem}")
    return f"{ran.strip().lower() or 'suite'} under {len(roots)} output root(s), no half file"


GROUPS = {
    "schema": (check_schema, "examples/*.json against the node schemas"),
    "numerics": (check_numerics, "golden npz bit for bit (needs tests/make_golden.py --check)"),
    "time": (check_time, "24/30/60 fps analytic cases (tests/test_metrics_analytic.py)"),
    "export": (check_export, "glTF rules on a 16 frame GLB (needs the SMPL-H body model)"),
    "perf": (check_perf, "s/frame, VRAM, RSS against the last run (needs CUDA and tests/perf/latest.json)"),
    "robust": (check_robust, "OOM, cancel, version drift: worker seam tests (needs flowhmr_core/worker/)"),
    "clean": (check_clean, "no half file, no sys.modules residue"),
}

LANES = {
    "L-E": ("schema", "export", "clean"),
    "L-A": ("numerics", "clean"),
    "L-B": ("perf", "robust", "clean"),
    "L-C": ("robust", "clean"),
    "L-D": ("time", "numerics"),
    "L-F": ("numerics",),
    "L-M": ("time", "numerics"),
}


def _selection(args, parser):
    wanted = []
    for value in args.lane:
        for name in value.replace(",", " ").split():
            if name not in LANES:
                parser.error(f"unknown lane {name!r}; known: {', '.join(sorted(LANES))}")
            wanted += [group for group in LANES[name] if group not in wanted]
    if args.all:
        wanted = [group for group in GROUPS if group not in wanted]
    if not wanted:
        parser.error("choose --lane <id>, --all or --list")
    return wanted


def main(argv=None):
    parser = argparse.ArgumentParser(description="One command for the checks before a merge.")
    parser.add_argument("--lane", action="append", default=[], metavar="ID",
                        help=f"groups one lane owns, repeatable: {', '.join(sorted(LANES))}")
    parser.add_argument("--all", action="store_true", help="every group")
    parser.add_argument("--list", action="store_true", help="print the groups and lanes, run nothing")
    parser.add_argument("--models-root", metavar="PATH",
                        help="ComfyUI models folder for the export probe (or FLOWHMR_MODELS_ROOT)")
    args = parser.parse_args(argv)

    global MODELS_ROOT
    MODELS_ROOT = args.models_root
    comfy_stub.install(ROOT)
    version = importlib.import_module(_plugin("version")[0].__name__).__version__

    if args.list:
        print(f"gate {version}, python {sys.version.split()[0]}")
        for name, (_, summary) in GROUPS.items():
            print(f"  {name:<8}  {summary}")
        print("lanes")
        for name, groups in LANES.items():
            print(f"  {name:<4}  {' '.join(groups)}")
        return 0

    wanted = _selection(args, parser)
    print(f"gate {version} | {len(wanted)} group(s) | python {sys.version.split()[0]}")
    counts = {"pass": 0, "skip": 0, "fail": 0}
    for name in wanted:
        check = GROUPS[name][0]
        try:
            status, detail = "pass", check()
        except Skip as reason:
            status, detail = "skip", str(reason)
        except GateFailure as failure:
            status, detail = "fail", str(failure)
        except Exception as error:  # a check that raises is a broken check, not a fine one
            status, detail = "fail", f"{type(error).__name__}: {error}"
        counts[status] += 1
        print(f"[{status}] {name:<8} {detail}")
    exit_code = 1 if counts["fail"] else 0
    print(f"gate: {counts['pass']} passed, {counts['skip']} skipped, "
          f"{counts['fail']} failed -> exit {exit_code}")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
