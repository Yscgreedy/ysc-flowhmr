"""Mechanical repository contracts enforced by AST and filesystem checks.

Replaces prose-only rules from CONTRIBUTING.md and docs/contracts/*.md:
1. No network-fetching imports in plugin runtime code (offline-only invariant).
2. flowhmr_core/identity.py stays stdlib-only (no torch/comfy/folder_paths).
3. No legacy ComfyUI V1 node definitions (INPUT_TYPES / NODE_CLASS_MAPPINGS).
4. requirements.txt does not pin torch, torchvision, or torchaudio.
5. No model weights or non-golden binary archives committed to the repo.
6. Every third_party/ subdirectory is documented in NOTICE.md and third_party/README.md.
7. README.md node-count badge and section heading match tests/schema_golden.json.

    python tests/test_repo_contracts.py
"""

from __future__ import annotations

import ast
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNTIME_PY_FILES = sorted(
    list((ROOT / "nodes").glob("*.py"))
    + list((ROOT / "flowhmr_core").rglob("*.py"))
    + [ROOT / "worker_boot.py", ROOT / "__init__.py"]
)

NETWORK_MODULES = {
    "aiohttp",
    "ftplib",
    "http",
    "httpx",
    "imaplib",
    "poplib",
    "requests",
    "smtplib",
    "socket",
    "telnetlib",
    "urllib",
    "xmlrpc",
}

FORBIDDEN_WEIGHT_SUFFIXES = {".ckpt", ".pth", ".pt", ".safetensors", ".onnx", ".bin", ".pkl"}


class RepoContracts(unittest.TestCase):
    def test_no_network_imports_in_runtime_code(self):
        offenders = []
        for path in RUNTIME_PY_FILES:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        if top in NETWORK_MODULES:
                            offenders.append(
                                f"{path.relative_to(ROOT)}:{node.lineno} imports {alias.name}; "
                                "plugin runtime must stay offline-only"
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    if top in NETWORK_MODULES:
                        offenders.append(
                            f"{path.relative_to(ROOT)}:{node.lineno} imports from {node.module}; "
                            "plugin runtime must stay offline-only"
                        )
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_identity_module_is_stdlib_only(self):
        identity_path = ROOT / "flowhmr_core" / "identity.py"
        tree = ast.parse(identity_path.read_text(encoding="utf-8"))
        forbidden = {"torch", "torchvision", "comfy", "comfy_api", "folder_paths", "numpy", "scipy", "cv2"}
        offenders = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in forbidden:
                        offenders.append(f"identity.py:{node.lineno} imports {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in forbidden:
                    offenders.append(f"identity.py:{node.lineno} imports from {node.module}")
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_no_legacy_comfy_v1_node_definitions(self):
        offenders = []
        for path in sorted((ROOT / "nodes").glob("*.py")) + [ROOT / "__init__.py"]:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "INPUT_TYPES":
                    offenders.append(
                        f"{path.relative_to(ROOT)}:{node.lineno} defines legacy INPUT_TYPES; "
                        "use V3 io.ComfyNode + io.Schema instead"
                    )
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id in (
                            "NODE_CLASS_MAPPINGS",
                            "NODE_DISPLAY_NAME_MAPPINGS",
                        ):
                            offenders.append(
                                f"{path.relative_to(ROOT)}:{node.lineno} defines {target.id}; "
                                "use comfy_entrypoint() instead"
                            )
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_requirements_excludes_pytorch_packages(self):
        req_text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        forbidden = {"torch", "torchvision", "torchaudio"}
        offenders = []
        for lineno, raw in enumerate(req_text.splitlines(), 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            pkg = re.split(r"[<>=!~\[;\s]", line, maxsplit=1)[0].lower()
            if pkg in forbidden:
                offenders.append(
                    f"requirements.txt:{lineno} lists {pkg}; ComfyUI provides PyTorch"
                )
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_no_weights_or_non_golden_npz_committed(self):
        offenders = []
        for path in ROOT.rglob("*"):
            if ".git" in path.parts or path.is_dir():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if path.suffix in FORBIDDEN_WEIGHT_SUFFIXES:
                offenders.append(f"{rel}: weight/binary artifact must not be committed")
            elif path.suffix == ".npz" and not rel.startswith("tests/golden/"):
                offenders.append(f"{rel}: .npz outside tests/golden/ must not be committed")
        self.assertEqual(offenders, [], "\n".join(offenders))

    def test_third_party_directories_documented_in_notice_and_readme(self):
        tp_dirs = sorted(
            d.name for d in (ROOT / "third_party").iterdir()
            if d.is_dir() and not d.name.startswith("__")
        )
        notice_text = (ROOT / "NOTICE.md").read_text(encoding="utf-8")
        tp_readme_text = (ROOT / "third_party" / "README.md").read_text(encoding="utf-8")
        missing = []
        for name in tp_dirs:
            if name not in notice_text:
                missing.append(f"third_party/{name} missing from NOTICE.md")
            if name not in tp_readme_text:
                missing.append(f"third_party/{name} missing from third_party/README.md")
        self.assertEqual(missing, [], "\n".join(missing))

    def test_readme_node_count_matches_schema_golden(self):
        golden_count = len(json.loads((ROOT / "tests" / "schema_golden.json").read_text(encoding="utf-8")))
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        badge = re.search(r"img\.shields\.io/badge/nodes-(\d+)-", readme)
        heading = re.search(r"^##\s+\d+\s+节点[^（]*（(\d+)\s*个", readme, re.MULTILINE)
        self.assertIsNotNone(badge, "README.md missing nodes badge")
        self.assertIsNotNone(heading, "README.md missing node count heading")
        self.assertEqual(int(badge.group(1)), golden_count)
        self.assertEqual(int(heading.group(1)), golden_count)


if __name__ == "__main__":
    unittest.main()
