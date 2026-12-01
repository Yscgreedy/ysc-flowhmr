"""Regenerate the G0 baseline in tests/golden/.

    python tests/make_golden.py            # write every case this machine can run
    python tests/make_golden.py --check    # compare against what is committed

A case is the numbers this build produces for a fixed input.  No RNG, no clock,
no weights and no GPU: the file is a fingerprint of the arithmetic, not of the
machine, so a later change proves it did not move by max abs diff == 0.

The cases below are the parts of the pipeline that can run without a checkpoint:
the 6D rotation round trip the truth source is defined in, and the seam blend
Motion Concat uses.  Two more cases are deliberately not here yet - the tokens
need the SAM 3D pass (worker lane, L-C) and the cache key is about to gain the
implementation identity (A1), so pinning either now would pin the wrong thing.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

GOLDEN = Path(__file__).resolve().parent / "golden"

from flowhmr_core import matrix, motionops


class SkipCase(Exception):
    """This machine cannot run the case; say why instead of failing the run."""


def _rot6d_round_trip():
    """A world matrix out of 12 numbers and back: the layout rot6d is read in."""
    values = np.arange(5 * 12, dtype=np.float32).reshape(5, 12) * 0.05 - 1.4
    vec = torch.from_numpy(values)
    mat = matrix.vec2mat_batch(vec)
    back = matrix.rotmat2vec_batch(mat)
    return {"in_vec": values, "matrix": mat.numpy(), "out_vec": back.numpy()}


def _seam_blend():
    """The shortest-arc blend two segments meet through, on fixed rot6d."""
    try:
        import scipy  # noqa: F401
    except ImportError as error:
        raise SkipCase(f"scipy is not importable: {error}") from error
    grid = np.arange(5 * 6, dtype=np.float32).reshape(1, 5, 6) * 0.1 - 0.7
    first = torch.from_numpy(grid)
    second = torch.from_numpy(np.roll(grid, 3, axis=1) * -0.5 + 0.2)
    alpha = torch.linspace(0, 1, 7, dtype=torch.float32)[1:-1].reshape(1, 5, 1)
    blended = motionops.blend_rot6d(first, second, alpha)
    return {"first": grid, "second": second.numpy(), "alpha": alpha.numpy(),
            "blended": blended.numpy()}


CASES = {
    "rot6d_round_trip": _rot6d_round_trip,
    "seam_blend": _seam_blend,
}


def _write(name, payload):
    GOLDEN.mkdir(parents=True, exist_ok=True)
    path = GOLDEN / f"{name}.npz"
    with open(path, "wb") as handle:
        np.savez_compressed(handle, **payload)
    return path


def _ulp(values):
    """One float step at max(|values|), floored at 1.0 so near-zero stays at unit scale."""
    scale = max(1.0, float(np.abs(values).max())) if values.size else 1.0
    return float(np.spacing(values.dtype.type(scale)))


def _compare(name, payload):
    """Compare within 2 float ULPs across PyTorch/CPU builds; return (problems, max_diff, ceiling)."""
    path = GOLDEN / f"{name}.npz"
    if not path.is_file():
        return [f"{name}: no golden at {path.name}"], 0.0, 0.0
    problems = []
    max_diff = 0.0
    ceiling = 0.0
    with np.load(path, allow_pickle=False) as stored:
        missing = sorted(set(stored.files) ^ set(payload))
        if missing:
            problems.append(f"{name}: keys differ: {missing}")
        for key in sorted(set(stored.files) & set(payload)):
            want, got = stored[key], np.asarray(payload[key])
            if want.shape != got.shape or want.dtype != got.dtype:
                problems.append(f"{name}.{key}: {want.shape}/{want.dtype} -> {got.shape}/{got.dtype}")
            elif not np.array_equal(want, got):
                if want.dtype.kind == "f" and np.all(np.isfinite(want)) and np.all(np.isfinite(got)):
                    diff = float(np.max(np.abs(want.astype(np.float64) - got.astype(np.float64))))
                    limit = 2.0 * _ulp(want)
                    if diff <= limit:
                        max_diff = max(max_diff, diff)
                        ceiling = max(ceiling, limit)
                        continue
                    problems.append(f"{name}.{key}: differs, max abs diff {diff} (past 2 ulp {limit:.3e})")
                else:
                    problems.append(f"{name}.{key}: differs")
    return problems, max_diff, ceiling


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write or check the G0 golden files.")
    parser.add_argument("--case", action="append", help="only this case (repeatable)")
    parser.add_argument("--check", action="store_true",
                        help="compare against tests/golden instead of writing it")
    args = parser.parse_args(argv)

    names = args.case or sorted(CASES)
    unknown = [name for name in names if name not in CASES]
    if unknown:
        parser.error(f"unknown case(s) {unknown}; known: {sorted(CASES)}")

    failures = 0
    for name in names:
        try:
            payload = CASES[name]()
        except SkipCase as reason:
            print(f"skip {name}: {reason}")
            continue
        if args.check:
            problems, max_diff, ceiling = _compare(name, payload)
            failures += len(problems)
            if problems:
                print(f"FAIL {name}")
            elif max_diff > 0.0:
                print(f"ok   {name} (max abs diff {max_diff:.3e} <= 2 ulp {ceiling:.3e})")
            else:
                print(f"ok   {name}")
            for problem in problems:
                print(f"     {problem}")
        else:
            print(f"wrote {_write(name, payload).relative_to(ROOT)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
