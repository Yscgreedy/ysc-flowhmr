# tests/golden

The G0 baseline: numbers this build produced for a fixed input, one npz per case.

Nothing is generated yet - run `python tests/make_golden.py` on the commit the
baseline should describe, and `--check` afterwards to prove later changes did not
move the arithmetic.  See docs/contracts/motion_schema.md for what a golden is
allowed to contain once the NPZ schema is frozen.
