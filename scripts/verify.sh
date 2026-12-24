#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/6] Verify pinned manifest checksums (read-only) & build ARM64+NEON + C baselines ==="
python3 - <<'PY'
import hashlib, json, pathlib
root = pathlib.Path(".")
meta = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
for rel, info in meta["files"].items():
    p = root / rel
    raw = p.read_bytes()
    assert len(raw) == info["bytes"], f"Size mismatch for {rel}"
    assert hashlib.sha256(raw).hexdigest() == info["sha256"], f"SHA-256 mismatch for {rel}"
print(f"Verified pinned manifest ({len(meta['files'])} files, read-only).")
PY
python3 silicon/build_dml.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c.c -o dist/dml_c
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c_simd.c -o dist/dml_c_simd
ls -lh dist/dml_arm64 dist/dml_c dist/dml_c_simd

echo "=== [Gate 2/6] Lint Python sources (ruff) ==="
uv run --with ruff ruff check silicon scripts baselines/python tests

echo "=== [Gate 3/6] Binary hygiene, codesign, full-disasm NEON/reg-31/NaN-safety & privacy scan ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "=== [Gate 4/6] Exact Parity Class A (rel < 1e-10) vs DoubleML/sklearn, Elastic-Net/Ridge & safety tests ==="
uv run --with pytest --with numpy --with scipy --with scikit-learn --with doubleml pytest -q tests/test_parity.py

echo "=== [Gate 5/6] Verify visuals (headers/dimensions), manifest & Parity Class A benchmark JSON ==="
python3 - <<'PY'
import json, pathlib, struct

root = pathlib.Path(".")
hdr_jpg = (root / "assets/header.jpg").read_bytes()
assert hdr_jpg[:3] == b"\xff\xd8\xff", "assets/header.jpg is not a valid JPEG"

png = (root / "assets/dml_benchmark.png").read_bytes()
assert png[:8] == b"\x89PNG\r\n\x1a\n", "assets/dml_benchmark.png is not a valid PNG"
w, h = struct.unpack(">II", png[16:24])
assert w >= 1200 and h >= 600, f"Unexpected chart dimensions: {w}x{h}"

bench = json.loads((root / "data/benchmark_results.json").read_text(encoding="utf-8"))
assert bench["parity"]["class"] == "A" and bench["parity"]["verified"] is True
assert bench["parity"]["worst_scalar_rel_vs_py"] < 1e-10
assert bench["parity"]["splits_max_rel_vs_py"] < 1e-10
for eng in ("arm64_neon", "c_neon_simd", "c_clang_o3", "python_doubleml"):
    assert eng in bench["benchmarks"], f"Missing benchmark engine {eng}"

assert (root / "README.md").stat().st_size > 2500
print(
    f"Verified header.jpg ({len(hdr_jpg):,} B), dml_benchmark.png ({w}x{h}, {len(png):,} B), "
    f"manifest.json, benchmark_results.json (4 engines, Class A), README.md."
)
PY

echo "=== [Gate 6/6] GitHub Actions cost guard (local CI only, zero hosted workflows) ==="
if [ -d .github/workflows ]; then
    echo "ERROR: .github/workflows must not exist!" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
    echo "BILLABLE: none (zero .github/workflows verified)"
fi

echo "=== ALL 6 VERIFICATION GATES PASSED ==="
