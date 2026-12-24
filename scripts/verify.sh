#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "=== [Gate 1/6] Verify pinned manifest checksums (read-only) & build ARM64+NEON + C baselines ==="
uv run --with numpy --with pandas python3 scripts/prepare_data.py --verify
python3 silicon/build_dml.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c.c -o dist/dml_c
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c_simd.c -o dist/dml_c_simd
ls -lh dist/dml_arm64 dist/dml_c dist/dml_c_simd

echo "=== [Gate 2/6] Lint Python sources (ruff) ==="
uv run --with ruff ruff check silicon scripts baselines/python tests

echo "=== [Gate 3/6] Binary hygiene, codesign, full-disasm NEON/reg-31/NaN-safety & privacy scan ==="
uv run --with pytest pytest -q tests/test_binary_hygiene.py

echo "=== [Gate 4/6] Exact Parity Class A (rel < 1e-10) vs DoubleML/sklearn, KKT optimality, Elastic-Net/Ridge & safety tests ==="
uv run --with pytest --with numpy --with scipy --with scikit-learn --with doubleml pytest -q tests/test_parity.py

echo "=== [Gate 5/6] Verify visuals (headers/dimensions), manifest, Parity Class A JSON & README number sync ==="
python3 - <<'PY'
import json, pathlib, struct

root = pathlib.Path(".")
hdr_jpg = (root / "assets/header.jpg").read_bytes()
assert hdr_jpg[:3] == b"\xff\xd8\xff", "assets/header.jpg is not a valid JPEG"

png = (root / "assets/dml_benchmark.png").read_bytes()
assert png[:8] == b"\x89PNG\r\n\x1a\n", "assets/dml_benchmark.png is not a valid PNG"
w, h = struct.unpack(">II", png[16:24])
assert w >= 1200 and h >= 600, f"Unexpected chart dimensions: {w}x{h}"

meta = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
bench = json.loads((root / "data/benchmark_results.json").read_text(encoding="utf-8"))
parity = bench["parity"]
assert parity["class"] == "A" and parity["verified"] is True
assert parity["worst_scalar_rel_vs_py"] < 1e-10
assert parity["splits_max_rel_vs_py"] < 1e-10
assert parity["worst_scalar_rel_vs_c_simd"] < 1e-12
assert parity["splits_max_rel_vs_c_simd"] < 1e-12
assert parity["worst_scalar_rel_vs_c"] < 1e-12
assert parity["splits_max_rel_vs_c"] < 1e-12
for eng in ("arm64_neon", "c_neon_simd", "c_clang_o3", "python_doubleml"):
    assert eng in bench["benchmarks"], f"Missing benchmark engine {eng}"

# Verify README numbers stay strictly synced to benchmark_results.json and manifest.json
readme = (root / "README.md").read_text(encoding="utf-8")
assert len(readme) > 2500
arm_bytes = (root / "dist/dml_arm64").stat().st_size
assert bench["binary"]["bytes"] == arm_bytes, "benchmark_results.json binary bytes stale vs dist/dml_arm64"
m = bench["benchmarks"]["arm64_neon"]["metrics"]
slowdown_pct = bench["ratios"]["arm64_slowdown_vs_c_simd_pct"]
required_tokens = [
    f"{arm_bytes:,}",
    f"{bench['binary']['instruction_count']:,}",
    f"{bench['benchmarks']['arm64_neon']['compute_ms_median']:.2f} ms",
    f"{bench['benchmarks']['c_neon_simd']['compute_ms_median']:.2f} ms",
    f"{bench['benchmarks']['c_clang_o3']['compute_ms_median']:,.2f} ms",
    f"{bench['benchmarks']['python_doubleml']['compute_ms_median']:,.2f} ms",
    f"{slowdown_pct:.1f}%",
    f"${float(m['theta_med']):,.2f}",
    f"${float(m['se_med_ccddhnr']):,.2f}",
    f"${float(m['se_med_dml']):,.2f}",
    f"{parity['splits_max_rel_vs_c']:.2e}",
    f"{parity['splits_max_rel_vs_c_simd']:.2e}",
    f"{parity['splits_max_rel_vs_py']:.2e}",
    "$6,840.6",
    "$6,169.6",
    "Eq. (3.14)",
    meta["upstream_dta_sha256"],
    meta["files"]["data/sipp1991_401k.csv"]["sha256"],
    meta["files"]["data/dml_401k.bin"]["sha256"],
]
missing = [tok for tok in required_tokens if tok not in readme]
assert missing == [], f"README.md out of sync with JSON/manifest receipts; missing: {missing}"

print(
    f"Verified header.jpg ({len(hdr_jpg):,} B), dml_benchmark.png ({w}x{h}, {len(png):,} B), "
    f"manifest.json, benchmark_results.json (4 engines, Class A), and README.md receipt sync."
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
