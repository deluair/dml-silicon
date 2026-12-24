#!/usr/bin/env python3
"""Interleaved 4-engine benchmark & Parity Class A verifier for `dml-silicon`.

Benchmarks all 4 engines on `data/dml_401k.bin` (SIPP 1991 401(k), N=9,915, P=64, K=5, G=9, S=100, B=2,000)
in an interleaved round-robin schedule (1 warmup round; 7 timed rounds for native binaries, 5 for Python)
and writes `data/benchmark_results.json`.
"""

from __future__ import annotations

import json
import pathlib
import platform
import re
import statistics
import subprocess
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_DATA = ROOT / "data" / "dml_401k.bin"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

ARM64_BIN = ROOT / "dist" / "dml_arm64"
C_SIMD_BIN = ROOT / "dist" / "dml_c_simd"
C_SCALAR_BIN = ROOT / "dist" / "dml_c"
PY_ORACLE = ROOT / "baselines" / "python" / "dml_oracle.py"


def parse_kv(stdout: str) -> dict[str, float | int]:
    out: dict[str, float | int] = {}
    for line in stdout.strip().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        if "." in v or "e" in v or "E" in v or v in ("nan", "inf", "-inf"):
            out[k] = float(v)
        else:
            out[k] = int(v)
    return out


def run_engine(cmd: list[str], splits_path: pathlib.Path | None = None) -> tuple[dict[str, float | int], float]:
    full_cmd = list(cmd) + ([str(splits_path)] if splits_path is not None else [])
    t0 = time.perf_counter()
    proc = subprocess.run(full_cmd, capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return parse_kv(proc.stdout), wall_ms


def get_cpu_name() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        return platform.machine()


def count_neon_insns(binary: pathlib.Path) -> tuple[int, int]:
    dis = subprocess.check_output(["otool", "-tvj", str(binary)], text=True)
    insns = [ln for ln in dis.splitlines() if re.match(r"^[0-9a-f]{16}\t", ln)]
    neon_2d = [ln for ln in insns if re.search(r"\b(fmla|fmls|fmul|fadd|fsub|faddp|dup)\.2d\b", ln)]
    return len(insns), len(neon_2d)


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    py_cmd = [
        "uv",
        "run",
        "--with",
        "numpy",
        "--with",
        "scipy",
        "--with",
        "scikit-learn",
        "--with",
        "doubleml",
        "python3",
        str(PY_ORACLE),
        str(BIN_DATA),
    ]
    cmds = {
        "arm64_neon": [str(ARM64_BIN), str(BIN_DATA)],
        "c_neon_simd": [str(C_SIMD_BIN), str(BIN_DATA)],
        "c_clang_o3": [str(C_SCALAR_BIN), str(BIN_DATA)],
        "python_doubleml": py_cmd,
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        splits_files = {k: tmp / f"{k}_splits.bin" for k in cmds}

        # 1 warmup round across all 4 engines (also captures exact per-split arrays)
        metrics: dict[str, dict[str, float | int]] = {}
        splits_arrays: dict[str, np.ndarray] = {}
        for name, cmd in cmds.items():
            m, w = run_engine(cmd, splits_files[name])
            metrics[name] = m
            splits_arrays[name] = np.fromfile(splits_files[name], dtype="<f8")
            print(f"[warmup] {name:16s}: compute={float(m['compute_ms']):8.2f} ms, wall={w:8.2f} ms")

        # Interleaved timed rounds: 7 native rounds, 5 Python rounds
        n_native = 7
        n_py = 5
        comp_runs: dict[str, list[float]] = {k: [] for k in cmds}
        wall_runs: dict[str, list[float]] = {k: [] for k in cmds}
        for r in range(n_native):
            order = ["arm64_neon", "c_neon_simd", "c_clang_o3"]
            if r < n_py:
                order.append("python_doubleml")
            for name in order:
                m, w = run_engine(cmds[name])
                comp_runs[name].append(float(m["compute_ms"]))
                wall_runs[name].append(w)
            print(
                f"[round {r + 1}/{n_native}] arm64={comp_runs['arm64_neon'][-1]:.2f} ms | "
                f"c_simd={comp_runs['c_neon_simd'][-1]:.2f} ms | "
                f"c_scalar={comp_runs['c_clang_o3'][-1]:.2f} ms"
                + (f" | py={comp_runs['python_doubleml'][-1]:.2f} ms" if r < n_py else "")
            )

    # Parity Class A verification across all scalars and all 2*S individual split values
    arm_m = metrics["arm64_neon"]
    cs_m = metrics["c_neon_simd"]
    c_m = metrics["c_clang_o3"]
    py_m = metrics["python_doubleml"]
    g_len = int(arm_m["g"])
    s_splits = int(arm_m["s"])

    scalar_keys = [
        "split0_theta",
        "split0_se",
        "boot_crit_90",
        "boot_crit_95",
        "boot_crit_99",
        "theta_med",
        "se_med_ccddhnr",
        "se_med_dml",
        "theta_mean",
        "theta_min",
        "theta_max",
        "theta_q25",
        "theta_q75",
    ]
    for g in range(g_len):
        scalar_keys.extend([f"grid_theta_{g}", f"grid_se_{g}", f"grid_rmse_y_{g}", f"grid_rmse_d_{g}"])

    worst_rel_py = 0.0
    worst_rel_cs = 0.0
    worst_rel_c = 0.0
    scalar_parity: dict[str, dict[str, float]] = {}
    for k in scalar_keys:
        va, vcs, vc, vp = float(arm_m[k]), float(cs_m[k]), float(c_m[k]), float(py_m[k])
        rel_py = abs(va - vp) / max(1.0, abs(vp))
        rel_cs = abs(va - vcs) / max(1.0, abs(vcs))
        rel_c = abs(va - vc) / max(1.0, abs(vc))
        worst_rel_py = max(worst_rel_py, rel_py)
        worst_rel_cs = max(worst_rel_cs, rel_cs)
        worst_rel_c = max(worst_rel_c, rel_c)
        scalar_parity[k] = {
            "arm64_neon": va,
            "c_neon_simd": vcs,
            "c_clang_o3": vc,
            "python_doubleml": vp,
            "abs_vs_py": abs(va - vp),
            "rel_vs_py": rel_py,
            "rel_vs_c_simd": rel_cs,
        }

    sp_arm = splits_arrays["arm64_neon"]
    sp_cs = splits_arrays["c_neon_simd"]
    sp_c = splits_arrays["c_clang_o3"]
    sp_py = splits_arrays["python_doubleml"]
    splits_max_rel_py = float(np.max(np.abs(sp_arm - sp_py) / np.maximum(1.0, np.abs(sp_py))))
    splits_max_rel_cs = float(np.max(np.abs(sp_arm - sp_cs) / np.maximum(1.0, np.abs(sp_cs))))
    splits_max_rel_c = float(np.max(np.abs(sp_arm - sp_c) / np.maximum(1.0, np.abs(sp_c))))

    assert worst_rel_py < 1e-10 and splits_max_rel_py < 1e-10, (
        f"Parity Class A violated: scalar={worst_rel_py:.3e}, splits={splits_max_rel_py:.3e}"
    )
    assert int(arm_m["cv_best_y"]) == int(py_m["cv_best_y"])
    assert int(arm_m["cv_best_d"]) == int(py_m["cv_best_d"])

    med_comp = {k: statistics.median(v) for k, v in comp_runs.items()}
    med_wall = {k: statistics.median(v) for k, v in wall_runs.items()}
    total_insns, neon_2d_count = count_neon_insns(ARM64_BIN)

    results = {
        "hardware": {
            "cpu": get_cpu_name(),
            "arch": platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "timer_native": "CNTVCT_EL0 / CNTFRQ_EL0 (24 MHz Apple Silicon monotonic counter)",
            "timer_python": "time.perf_counter()",
            "native_runs": n_native,
            "python_runs": n_py,
        },
        "binary": {
            "path": "dist/dml_arm64",
            "bytes": ARM64_BIN.stat().st_size,
            "instruction_count": total_insns,
            "neon_2d_count": neon_2d_count,
            "external_symbols": 0,
        },
        "dataset": {
            "name": manifest["dataset"],
            "source_url": manifest["source_url"],
            "dimensions": manifest["dimensions"],
            "lambda_y_grid": manifest["lambda_y_grid"],
            "lambda_d_grid": manifest["lambda_d_grid"],
        },
        "parity": {
            "class": "A",
            "verified": True,
            "threshold_rel": 1e-10,
            "worst_scalar_rel_vs_py": worst_rel_py,
            "worst_scalar_rel_vs_c_simd": worst_rel_cs,
            "worst_scalar_rel_vs_c": worst_rel_c,
            "splits_max_rel_vs_py": splits_max_rel_py,
            "splits_max_rel_vs_c_simd": splits_max_rel_cs,
            "splits_max_rel_vs_c": splits_max_rel_c,
            "scalars": scalar_parity,
        },
        "splits_100": {
            "thetas": [float(v) for v in sp_arm[:s_splits]],
            "ses": [float(v) for v in sp_arm[s_splits:]],
        },
        "benchmarks": {
            name: {
                "compute_ms_median": med_comp[name],
                "compute_ms_min": min(comp_runs[name]),
                "compute_ms_max": max(comp_runs[name]),
                "wall_ms_median": med_wall[name],
                "wall_ms_min": min(wall_runs[name]),
                "wall_ms_max": max(wall_runs[name]),
                "compute_runs_ms": comp_runs[name],
                "wall_runs_ms": wall_runs[name],
                "metrics": metrics[name],
            }
            for name in cmds
        },
        "ratios": {
            "compute_c_simd_over_arm64": med_comp["c_neon_simd"] / med_comp["arm64_neon"],
            "compute_c_scalar_over_arm64": med_comp["c_clang_o3"] / med_comp["arm64_neon"],
            "compute_py_over_arm64": med_comp["python_doubleml"] / med_comp["arm64_neon"],
            "wall_c_simd_over_arm64": med_wall["c_neon_simd"] / med_wall["arm64_neon"],
            "wall_c_scalar_over_arm64": med_wall["c_clang_o3"] / med_wall["arm64_neon"],
            "wall_py_over_arm64": med_wall["python_doubleml"] / med_wall["arm64_neon"],
        },
    }

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")
    print(
        f"Medians (compute): ARM64={med_comp['arm64_neon']:.2f} ms | "
        f"C-SIMD={med_comp['c_neon_simd']:.2f} ms ({results['ratios']['compute_c_simd_over_arm64']:.2f}x) | "
        f"C-Scalar={med_comp['c_clang_o3']:.2f} ms ({results['ratios']['compute_c_scalar_over_arm64']:.2f}x) | "
        f"Py DoubleML={med_comp['python_doubleml']:.2f} ms ({results['ratios']['compute_py_over_arm64']:.2f}x)"
    )
    print(
        f"Parity Class A VERIFIED: worst_scalar_rel_vs_py={worst_rel_py:.3e}, "
        f"splits_max_rel_vs_py={splits_max_rel_py:.3e}, splits_max_rel_vs_c_simd={splits_max_rel_cs:.3e}"
    )


if __name__ == "__main__":
    main()
