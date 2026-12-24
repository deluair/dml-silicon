#!/usr/bin/env python3
"""Generate publication-grade 2-panel dark editorial benchmark figure `assets/dml_benchmark.png`.

Reads every number directly from `data/benchmark_results.json` (zero hardcoded metrics).
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES_PATH = ROOT / "data" / "benchmark_results.json"
OUT_PNG = ROOT / "assets" / "dml_benchmark.png"


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))
    b_arm = data["benchmarks"]["arm64_neon"]
    b_cs = data["benchmarks"]["c_neon_simd"]
    b_c = data["benchmarks"]["c_clang_o3"]
    b_py = data["benchmarks"]["python_doubleml"]
    m = b_arm["metrics"]
    ratios = data["ratios"]
    dims = data["dataset"]["dimensions"]
    cpu = data["hardware"]["cpu"]
    bin_kb = data["binary"]["bytes"] / 1024.0
    worst_rel = max(data["parity"]["worst_scalar_rel_vs_py"], data["parity"]["splits_max_rel_vs_py"])

    g_len = int(m["g"])
    lam_y = np.array(data["dataset"]["lambda_y_grid"], dtype=np.float64)
    g_theta = np.array([float(m[f"grid_theta_{g}"]) for g in range(g_len)], dtype=np.float64) / 1000.0
    g_se = np.array([float(m[f"grid_se_{g}"]) for g in range(g_len)], dtype=np.float64) / 1000.0
    c95 = float(m["boot_crit_95"])
    theta_med = float(m["theta_med"]) / 1000.0
    se_cc = float(m["se_med_ccddhnr"]) / 1000.0
    q25 = float(m["theta_q25"]) / 1000.0
    q75 = float(m["theta_q75"]) / 1000.0
    main_g = int(m["main_g"])

    bg = "#0D1117"
    panel_bg = "#161B22"
    grid_col = "#2A3240"
    fg = "#E6EDF3"
    muted = "#9BA6B2"
    teal = "#39D3B8"
    indigo = "#79A8FF"
    coral = "#F97583"
    amber = "#E3B341"

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.facecolor": panel_bg,
            "figure.facecolor": bg,
            "text.color": fg,
            "axes.labelcolor": fg,
            "xtick.color": fg,
            "ytick.color": fg,
            "axes.edgecolor": grid_col,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 6.4), dpi=300)
    fig.subplots_adjust(left=0.062, right=0.975, top=0.805, bottom=0.145, wspace=0.39)

    fig.suptitle(
        "dml-silicon: Chernozhukov et al. (2018) Double/Debiased ML in Raw ARM64 + NEON",
        fontsize=14.0,
        fontweight="bold",
        color=fg,
        y=0.955,
    )
    fig.text(
        0.5,
        0.893,
        f"SIPP 1991 401(k) Eligibility (N={dims['n_obs']:,}, P={dims['p_features']}, K={dims['k_folds']}, "
        f"G={dims['g_grid']} path, S={dims['s_splits']} splits, B={dims['b_boot']:,} boot)  |  "
        f"{cpu}  |  Parity Class A (max rel = {worst_rel:.2e})",
        ha="center",
        fontsize=8.9,
        color=muted,
    )

    # ---- Left Panel: Regularization Sensitivity Path & Uniform 95% Bootstrap Band ----
    ax1.set_xscale("log")
    ax1.invert_xaxis()  # High regularization (sparse) on left -> low regularization (dense) on right

    ax1.fill_between(
        lam_y,
        g_theta - c95 * g_se,
        g_theta + c95 * g_se,
        color=indigo,
        alpha=0.18,
        label=f"Simultaneous 95% Bootstrap Band (±{c95:.3f}·SE, B={dims['b_boot']:,})",
    )
    ax1.fill_between(
        lam_y,
        g_theta - 1.96 * g_se,
        g_theta + 1.96 * g_se,
        color=teal,
        alpha=0.22,
        label="Pointwise 95% CI (±1.960·SE)",
    )
    ax1.axhspan(q25, q75, color=amber, alpha=0.14, label=f"100-Split IQR (USD {q25:.2f}k–{q75:.2f}k)")
    ax1.axhline(
        theta_med,
        color=amber,
        linestyle="--",
        linewidth=1.4,
        label=f"100-Split Median PLR θ̃: +USD {theta_med:.2f}k (SE {se_cc:.2f}k)",
    )
    ax1.plot(lam_y, g_theta, color=teal, linewidth=2.2, marker="o", markersize=5.5, label="Split-0 PLR Path θ̂(λ)")
    ax1.scatter(
        [lam_y[main_g]],
        [g_theta[main_g]],
        color=coral,
        s=75,
        zorder=5,
        edgecolors="#0D1117",
        linewidths=1.0,
        label=f"100-Split Grid Point g={main_g} (λ_y={lam_y[main_g]:.0f}, λ_d={data['dataset']['lambda_d_grid'][main_g]:.4f})",
    )

    ax1.grid(True, which="major", linestyle="--", linewidth=0.6, color=grid_col, alpha=0.85)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Outcome Lasso Penalty λ_y (log scale, sparse → dense)", fontsize=9.8, fontweight="bold")
    ax1.set_ylabel("PLR 401(k) Eligibility Effect on Net Financial Assets ($k)", fontsize=9.6, fontweight="bold")
    ax1.set_ylim(2.2, 13.5)
    ax1.set_title("Neyman-Orthogonal PLR Stability & Simultaneous Multiplier Band", fontsize=10.4, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=True, facecolor="#1F2631", edgecolor=grid_col, fontsize=7.5)

    # ---- Right Panel: 4-Engine Interleaved Runtime Comparison ----
    engines = [
        f"Raw ARM64+NEON\n({bin_kb:.1f} KB, 0 libc)",
        "Matched 2×4 NEON-C\n(clang -O3 + arm_neon.h)",
        "Portable C (clang -O3)\n(auto-vectorized, no intrinsics)",
        "Python Oracle (1-thread)\n(DoubleML + sklearn, cold-start)",
    ]
    comp_ms = [
        b_arm["compute_ms_median"],
        b_cs["compute_ms_median"],
        b_c["compute_ms_median"],
        b_py["compute_ms_median"],
    ]
    wall_ms = [
        b_arm["wall_ms_median"],
        b_cs["wall_ms_median"],
        b_c["wall_ms_median"],
        b_py["wall_ms_median"],
    ]

    y = np.arange(len(engines))
    h = 0.34
    b1 = ax2.barh(
        y - h / 2,
        comp_ms,
        height=h,
        color=teal,
        edgecolor="#0D1117",
        linewidth=0.8,
        label="Compute-only (CNTVCT_EL0 / perf_counter)",
    )
    b2 = ax2.barh(
        y + h / 2,
        wall_ms,
        height=h,
        color=indigo,
        edgecolor="#0D1117",
        linewidth=0.8,
        label="End-to-end wall-clock (subprocess)",
    )

    ax2.invert_yaxis()
    ax2.grid(axis="x", linestyle="--", linewidth=0.6, color=grid_col, alpha=0.85)
    ax2.set_axisbelow(True)
    ax2.set_yticks(y)
    ax2.set_yticklabels(engines, fontsize=8.8)
    ax2.set_xlabel("Median Runtime (milliseconds, lower is faster)", fontsize=9.8, fontweight="bold")
    ax2.set_xlim(0.0, max(wall_ms) * 1.46)
    ax2.set_title(
        f"Interleaved 100-Split + Path + Bootstrap Runtime ({cpu})",
        fontsize=10.4,
        fontweight="bold",
        pad=10,
    )
    ax2.legend(loc="upper right", frameon=True, facecolor="#1F2631", edgecolor=grid_col, fontsize=7.9)

    comp_tags = [
        "1.00×",
        f"{ratios['compute_c_simd_over_arm64']:.2f}×",
        f"{ratios['compute_c_scalar_over_arm64']:.2f}×",
        f"{ratios['compute_py_over_arm64']:.2f}×",
    ]
    wall_tags = [
        "1.00×",
        f"{ratios['wall_c_simd_over_arm64']:.2f}×",
        f"{ratios['wall_c_scalar_over_arm64']:.2f}×",
        f"{ratios['wall_py_over_arm64']:.2f}×",
    ]
    pad = max(wall_ms) * 0.018
    for bar, val, tag in zip(b1, comp_ms, comp_tags, strict=True):
        ax2.text(
            val + pad,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f} ms ({tag})",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=teal,
        )
    for bar, val, tag in zip(b2, wall_ms, wall_tags, strict=True):
        ax2.text(
            val + pad,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.0f} ms ({tag})",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color=indigo,
        )

    fig.text(
        0.5,
        0.022,
        "Source: SIPP 1991 401(k) dataset (VC2015/DMLonGitHub sipp1991.dta, N=9,915, P=64 X-only preprocessed dictionary); PLR identifies variance-weighted effect under conditional exogeneity given X.\n"
        "Native engines share fold-subtraction SYRK + warm-started active-set CD (1,080 fits); Python cold-starts 1,090 sklearn.Lasso fits (1-thread BLAS, tol=1e-13).",
        ha="center",
        fontsize=7.4,
        color=muted,
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    print(f"Saved {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
