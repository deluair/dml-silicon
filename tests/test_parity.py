"""Gate 4: Exact Parity Class A (rel < 1e-10) vs DoubleML/scikit-learn, Elastic-Net/Ridge, & safety tests."""

from __future__ import annotations

import math
import pathlib
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.dml_oracle import load_dml1, plr_score
from scripts.prepare_data import DML1_MAGIC, pack_dml1

ARM64_BIN = ROOT / "dist" / "dml_arm64"
C_SIMD_BIN = ROOT / "dist" / "dml_c_simd"
C_SCALAR_BIN = ROOT / "dist" / "dml_c"
PY_ORACLE = ROOT / "baselines" / "python" / "dml_oracle.py"
BIN_401K = ROOT / "data" / "dml_401k.bin"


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


def run_native(binary: pathlib.Path, data_path: pathlib.Path, splits_path: pathlib.Path | None = None) -> dict:
    cmd = [str(binary), str(data_path)] + ([str(splits_path)] if splits_path is not None else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return parse_kv(proc.stdout)


def run_python_oracle(data_path: pathlib.Path, splits_path: pathlib.Path | None = None) -> dict:
    cmd = [sys.executable, str(PY_ORACLE), str(data_path)] + ([str(splits_path)] if splits_path is not None else [])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return parse_kv(proc.stdout)


def assert_parity_class_a(m_arm: dict, m_ref: dict, tol: float = 1e-10) -> None:
    for int_k in ("n", "p", "k", "g", "s", "b", "main_g", "cv_best_y", "cv_best_d"):
        assert int(m_arm[int_k]) == int(m_ref[int_k]), f"Mismatch on {int_k}: {m_arm[int_k]} != {m_ref[int_k]}"

    g_len = int(m_arm["g"])
    float_keys = [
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
        float_keys.extend([f"grid_theta_{g}", f"grid_se_{g}", f"grid_rmse_y_{g}", f"grid_rmse_d_{g}"])

    for k in float_keys:
        va, vr = float(m_arm[k]), float(m_ref[k])
        assert math.isfinite(va) and math.isfinite(vr), f"Non-finite value on {k}: arm={va}, ref={vr}"
        # Hybrid error: relative for |ref| >= 1.0, absolute for |ref| < 1.0
        rel = abs(va - vr) / max(1.0, abs(vr))
        assert rel < tol, f"Parity violation on {k}: arm={va:.16e}, ref={vr:.16e}, rel={rel:.3e}"


def _solve_cd_reference(
    gram: np.ndarray,
    c_vec: np.ndarray,
    lam: float,
    l1_ratio: float,
    tol: float = 1e-12,
    max_iter: int = 50000,
) -> tuple[np.ndarray, int]:
    """Reference active-set covariance-update CD solver matching native engines."""
    p = len(c_vec)
    l1 = lam * l1_ratio
    l2 = lam * (1.0 - l1_ratio)
    beta = np.zeros(p, dtype=np.float64)
    g_vec = np.zeros(p, dtype=np.float64)
    active = np.zeros(p, dtype=bool)
    iters = 0
    while True:
        max_rel = 0.0
        for j in range(p):
            g_jj = gram[j, j]
            denom = g_jj + l2
            old_b = beta[j]
            rho = c_vec[j] - g_vec[j] + g_jj * old_b
            new_b = 0.0
            if denom > 0.0:
                if rho > l1:
                    new_b = (rho - l1) / denom
                elif rho < -l1:
                    new_b = (rho + l1) / denom
            delta = new_b - old_b
            if delta != 0.0:
                beta[j] = new_b
                active[j] = new_b != 0.0
                g_vec += delta * gram[j]
                rel = abs(delta) / max(1.0, abs(new_b))
                assert math.isfinite(rel)
                max_rel = max(max_rel, rel)
        iters += 1
        if max_rel < tol:
            return beta, iters
        assert iters < max_iter, "Reference CD did not converge"
        if iters + 1 >= max_iter:
            continue
        while True:
            act_rel = 0.0
            for j in range(p):
                if not active[j]:
                    continue
                g_jj = gram[j, j]
                denom = g_jj + l2
                old_b = beta[j]
                rho = c_vec[j] - g_vec[j] + g_jj * old_b
                new_b = 0.0
                if denom > 0.0:
                    if rho > l1:
                        new_b = (rho - l1) / denom
                    elif rho < -l1:
                        new_b = (rho + l1) / denom
                delta = new_b - old_b
                if delta != 0.0:
                    beta[j] = new_b
                    if new_b == 0.0:
                        active[j] = False
                    g_vec += delta * gram[j]
                    rel = abs(delta) / max(1.0, abs(new_b))
                    assert math.isfinite(rel)
                    act_rel = max(act_rel, rel)
            iters += 1
            assert iters < max_iter, "Reference CD did not converge"
            if act_rel < tol or iters + 1 >= max_iter:
                break


def _kkt_residuals(
    gram: np.ndarray, c_vec: np.ndarray, beta: np.ndarray, lam: float, l1_ratio: float
) -> tuple[float, float]:
    """Return (max active |g_j + l1*sign(b_j)|, max inactive max(0, |g_j| - l1))."""
    l1 = lam * l1_ratio
    l2 = lam * (1.0 - l1_ratio)
    grad = gram @ beta + l2 * beta - c_vec
    act = beta != 0.0
    inact = ~act
    act_res = float(np.max(np.abs(grad[act] + l1 * np.sign(beta[act])))) if np.any(act) else 0.0
    inact_viol = float(np.max(np.maximum(0.0, np.abs(grad[inact]) - l1))) if np.any(inact) else 0.0
    return act_res, inact_viol


def test_401k_exact_parity_class_a_all_4_engines(tmp_path: pathlib.Path) -> None:
    sp_arm_p = tmp_path / "arm.bin"
    sp_cs_p = tmp_path / "cs.bin"
    sp_c_p = tmp_path / "c.bin"
    sp_py_p = tmp_path / "py.bin"

    m_arm = run_native(ARM64_BIN, BIN_401K, sp_arm_p)
    m_cs = run_native(C_SIMD_BIN, BIN_401K, sp_cs_p)
    m_c = run_native(C_SCALAR_BIN, BIN_401K, sp_c_p)
    m_py = run_python_oracle(BIN_401K, sp_py_p)

    # Parity Class A (< 1e-10) vs DoubleML+sklearn, C-SIMD, and Portable C
    assert_parity_class_a(m_arm, m_py, tol=1e-10)
    assert_parity_class_a(m_arm, m_cs, tol=1e-12)
    assert_parity_class_a(m_arm, m_c, tol=1e-12)

    # All 200 individual split (theta_s, se_s) values verified across ALL 4 engines (including Portable C!)
    sp_arm = np.fromfile(sp_arm_p, dtype="<f8")
    sp_cs = np.fromfile(sp_cs_p, dtype="<f8")
    sp_c = np.fromfile(sp_c_p, dtype="<f8")
    sp_py = np.fromfile(sp_py_p, dtype="<f8")
    for arr in (sp_arm, sp_cs, sp_c, sp_py):
        assert arr.shape == (200,)
        assert bool(np.all(np.isfinite(arr)))
    assert float(np.max(np.abs(sp_arm - sp_py) / np.maximum(1.0, np.abs(sp_py)))) < 1e-10
    assert float(np.max(np.abs(sp_arm - sp_cs) / np.maximum(1.0, np.abs(sp_cs)))) < 1e-12
    assert float(np.max(np.abs(sp_arm - sp_c) / np.maximum(1.0, np.abs(sp_c)))) < 1e-12

    # Economic sanity check: canonical Chernozhukov et al. (2018) 401(k) eligibility PLR effect ~$9,000-$10,000
    assert 8500.0 < float(m_arm["theta_med"]) < 10000.0
    assert 1000.0 < float(m_arm["se_med_ccddhnr"]) < 1600.0
    assert float(m_arm["boot_crit_95"]) > 1.96


def test_direct_kkt_optimality_synthetic_and_401k(tmp_path: pathlib.Path) -> None:
    """Directly verify Lasso/Elastic-Net/Ridge KKT optimality residuals and exact match to native binaries."""
    # 1. Synthetic unit-scale Lasso (l1=1.0), Elastic-Net (l1=0.5), Ridge (l1=0.0): strict unscaled < 1e-9 KKT
    for l1_ratio in (1.0, 0.5, 0.0):
        rng = np.random.default_rng(900 + int(l1_ratio * 10))
        n_obs, p_dim, k_folds = 120, 8, 3
        x_mat = rng.normal(size=(n_obs, p_dim))
        beta_d = np.array([0.8, -0.5, 0.0, 0.3, 0.0, 0.0, 0.4, 0.0])
        beta_y = np.array([1.2, 0.0, -0.7, 0.5, 0.0, 0.3, 0.0, 0.0])
        d = x_mat @ beta_d + rng.normal(scale=0.6, size=n_obs)
        y = 2.5 * d + x_mat @ beta_y + rng.normal(scale=0.7, size=n_obs)
        folds = np.array([[i % k_folds for i in range(n_obs)]], dtype=np.uint8)
        lam_y = np.array([0.20, 0.05], dtype=np.float64)
        lam_d = np.array([0.15, 0.04], dtype=np.float64)

        bin_path = tmp_path / f"kkt_{l1_ratio:.1f}.bin"
        pack_dml1(
            bin_path,
            y=y,
            d=d,
            x_mat=x_mat,
            lam_y=lam_y,
            lam_d=lam_d,
            folds=folds,
            k_folds=k_folds,
            main_g=1,
            b_boot=64,
            max_iter=20000,
            boot_seed=42,
            l1_ratio=l1_ratio,
            tol=1e-13,
        )
        m_arm = run_native(ARM64_BIN, bin_path)

        f0 = folds[0]
        for g_idx in range(len(lam_y)):
            l_hat = np.empty(n_obs, dtype=np.float64)
            m_hat = np.empty(n_obs, dtype=np.float64)
            for k in range(k_folds):
                tr, va = f0 != k, f0 == k
                x_tr, x_va = x_mat[tr], x_mat[va]
                xm = x_tr.mean(axis=0)
                ym, dm = float(y[tr].mean()), float(d[tr].mean())
                xc = x_tr - xm
                gram = (xc.T @ xc) / x_tr.shape[0]
                cy = (xc.T @ (y[tr] - ym)) / x_tr.shape[0]
                cd = (xc.T @ (d[tr] - dm)) / x_tr.shape[0]

                by, _ = _solve_cd_reference(gram, cy, float(lam_y[g_idx]), l1_ratio, tol=1e-13)
                bd, _ = _solve_cd_reference(gram, cd, float(lam_d[g_idx]), l1_ratio, tol=1e-13)
                act_y, inact_y = _kkt_residuals(gram, cy, by, float(lam_y[g_idx]), l1_ratio)
                act_d, inact_d = _kkt_residuals(gram, cd, bd, float(lam_d[g_idx]), l1_ratio)
                assert act_y < 1e-9 and inact_y < 1e-9, f"Y KKT violated (l1={l1_ratio}): {act_y:.3e}, {inact_y:.3e}"
                assert act_d < 1e-9 and inact_d < 1e-9, f"D KKT violated (l1={l1_ratio}): {act_d:.3e}, {inact_d:.3e}"

                l_hat[va] = ym + (x_va - xm) @ by
                m_hat[va] = dm + (x_va - xm) @ bd

            th, se, _ = plr_score(y, d, l_hat, m_hat)
            rmse_y = math.sqrt(float(np.mean((y - l_hat) ** 2)))
            rmse_d = math.sqrt(float(np.mean((d - m_hat) ** 2)))
            assert abs(float(m_arm[f"grid_theta_{g_idx}"]) - th) / max(1.0, abs(th)) < 1e-12
            assert abs(float(m_arm[f"grid_se_{g_idx}"]) - se) / max(1.0, abs(se)) < 1e-12
            assert abs(float(m_arm[f"grid_rmse_y_{g_idx}"]) - rmse_y) / max(1.0, abs(rmse_y)) < 1e-12
            assert abs(float(m_arm[f"grid_rmse_d_{g_idx}"]) - rmse_d) / max(1.0, abs(rmse_d)) < 1e-12

    # 2. Canonical SIPP 1991 401(k): verify KKT across all 5 folds x 9 penalties (90 fits) & exact binary match
    inp = load_dml1(BIN_401K)
    y4, d4, x4, f4 = inp["y"], inp["d"], inp["X"], inp["folds"][0]
    m_arm_401k = run_native(ARM64_BIN, BIN_401K)
    for g_idx in range(inp["g"]):
        l_hat = np.empty(inp["n"], dtype=np.float64)
        m_hat = np.empty(inp["n"], dtype=np.float64)
        for k in range(inp["k"]):
            tr, va = f4 != k, f4 == k
            x_tr, x_va = x4[tr], x4[va]
            xm = x_tr.mean(axis=0)
            ym, dm = float(y4[tr].mean()), float(d4[tr].mean())
            xc = x_tr - xm
            gram = (xc.T @ xc) / x_tr.shape[0]
            cy = (xc.T @ (y4[tr] - ym)) / x_tr.shape[0]
            cd = (xc.T @ (d4[tr] - dm)) / x_tr.shape[0]

            by, _ = _solve_cd_reference(gram, cy, float(inp["lam_y"][g_idx]), 1.0, tol=1e-12)
            bd, _ = _solve_cd_reference(gram, cd, float(inp["lam_d"][g_idx]), 1.0, tol=1e-12)
            act_y, inact_y = _kkt_residuals(gram, cy, by, float(inp["lam_y"][g_idx]), 1.0)
            act_d, inact_d = _kkt_residuals(gram, cd, bd, float(inp["lam_d"][g_idx]), 1.0)
            scale_y = max(1.0, float(np.max(np.abs(cy))))
            assert act_y / scale_y < 1e-11 and act_y < 1e-8 and inact_y <= 1e-9, (
                f"401k Y KKT residual: act={act_y:.3e} (rel={act_y / scale_y:.3e}), inact={inact_y:.3e}"
            )
            assert act_d < 1e-9 and inact_d <= 1e-9, f"401k D KKT residual: act={act_d:.3e}, inact={inact_d:.3e}"

            l_hat[va] = ym + (x_va - xm) @ by
            m_hat[va] = dm + (x_va - xm) @ bd

        th, se, _ = plr_score(y4, d4, l_hat, m_hat)
        assert abs(float(m_arm_401k[f"grid_theta_{g_idx}"]) - th) / max(1.0, abs(th)) < 1e-10
        assert abs(float(m_arm_401k[f"grid_se_{g_idx}"]) - se) / max(1.0, abs(se)) < 1e-10


@pytest.mark.parametrize("l1_ratio", [1.0, 0.5, 0.0])
def test_unaligned_dims_elastic_net_ridge_and_large_shift_parity(tmp_path: pathlib.Path, l1_ratio: float) -> None:
    """Verify non-multiple-of-4 N/P/B, odd G/S, Elastic-Net/Ridge, and actual +1e4 mean-shift invariance."""
    rng = np.random.default_rng(12345 + int(l1_ratio * 100))
    n_obs, p_dim, k_folds, s_splits, b_boot = 203, 7, 3, 7, 101
    x_unshifted = rng.normal(size=(n_obs, p_dim))
    x_shifted = x_unshifted + 1.0e4  # +1e4 covariate shift tests centering invariance directly
    beta_y = np.array([1.5, -0.8, 0.4, 0.0, 0.0, 0.6, 0.0])
    beta_d = np.array([0.7, 0.0, -0.5, 0.3, 0.0, 0.0, 0.2])
    true_theta = 2.75
    d_unshifted = x_unshifted @ beta_d + rng.normal(scale=0.6, size=n_obs)
    y_unshifted = true_theta * d_unshifted + x_unshifted @ beta_y + rng.normal(scale=0.8, size=n_obs)
    d_shifted = d_unshifted + 500.0
    y_shifted = y_unshifted - 2500.0

    folds = np.empty((s_splits, n_obs), dtype=np.uint8)
    for s in range(s_splits):
        perm = rng.permutation(n_obs)
        f = np.empty(n_obs, dtype=np.uint8)
        for pos, idx in enumerate(perm):
            f[idx] = pos % k_folds
        folds[s] = f

    lam_y = np.array([0.25, 0.10, 0.04], dtype=np.float64)
    lam_d = np.array([0.15, 0.06, 0.02], dtype=np.float64)
    bin_unshifted = tmp_path / f"syn_unshifted_{l1_ratio:.1f}.bin"
    bin_shifted = tmp_path / f"syn_shifted_{l1_ratio:.1f}.bin"
    for p_out, yy, dd, xx in (
        (bin_unshifted, y_unshifted, d_unshifted, x_unshifted),
        (bin_shifted, y_shifted, d_shifted, x_shifted),
    ):
        pack_dml1(
            p_out,
            y=yy,
            d=dd,
            x_mat=xx,
            lam_y=lam_y,
            lam_d=lam_d,
            folds=folds,
            k_folds=k_folds,
            main_g=1,
            b_boot=b_boot,
            max_iter=20000,
            boot_seed=0xCAFEBABE12345678,
            l1_ratio=l1_ratio,
            tol=1e-13,
        )

    m_arm_un = run_native(ARM64_BIN, bin_unshifted)
    m_arm = run_native(ARM64_BIN, bin_shifted)
    m_cs = run_native(C_SIMD_BIN, bin_shifted)
    m_c = run_native(C_SCALAR_BIN, bin_shifted)
    m_py = run_python_oracle(bin_shifted)

    # Shifted vs unshifted mean-shift invariance directly verified (< 1e-10)
    assert_parity_class_a(m_arm, m_arm_un, tol=1e-10)
    assert_parity_class_a(m_arm, m_py, tol=1e-10)
    assert_parity_class_a(m_arm, m_cs, tol=1e-12)
    assert_parity_class_a(m_arm, m_c, tol=1e-12)
    assert abs(float(m_arm["theta_med"]) - true_theta) < 0.35


@pytest.mark.parametrize("binary", [ARM64_BIN, C_SIMD_BIN, C_SCALAR_BIN])
def test_malformed_nan_singularity_and_nonconvergence_safety(tmp_path: pathlib.Path, binary: pathlib.Path) -> None:
    # 1. Missing CLI argument -> exit 1
    assert subprocess.run([str(binary)], capture_output=True, check=False).returncode == 1

    # 2. Missing file -> exit 2
    assert subprocess.run([str(binary), str(tmp_path / "missing.bin")], capture_output=True, check=False).returncode == 2

    # 3. Truncated header -> exit 2
    trunc = tmp_path / "trunc.bin"
    trunc.write_bytes(b"DML1\x00\x00\x00\x00" + b"\x00" * 16)
    assert subprocess.run([str(binary), str(trunc)], capture_output=True, check=False).returncode == 2

    # Helper for valid tiny fixture
    rng = np.random.default_rng(7)
    n_obs, p_dim, k_folds = 20, 4, 2
    x_mat = rng.normal(size=(n_obs, p_dim))
    d = rng.normal(size=n_obs)
    y = 2.0 * d + rng.normal(size=n_obs)
    folds = np.array([[i % k_folds for i in range(n_obs)]], dtype=np.uint8)
    lam_y = np.array([0.05], dtype=np.float64)
    lam_d = np.array([0.05], dtype=np.float64)

    def make_case(name: str, **kw: object) -> pathlib.Path:
        p = tmp_path / f"{name}.bin"
        pack_dml1(
            p,
            y=kw.get("y", y),  # type: ignore[arg-type]
            d=kw.get("d", d),  # type: ignore[arg-type]
            x_mat=kw.get("x_mat", x_mat),  # type: ignore[arg-type]
            lam_y=kw.get("lam_y", lam_y),  # type: ignore[arg-type]
            lam_d=kw.get("lam_d", lam_d),  # type: ignore[arg-type]
            folds=kw.get("folds", folds),  # type: ignore[arg-type]
            k_folds=int(kw.get("k_folds", k_folds)),  # type: ignore[arg-type]
            main_g=int(kw.get("main_g", 0)),  # type: ignore[arg-type]
            b_boot=int(kw.get("b_boot", 10)),  # type: ignore[arg-type]
            max_iter=int(kw.get("max_iter", 5000)),  # type: ignore[arg-type]
            boot_seed=1,
            l1_ratio=float(kw.get("l1_ratio", 1.0)),  # type: ignore[arg-type]
            tol=float(kw.get("tol", 1e-12)),  # type: ignore[arg-type]
        )
        return p

    # 4. Bad magic -> exit 2
    p_bad_magic = make_case("bad_magic")
    raw = bytearray(p_bad_magic.read_bytes())
    raw[:8] = struct.pack("<Q", DML1_MAGIC ^ 1)
    p_bad_magic.write_bytes(bytes(raw))
    assert subprocess.run([str(binary), str(p_bad_magic)], capture_output=True, check=False).returncode == 2

    # 5. Truncated payload -> exit 2
    p_short = make_case("short_payload")
    p_short.write_bytes(p_short.read_bytes()[:-5])
    assert subprocess.run([str(binary), str(p_short)], capture_output=True, check=False).returncode == 2

    # 5b. Trailing bytes appended -> exit 2
    p_trail = make_case("trailing_bytes")
    p_trail.write_bytes(p_trail.read_bytes() + b"\x00")
    assert subprocess.run([str(binary), str(p_trail)], capture_output=True, check=False).returncode == 2

    # 6. NaN and Inf in X, y, d, lambda, tol -> exit 2
    x_nan = x_mat.copy()
    x_nan[3, 2] = float("nan")
    assert subprocess.run([str(binary), str(make_case("x_nan", x_mat=x_nan))], capture_output=True, check=False).returncode == 2

    x_inf = x_mat.copy()
    x_inf[2, 1] = float("inf")
    assert subprocess.run([str(binary), str(make_case("x_inf", x_mat=x_inf))], capture_output=True, check=False).returncode == 2

    y_nan = y.copy()
    y_nan[1] = float("nan")
    assert subprocess.run([str(binary), str(make_case("y_nan", y=y_nan))], capture_output=True, check=False).returncode == 2

    y_inf = y.copy()
    y_inf[1] = float("-inf")
    assert subprocess.run([str(binary), str(make_case("y_inf", y=y_inf))], capture_output=True, check=False).returncode == 2

    d_nan = d.copy()
    d_nan[4] = float("nan")
    assert subprocess.run([str(binary), str(make_case("d_nan", d=d_nan))], capture_output=True, check=False).returncode == 2

    d_inf = d.copy()
    d_inf[4] = float("inf")
    assert subprocess.run([str(binary), str(make_case("d_inf", d=d_inf))], capture_output=True, check=False).returncode == 2

    assert (
        subprocess.run(
            [str(binary), str(make_case("lam_y_nan", lam_y=np.array([float("nan")])))],
            capture_output=True,
            check=False,
        ).returncode
        == 2
    )
    assert (
        subprocess.run(
            [str(binary), str(make_case("lam_d_inf", lam_d=np.array([float("inf")])))],
            capture_output=True,
            check=False,
        ).returncode
        == 2
    )

    # 7. Negative lambda -> exit 2
    p_neglam = make_case("neg_lam", lam_y=np.array([-0.1]))
    assert subprocess.run([str(binary), str(p_neglam)], capture_output=True, check=False).returncode == 2

    # 8. Out-of-bounds fold index -> exit 2
    f_oob = folds.copy()
    f_oob[0, 5] = k_folds
    p_oob = make_case("fold_oob", folds=f_oob)
    assert subprocess.run([str(binary), str(p_oob)], capture_output=True, check=False).returncode == 2

    # 9. Empty fold (all zeros) -> exit 2
    f_empty = np.zeros_like(folds)
    p_empty = make_case("fold_empty", folds=f_empty)
    assert subprocess.run([str(binary), str(p_empty)], capture_output=True, check=False).returncode == 2

    # 10. NaN / Inf tolerance -> exit 2
    p_nantol = make_case("nan_tol", tol=float("nan"))
    assert subprocess.run([str(binary), str(p_nantol)], capture_output=True, check=False).returncode == 2
    p_inftol = make_case("inf_tol", tol=float("inf"))
    assert subprocess.run([str(binary), str(p_inftol)], capture_output=True, check=False).returncode == 2

    # 11. Singular treatment (constant D => dt == 0 => den == 0) -> explicit exit 6
    p_sing = make_case("singular_d", d=np.ones(n_obs))
    assert subprocess.run([str(binary), str(p_sing)], capture_output=True, check=False).returncode == 6

    # 12. Finite-input overflow (rescaled D/Y => den == +Inf) -> explicit exit 6 (NEVER exit 0!)
    p_overflow = make_case(
        "overflow_den",
        y=y * 1.0e160,
        d=d * 1.0e160,
        lam_y=np.array([1.0e170]),
        lam_d=np.array([1.0e170]),
    )
    assert subprocess.run([str(binary), str(p_overflow)], capture_output=True, check=False).returncode == 6

    # 13. Zero score norm (exact noiseless y = 2*d => psi == 0 => undefined 0/0 studentized bootstrap) -> exit 6
    p_zero_psi = make_case("zero_score_norm", y=2.0 * d, lam_y=np.array([1.0e6]), lam_d=np.array([1.0e6]))
    assert subprocess.run([str(binary), str(p_zero_psi)], capture_output=True, check=False).returncode == 6

    # 14. Forced non-convergence (max_iter = 1, ultra-tight tol) -> explicit exit 7
    p_nc = make_case("nonconv", max_iter=1, tol=1e-15, lam_y=np.array([1e-6]), lam_d=np.array([1e-6]))
    assert subprocess.run([str(binary), str(p_nc)], capture_output=True, check=False).returncode == 7

    # 15. Strict max_iter = 2 enforcement: total sweeps MUST NEVER exceed max_iter per fit (4 fits => <= 8 sweeps)
    p_mi2_nc = make_case("maxiter2_nc", max_iter=2, tol=1e-15, lam_y=np.array([1e-6]), lam_d=np.array([1e-6]))
    proc_mi2_nc = subprocess.run([str(binary), str(p_mi2_nc)], capture_output=True, text=True, check=False)
    assert proc_mi2_nc.returncode == 7, (
        f"Expected exit 7 on tight max_iter=2 fit, got rc={proc_mi2_nc.returncode}\n{proc_mi2_nc.stdout}"
    )

    p_mi2_ok = make_case("maxiter2_ok", max_iter=2, tol=1e-12, lam_y=np.array([1e3]), lam_d=np.array([1e3]))
    proc_mi2_ok = subprocess.run([str(binary), str(p_mi2_ok)], capture_output=True, text=True, check=False)
    assert proc_mi2_ok.returncode == 0
    kv_mi2 = parse_kv(proc_mi2_ok.stdout)
    # 2 folds * 1 grid * 2 targets = 4 fits; strict ceiling <= 4 * 2 = 8 total sweeps
    assert int(kv_mi2["total_cd_iters"]) <= 8, f"Sweep ceiling violated: {kv_mi2['total_cd_iters']} > 8"


def test_python_oracle_rejects_trailing_overflow_and_zero_score_norm(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(11)
    n_obs, p_dim, k_folds = 20, 4, 2
    x_mat = rng.normal(size=(n_obs, p_dim))
    d = rng.normal(size=n_obs)
    y = 2.0 * d + rng.normal(size=n_obs)
    folds = np.array([[i % k_folds for i in range(n_obs)]], dtype=np.uint8)

    p_trail = tmp_path / "py_trail.bin"
    pack_dml1(p_trail, y, d, x_mat, np.array([0.05]), np.array([0.05]), folds, k_folds, 0, 10, 5000, 1, 1.0, 1e-12)
    p_trail.write_bytes(p_trail.read_bytes() + b"\x00")
    assert subprocess.run([sys.executable, str(PY_ORACLE), str(p_trail)], capture_output=True, check=False).returncode == 2

    p_ovf = tmp_path / "py_ovf.bin"
    pack_dml1(
        p_ovf, y * 1.0e160, d * 1.0e160, x_mat, np.array([1.0e170]), np.array([1.0e170]), folds, k_folds, 0, 10, 5000, 1, 1.0, 1e-12
    )
    assert subprocess.run([sys.executable, str(PY_ORACLE), str(p_ovf)], capture_output=True, check=False).returncode == 6

    p_zpsi = tmp_path / "py_zpsi.bin"
    pack_dml1(p_zpsi, 2.0 * d, d, x_mat, np.array([1.0e6]), np.array([1.0e6]), folds, k_folds, 0, 10, 5000, 1, 1.0, 1e-12)
    assert subprocess.run([sys.executable, str(PY_ORACLE), str(p_zpsi)], capture_output=True, check=False).returncode == 6
