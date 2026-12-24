"""Gate 4: Exact Parity Class A (rel < 1e-10) vs DoubleML/scikit-learn, Elastic-Net/Ridge, & safety tests."""

from __future__ import annotations

import pathlib
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
        rel = abs(va - vr) / max(1.0, abs(vr))
        assert rel < tol, f"Parity violation on {k}: arm={va:.16e}, ref={vr:.16e}, rel={rel:.3e}"


def test_401k_exact_parity_class_a_all_4_engines(tmp_path: pathlib.Path) -> None:
    sp_arm_p = tmp_path / "arm.bin"
    sp_cs_p = tmp_path / "cs.bin"
    sp_c_p = tmp_path / "c.bin"
    sp_py_p = tmp_path / "py.bin"

    m_arm = run_native(ARM64_BIN, BIN_401K, sp_arm_p)
    m_cs = run_native(C_SIMD_BIN, BIN_401K, sp_cs_p)
    m_c = run_native(C_SCALAR_BIN, BIN_401K, sp_c_p)
    m_py = run_python_oracle(BIN_401K, sp_py_p)

    # Parity Class A (< 1e-10) vs DoubleML+sklearn, C-SIMD, and C-Scalar
    assert_parity_class_a(m_arm, m_py, tol=1e-10)
    assert_parity_class_a(m_arm, m_cs, tol=1e-12)
    assert_parity_class_a(m_arm, m_c, tol=1e-12)

    # All 200 individual split (theta_s, se_s) values match DoubleMLPLR to < 1e-10
    sp_arm = np.fromfile(sp_arm_p, dtype="<f8")
    sp_cs = np.fromfile(sp_cs_p, dtype="<f8")
    sp_py = np.fromfile(sp_py_p, dtype="<f8")
    assert sp_arm.shape == (200,)
    assert float(np.max(np.abs(sp_arm - sp_py) / np.maximum(1.0, np.abs(sp_py)))) < 1e-10
    assert float(np.max(np.abs(sp_arm - sp_cs) / np.maximum(1.0, np.abs(sp_cs)))) < 1e-12

    # Economic sanity check: canonical Chernozhukov et al. (2018) 401(k) eligibility ATE ~$9,000-$10,000
    assert 8500.0 < float(m_arm["theta_med"]) < 10000.0
    assert 1000.0 < float(m_arm["se_med_ccddhnr"]) < 1600.0
    assert float(m_arm["boot_crit_95"]) > 1.96


@pytest.mark.parametrize("l1_ratio", [1.0, 0.5, 0.0])
def test_unaligned_dims_elastic_net_ridge_and_large_shift_parity(tmp_path: pathlib.Path, l1_ratio: float) -> None:
    """Verify non-multiple-of-4 N/P/B, odd G/S, Elastic-Net/Ridge, and +1e5 shift stability."""
    rng = np.random.default_rng(12345 + int(l1_ratio * 100))
    n_obs, p_dim, k_folds, s_splits, b_boot = 203, 7, 3, 7, 101
    x_raw = rng.normal(size=(n_obs, p_dim)) + 1.0e4  # large mean shift tests centering stability
    beta_y = np.array([1.5, -0.8, 0.4, 0.0, 0.0, 0.6, 0.0])
    beta_d = np.array([0.7, 0.0, -0.5, 0.3, 0.0, 0.0, 0.2])
    true_theta = 2.75
    d = (x_raw - 1.0e4) @ beta_d + rng.normal(scale=0.6, size=n_obs) + 500.0
    y = true_theta * d + (x_raw - 1.0e4) @ beta_y + rng.normal(scale=0.8, size=n_obs) - 2500.0

    folds = np.empty((s_splits, n_obs), dtype=np.uint8)
    for s in range(s_splits):
        perm = rng.permutation(n_obs)
        f = np.empty(n_obs, dtype=np.uint8)
        for pos, idx in enumerate(perm):
            f[idx] = pos % k_folds
        folds[s] = f

    lam_y = np.array([0.25, 0.10, 0.04], dtype=np.float64)
    lam_d = np.array([0.15, 0.06, 0.02], dtype=np.float64)
    bin_path = tmp_path / f"syn_{l1_ratio:.1f}.bin"
    pack_dml1(
        bin_path,
        y=y,
        d=d,
        x_mat=x_raw,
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

    m_arm = run_native(ARM64_BIN, bin_path)
    m_cs = run_native(C_SIMD_BIN, bin_path)
    m_c = run_native(C_SCALAR_BIN, bin_path)
    m_py = run_python_oracle(bin_path)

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

    # 6. NaN in X -> exit 2
    x_nan = x_mat.copy()
    x_nan[3, 2] = float("nan")
    p_nan = make_case("x_nan", x_mat=x_nan)
    assert subprocess.run([str(binary), str(p_nan)], capture_output=True, check=False).returncode == 2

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

    # 10. NaN tolerance -> exit 2
    p_nantol = make_case("nan_tol", tol=float("nan"))
    assert subprocess.run([str(binary), str(p_nantol)], capture_output=True, check=False).returncode == 2

    # 11. Singular treatment (constant D => dt == 0 => den == 0) -> explicit exit 6
    p_sing = make_case("singular_d", d=np.ones(n_obs))
    assert subprocess.run([str(binary), str(p_sing)], capture_output=True, check=False).returncode == 6

    # 12. Forced non-convergence (max_iter = 1, ultra-tight tol) -> explicit exit 7
    p_nc = make_case("nonconv", max_iter=1, tol=1e-15, lam_y=np.array([1e-6]), lam_d=np.array([1e-6]))
    assert subprocess.run([str(binary), str(p_nc)], capture_output=True, check=False).returncode == 7
