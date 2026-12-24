#!/usr/bin/env python3
"""Independent Python reference oracle for `dml-silicon` using `DoubleML` + `scikit-learn`.

Reads a `DML1` binary tensor and runs:
  1. Phase 1 (Split 0): K-fold cross-fitted Lasso / Elastic-Net / Ridge along the G-point
     regularization sensitivity path + Robinson PLR orthogonal score + simultaneous
     multiplier bootstrap (B Rademacher draws via SplitMix64).
  2. Phase 2 (S repeated sample-splits): Official `DoubleMLPLR(n_folds=K, n_rep=S)` at `main_g`
     (with direct closed-form Ridge fallback when `l1_ratio == 0.0`), reporting both
     Chernozhukov et al. (2018) Definition 3.3 Eq. (3.14) `se_med_ccddhnr` and `DoubleML` `se_med_dml`.
"""

from __future__ import annotations

import math
import pathlib
import struct
import sys
import time

import numpy as np
from doubleml import DoubleMLData, DoubleMLPLR
from sklearn.linear_model import ElasticNet, Lasso

DML1_MAGIC = int.from_bytes(b"DML1\x00\x00\x00\x00", "little")
MASK64 = (1 << 64) - 1


def load_dml1(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < 96:
        raise SystemExit(2)
    magic, n_obs, p_dim, k_folds, g_len, s_splits, b_boot, max_iter, main_g, boot_seed, l1_ratio, tol = struct.unpack(
        "<10Q2d", raw[:96]
    )
    if (
        magic != DML1_MAGIC
        or n_obs < 2
        or n_obs > 1_000_000
        or p_dim < 1
        or p_dim > 4096
        or k_folds < 2
        or k_folds > 64
        or n_obs < k_folds
        or g_len < 1
        or g_len > 128
        or s_splits < 1
        or s_splits > 500
        or b_boot < 1
        or b_boot > 100_000
        or max_iter < 1
        or max_iter > 1_000_000
        or main_g >= g_len
        or not math.isfinite(l1_ratio)
        or l1_ratio < 0.0
        or l1_ratio > 1.0
        or not math.isfinite(tol)
        or tol <= 0.0
    ):
        raise SystemExit(2)

    expected = 96 + 8 * n_obs + 8 * n_obs + 8 * n_obs * p_dim + 8 * g_len + 8 * g_len + s_splits * n_obs
    if len(raw) != expected:
        raise SystemExit(2)

    off = 96
    y = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=off).copy()
    off += 8 * n_obs
    d = np.frombuffer(raw, dtype="<f8", count=n_obs, offset=off).copy()
    off += 8 * n_obs
    x_mat = np.frombuffer(raw, dtype="<f8", count=n_obs * p_dim, offset=off).reshape(n_obs, p_dim).copy()
    off += 8 * n_obs * p_dim
    lam_y = np.frombuffer(raw, dtype="<f8", count=g_len, offset=off).copy()
    off += 8 * g_len
    lam_d = np.frombuffer(raw, dtype="<f8", count=g_len, offset=off).copy()
    off += 8 * g_len
    folds = np.frombuffer(raw, dtype=np.uint8, count=s_splits * n_obs, offset=off).reshape(s_splits, n_obs).copy()

    if (
        not np.all(np.isfinite(y))
        or not np.all(np.isfinite(d))
        or not np.all(np.isfinite(x_mat))
        or not np.all(np.isfinite(lam_y))
        or not np.all(np.isfinite(lam_d))
        or np.any(lam_y < 0.0)
        or np.any(lam_d < 0.0)
    ):
        raise SystemExit(2)

    if np.any(folds >= k_folds):
        raise SystemExit(2)
    for s in range(s_splits):
        cnt = np.bincount(folds[s], minlength=k_folds)
        if np.any(cnt == 0) or np.any(cnt >= n_obs):
            raise SystemExit(2)

    return {
        "n": n_obs,
        "p": p_dim,
        "k": k_folds,
        "g": g_len,
        "s": s_splits,
        "b": b_boot,
        "max_iter": max_iter,
        "main_g": main_g,
        "boot_seed": boot_seed,
        "l1_ratio": l1_ratio,
        "tol": tol,
        "y": y,
        "d": d,
        "X": x_mat,
        "lam_y": lam_y,
        "lam_d": lam_d,
        "folds": folds,
    }


def make_learner(alpha: float, l1_ratio: float, max_iter: int) -> Lasso | ElasticNet:
    # Tight duality tolerance to match FP64 global optimum (< 1e-12 relative)
    if l1_ratio == 1.0:
        return Lasso(alpha=alpha, tol=1e-13, max_iter=max_iter, precompute=True)
    return ElasticNet(alpha=alpha, l1_ratio=l1_ratio, tol=1e-13, max_iter=max_iter, precompute=True)


def fit_predict_fold_ridge(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, lam: float) -> np.ndarray:
    ntr = x_tr.shape[0]
    xm = x_tr.mean(axis=0)
    ym = float(y_tr.mean())
    xc = x_tr - xm
    gram = (xc.T @ xc) / ntr
    rhs = (xc.T @ (y_tr - ym)) / ntr
    gram_reg = gram + lam * np.eye(x_tr.shape[1], dtype=np.float64)
    beta = np.linalg.solve(gram_reg, rhs)
    return ym + (x_va - xm) @ beta


def splitmix64_rademacher_matrix(seed: int, b_boot: int, n_obs: int) -> np.ndarray:
    """Generate exact bit-identical (B, N) Rademacher {-1.0, +1.0} matrix via SplitMix64."""
    n_words = (n_obs + 63) // 64
    # Vectorized uint64 SplitMix64 matching sequential 64-bit state progression across draws & words
    total_words = b_boot * n_words
    idx = np.arange(1, total_words + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + idx * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    # Unpack 64 bits LSB-first per word
    raw_bytes = z.view(np.uint8).reshape(b_boot, n_words * 8)
    bits = np.unpackbits(raw_bytes, axis=1, bitorder="little")[:, :n_obs]
    return np.where(bits == 1, 1.0, -1.0).astype(np.float64)


def plr_score(y: np.ndarray, d: np.ndarray, l_hat: np.ndarray, m_hat: np.ndarray) -> tuple[float, float, np.ndarray]:
    yt = y - l_hat
    dt = d - m_hat
    den = float(np.dot(dt, dt))
    num = float(np.dot(dt, yt))
    sse_y = float(np.dot(yt, yt))
    if not (math.isfinite(den) and den > 1e-14 and math.isfinite(num) and math.isfinite(sse_y)):
        raise SystemExit(6)
    theta = num / den
    if not math.isfinite(theta):
        raise SystemExit(6)
    psi = (yt - theta * dt) * dt
    s_psi2 = float(np.dot(psi, psi))
    if not math.isfinite(s_psi2) or s_psi2 < 0.0:
        raise SystemExit(6)
    se = math.sqrt(s_psi2) / den if s_psi2 > 0.0 else 0.0
    if not math.isfinite(se):
        raise SystemExit(6)
    return theta, se, psi


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(1)
    inp = load_dml1(pathlib.Path(sys.argv[1]))
    out_splits = pathlib.Path(sys.argv[2]) if len(sys.argv) >= 3 else None

    n_obs = inp["n"]
    p_dim = inp["p"]
    k_folds = inp["k"]
    g_len = inp["g"]
    s_splits = inp["s"]
    b_boot = inp["b"]
    max_iter = inp["max_iter"]
    main_g = inp["main_g"]
    boot_seed = inp["boot_seed"]
    l1_ratio = inp["l1_ratio"]
    y = inp["y"]
    d = inp["d"]
    x_mat = inp["X"]
    lam_y = inp["lam_y"]
    lam_d = inp["lam_d"]
    folds = inp["folds"]

    t0 = time.perf_counter()

    # ---- Phase 1 (Split 0): G-point Regularization Sensitivity Path + CV RMSE ----
    f0 = folds[0]
    grid_theta = np.empty(g_len, dtype=np.float64)
    grid_se = np.empty(g_len, dtype=np.float64)
    grid_rmse_y = np.empty(g_len, dtype=np.float64)
    grid_rmse_d = np.empty(g_len, dtype=np.float64)
    u_mat = np.empty((g_len, n_obs), dtype=np.float64)

    tr_masks = [f0 != k for k in range(k_folds)]
    va_masks = [f0 == k for k in range(k_folds)]

    for g in range(g_len):
        l_hat = np.empty(n_obs, dtype=np.float64)
        m_hat = np.empty(n_obs, dtype=np.float64)
        for k in range(k_folds):
            tr, va = tr_masks[k], va_masks[k]
            if l1_ratio == 0.0:
                l_hat[va] = fit_predict_fold_ridge(x_mat[tr], y[tr], x_mat[va], float(lam_y[g]))
                m_hat[va] = fit_predict_fold_ridge(x_mat[tr], d[tr], x_mat[va], float(lam_d[g]))
            else:
                my = make_learner(float(lam_y[g]), l1_ratio, max_iter).fit(x_mat[tr], y[tr])
                md = make_learner(float(lam_d[g]), l1_ratio, max_iter).fit(x_mat[tr], d[tr])
                l_hat[va] = my.predict(x_mat[va])
                m_hat[va] = md.predict(x_mat[va])

        yt = y - l_hat
        dt = d - m_hat
        grid_rmse_y[g] = math.sqrt(float(np.mean(yt * yt)))
        grid_rmse_d[g] = math.sqrt(float(np.mean(dt * dt)))
        th, se, psi = plr_score(y, d, l_hat, m_hat)
        grid_theta[g] = th
        grid_se[g] = se
        norm_psi = math.sqrt(float(np.dot(psi, psi)))
        if not math.isfinite(norm_psi) or norm_psi <= 0.0:
            raise SystemExit(6)
        u_mat[g] = psi / norm_psi

    cv_best_y = int(np.argmin(grid_rmse_y))
    cv_best_d = int(np.argmin(grid_rmse_d))

    # ---- Phase 2 (Split 0): Simultaneous Multiplier Bootstrap across all G grid points ----
    xi_mat = splitmix64_rademacher_matrix(boot_seed, b_boot, n_obs)  # (B, N)
    t_star = u_mat @ xi_mat.T  # (G, B)
    m_boot = np.max(np.abs(t_star), axis=0)
    boot_crit_90 = float(np.quantile(m_boot, 0.90))
    boot_crit_95 = float(np.quantile(m_boot, 0.95))
    boot_crit_99 = float(np.quantile(m_boot, 0.99))

    # ---- Phase 3: S Repeated Sample-Splits via Official DoubleMLPLR (or Ridge when l1_ratio==0) ----
    all_smpls = [
        [(np.flatnonzero(folds[s] != k), np.flatnonzero(folds[s] == k)) for k in range(k_folds)]
        for s in range(s_splits)
    ]
    if l1_ratio > 0.0:
        dml_data = DoubleMLData.from_arrays(x_mat, y, d)
        plr = DoubleMLPLR(
            dml_data,
            ml_l=make_learner(float(lam_y[main_g]), l1_ratio, max_iter),
            ml_m=make_learner(float(lam_d[main_g]), l1_ratio, max_iter),
            n_folds=k_folds,
            n_rep=s_splits,
            draw_sample_splitting=False,
            score="partialling out",
        )
        plr.set_sample_splitting(all_smpls)
        plr.fit()
        thetas = np.asarray(plr.all_coef[0, :], dtype=np.float64)
        ses = np.asarray(plr.all_se[0, :], dtype=np.float64)
        theta_med = float(plr.coef[0])
        se_med_dml = float(plr.se[0])
    else:
        thetas = np.empty(s_splits, dtype=np.float64)
        ses = np.empty(s_splits, dtype=np.float64)
        for s in range(s_splits):
            l_hat = np.empty(n_obs, dtype=np.float64)
            m_hat = np.empty(n_obs, dtype=np.float64)
            for tr, va in all_smpls[s]:
                l_hat[va] = fit_predict_fold_ridge(x_mat[tr], y[tr], x_mat[va], float(lam_y[main_g]))
                m_hat[va] = fit_predict_fold_ridge(x_mat[tr], d[tr], x_mat[va], float(lam_d[main_g]))
            th, se, _ = plr_score(y, d, l_hat, m_hat)
            thetas[s] = th
            ses[s] = se
        theta_med = float(np.median(thetas))
        se_med_dml = float((np.median(thetas + 1.96 * ses) - theta_med) / 1.96)

    se_med_ccddhnr = float(math.sqrt(float(np.median(ses * ses + (thetas - theta_med) ** 2))))
    theta_mean = float(np.mean(thetas))
    theta_min = float(np.min(thetas))
    theta_max = float(np.max(thetas))
    theta_q25 = float(np.quantile(thetas, 0.25))
    theta_q75 = float(np.quantile(thetas, 0.75))

    compute_ms = (time.perf_counter() - t0) * 1000.0

    if out_splits is not None:
        buf = np.concatenate([thetas, ses]).astype("<f8")
        out_splits.write_bytes(buf.tobytes())

    lines = [
        f"n={n_obs}",
        f"p={p_dim}",
        f"k={k_folds}",
        f"g={g_len}",
        f"s={s_splits}",
        f"b={b_boot}",
        f"main_g={main_g}",
        f"cv_best_y={cv_best_y}",
        f"cv_best_d={cv_best_d}",
    ]
    for g in range(g_len):
        lines.append(f"grid_theta_{g}={grid_theta[g]:.16e}")
        lines.append(f"grid_se_{g}={grid_se[g]:.16e}")
        lines.append(f"grid_rmse_y_{g}={grid_rmse_y[g]:.16e}")
        lines.append(f"grid_rmse_d_{g}={grid_rmse_d[g]:.16e}")
    lines.extend(
        [
            f"split0_theta={grid_theta[main_g]:.16e}",
            f"split0_se={grid_se[main_g]:.16e}",
            f"boot_crit_90={boot_crit_90:.16e}",
            f"boot_crit_95={boot_crit_95:.16e}",
            f"boot_crit_99={boot_crit_99:.16e}",
            f"theta_med={theta_med:.16e}",
            f"se_med_ccddhnr={se_med_ccddhnr:.16e}",
            f"se_med_dml={se_med_dml:.16e}",
            f"theta_mean={theta_mean:.16e}",
            f"theta_min={theta_min:.16e}",
            f"theta_max={theta_max:.16e}",
            f"theta_q25={theta_q25:.16e}",
            f"theta_q75={theta_q75:.16e}",
            "total_cd_iters=0",
            f"compute_ms={compute_ms:.16e}",
        ]
    )
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
