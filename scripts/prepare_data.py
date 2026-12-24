#!/usr/bin/env python3
"""Download canonical 401(k) SIPP 1991 dataset and build `data/dml_401k.bin` + `data/manifest.json`.

Primary source:
  Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018).
  "Double/debiased machine learning for treatment and structural parameters."
  The Econometrics Journal, 21(1), C1-C68.
  Official replication file: https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta
  (same upstream VC2015/DMLonGitHub sipp1991.dta repository file used by `doubleml.datasets.fetch_401K`).

Usage:
  python3 scripts/prepare_data.py --verify   # Default: read-only verification against pinned manifest
  python3 scripts/prepare_data.py --refresh  # Explicitly download, verify upstream SHA-256, and rebuild
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import struct
import urllib.request

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DTA_URL = "https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta"
EXPECTED_UPSTREAM_DTA_SHA256 = "1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2"
CSV_PATH = DATA_DIR / "sipp1991_401k.csv"
BIN_PATH = DATA_DIR / "dml_401k.bin"
MANIFEST_PATH = DATA_DIR / "manifest.json"

DML1_MAGIC = int.from_bytes(b"DML1\x00\x00\x00\x00", "little")

# Canonical 9-point descending regularization sensitivity grid spanning split-0 CV minima
# (5-fold split-0 CV RMSE minima lie at g=3 [lam_y=550] for Y and g=7 [lam_d=0.0009] for D).
LAM_Y_GRID = np.array([2500.0, 1500.0, 900.0, 550.0, 350.0, 220.0, 140.0, 90.0, 60.0], dtype=np.float64)
LAM_D_GRID = np.array([0.025, 0.015, 0.009, 0.0055, 0.0035, 0.0022, 0.0014, 0.0009, 0.0006], dtype=np.float64)
MAIN_G = 6  # Shared middle-grid point evaluated across all S=100 splits (between Y CV min g=3 and D CV min g=7)
K_FOLDS = 5
S_SPLITS = 100
B_BOOT = 2000
MAX_ITER = 50000
BOOT_SEED = 0x20260401DEADBEEF
SPLIT_SEED = 20260401
L1_RATIO = 1.0
TOL = 1e-12


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_feature_dictionary(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """Construct the P=64 full-rank orthogonalized polynomial + spline + interaction dictionary.

    Note: Covariate standardization, polynomial/spline orthogonalization, and interior quantile
    knots are estimated on the full sample of X only (no Y or D labels used) prior to cross-fitting.
    """
    cont_cols = ["age", "inc", "educ", "fsize"]
    bin_cols = ["marr", "twoearn", "db", "pira", "hown"]

    z = {}
    for c in cont_cols:
        arr = df[c].to_numpy(dtype=np.float64)
        z[c] = (arr - arr.mean()) / arr.std()
    b = {c: df[c].to_numpy(dtype=np.float64) for c in bin_cols}

    feats: list[np.ndarray] = []
    names: list[str] = []

    # 1. 9 base covariates (9)
    for c in cont_cols:
        feats.append(z[c])
        names.append(c)
    for c in bin_cols:
        feats.append(b[c])
        names.append(c)

    # 2. Orthogonalized quadratic & cubic polynomials for 4 continuous vars (8 -> 17)
    ones = np.ones(len(df), dtype=np.float64)
    for c in cont_cols:
        v = z[c]
        a2 = np.column_stack([ones, v])
        v2 = v**2 - a2 @ np.linalg.lstsq(a2, v**2, rcond=None)[0]
        v2 /= v2.std()
        feats.append(v2)
        names.append(f"{c}_p2")

        a3 = np.column_stack([ones, v, v2])
        v3 = v**3 - a3 @ np.linalg.lstsq(a3, v**3, rcond=None)[0]
        v3 /= v3.std()
        feats.append(v3)
        names.append(f"{c}_p3")

    # 3. Orthogonalized piecewise-linear spline hinges at interior quantiles (9 -> 26)
    spline_spec = [
        ("age", [0.25, 0.50, 0.75]),
        ("inc", [0.25, 0.50, 0.75]),
        ("educ", [0.35, 0.75]),
        ("fsize", [0.60]),
    ]
    for c, qs in spline_spec:
        v = z[c]
        basis = np.column_stack([ones, v, v**2, v**3])
        for q in qs:
            h = np.maximum(0.0, v - float(np.quantile(v, q)))
            h = h - basis @ np.linalg.lstsq(basis, h, rcond=None)[0]
            h /= h.std()
            feats.append(h)
            names.append(f"{c}_sp{round(q * 100)}")

    # 4. Pairwise continuous x continuous interactions (6 -> 32)
    for i in range(len(cont_cols)):
        for j in range(i + 1, len(cont_cols)):
            c1, c2 = cont_cols[i], cont_cols[j]
            feats.append(z[c1] * z[c2])
            names.append(f"{c1}x{c2}")

    # 5. Pairwise continuous x binary interactions (20 -> 52)
    for c1 in cont_cols:
        for c2 in bin_cols:
            feats.append(z[c1] * b[c2])
            names.append(f"{c1}x{c2}")

    # 6. Non-collinear binary x binary interactions (skip marr*twoearn) (9 -> 61)
    for i in range(len(bin_cols)):
        for j in range(i + 1, len(bin_cols)):
            c1, c2 = bin_cols[i], bin_cols[j]
            if (c1, c2) == ("marr", "twoearn"):
                continue
            feats.append(b[c1] * b[c2])
            names.append(f"{c1}x{c2}")

    # 7. Orthogonalized income-squared x asset/pension binary indicators (3 -> 64)
    inc_p2 = feats[names.index("inc_p2")]
    for c2 in ("pira", "hown", "db"):
        feats.append(inc_p2 * b[c2])
        names.append(f"inc_p2x{c2}")

    x_mat = np.column_stack(feats).astype(np.float64)
    x_mat = (x_mat - x_mat.mean(axis=0)) / x_mat.std(axis=0)
    assert x_mat.shape == (len(df), 64), f"Expected (N, 64), got {x_mat.shape}"
    assert np.all(np.isfinite(x_mat)), "Non-finite feature detected"
    return np.ascontiguousarray(x_mat, dtype="<f8"), names


def pack_dml1(
    path: pathlib.Path,
    y: np.ndarray,
    d: np.ndarray,
    x_mat: np.ndarray,
    lam_y: np.ndarray,
    lam_d: np.ndarray,
    folds: np.ndarray,
    k_folds: int,
    main_g: int,
    b_boot: int,
    max_iter: int,
    boot_seed: int,
    l1_ratio: float,
    tol: float,
) -> None:
    """Serialize a DML1 little-endian binary tensor."""
    y_arr = np.ascontiguousarray(y, dtype="<f8")
    d_arr = np.ascontiguousarray(d, dtype="<f8")
    x_arr = np.ascontiguousarray(x_mat, dtype="<f8")
    ly_arr = np.ascontiguousarray(lam_y, dtype="<f8")
    ld_arr = np.ascontiguousarray(lam_d, dtype="<f8")
    f_arr = np.ascontiguousarray(folds, dtype=np.uint8)

    n_obs, p_dim = x_arr.shape
    g_len = len(ly_arr)
    s_splits = f_arr.shape[0]
    assert y_arr.shape == (n_obs,) and d_arr.shape == (n_obs,)
    assert ld_arr.shape == (g_len,) and f_arr.shape == (s_splits, n_obs)

    hdr = struct.pack(
        "<10Q2d",
        DML1_MAGIC,
        n_obs,
        p_dim,
        k_folds,
        g_len,
        s_splits,
        b_boot,
        max_iter,
        main_g,
        boot_seed,
        float(l1_ratio),
        float(tol),
    )
    assert len(hdr) == 96
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        fh.write(hdr)
        fh.write(y_arr.tobytes())
        fh.write(d_arr.tobytes())
        fh.write(x_arr.tobytes())
        fh.write(ly_arr.tobytes())
        fh.write(ld_arr.tobytes())
        fh.write(f_arr.tobytes())


def verify_manifest() -> None:
    """Read-only verification of committed CSV, BIN, and pinned upstream SHA-256 in manifest.json."""
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"Missing manifest: {MANIFEST_PATH}")
    meta = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if meta.get("upstream_dta_sha256") != EXPECTED_UPSTREAM_DTA_SHA256:
        raise SystemExit(
            f"Upstream .dta SHA-256 mismatch in manifest: {meta.get('upstream_dta_sha256')} != "
            f"{EXPECTED_UPSTREAM_DTA_SHA256}"
        )
    for rel, info in meta["files"].items():
        p = ROOT / rel
        if not p.exists():
            raise SystemExit(f"Missing file listed in manifest: {rel}")
        raw = p.read_bytes()
        if len(raw) != info["bytes"]:
            raise SystemExit(f"Size mismatch for {rel}: {len(raw)} != {info['bytes']}")
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != info["sha256"]:
            raise SystemExit(f"SHA-256 mismatch for {rel}: {got_sha} != {info['sha256']}")
    print(
        f"Verified manifest read-only ({len(meta['files'])} files, "
        f"upstream_dta_sha256={EXPECTED_UPSTREAM_DTA_SHA256[:16]}...)."
    )


def refresh_data() -> None:
    """Explicitly download upstream sipp1991.dta, verify pinned SHA-256, and rebuild CSV/BIN/manifest."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dta = DATA_DIR / "_sipp1991_tmp.dta"
    try:
        urllib.request.urlretrieve(RAW_DTA_URL, tmp_dta)
        raw_dta_sha = sha256_file(tmp_dta)
        if raw_dta_sha != EXPECTED_UPSTREAM_DTA_SHA256:
            raise SystemExit(
                f"Downloaded upstream sipp1991.dta SHA-256 {raw_dta_sha} does not match "
                f"pinned {EXPECTED_UPSTREAM_DTA_SHA256}; aborting refresh."
            )
        df = pd.read_stata(tmp_dta)
    finally:
        if tmp_dta.exists():
            tmp_dta.unlink()

    # Deterministic LF CSV export
    csv_text = df.to_csv(index=False, lineterminator="\n")
    CSV_PATH.write_bytes(csv_text.encode("utf-8"))

    assert len(df) == 9915, f"Expected 9915 rows in SIPP 1991, got {len(df)}"
    y = df["net_tfa"].to_numpy(dtype=np.float64)
    d = df["e401"].to_numpy(dtype=np.float64)
    x_mat, feat_names = build_feature_dictionary(df)
    cond_x = float(np.linalg.cond(x_mat))

    # Deterministic balanced K-fold assignment matrix across S=100 splits
    rng = np.random.default_rng(SPLIT_SEED)
    n_obs = len(df)
    folds = np.empty((S_SPLITS, n_obs), dtype=np.uint8)
    for s in range(S_SPLITS):
        perm = rng.permutation(n_obs)
        f = np.empty(n_obs, dtype=np.uint8)
        for idx_pos, obs_idx in enumerate(perm):
            f[obs_idx] = idx_pos % K_FOLDS
        folds[s] = f

    pack_dml1(
        BIN_PATH,
        y=y,
        d=d,
        x_mat=x_mat,
        lam_y=LAM_Y_GRID,
        lam_d=LAM_D_GRID,
        folds=folds,
        k_folds=K_FOLDS,
        main_g=MAIN_G,
        b_boot=B_BOOT,
        max_iter=MAX_ITER,
        boot_seed=BOOT_SEED,
        l1_ratio=L1_RATIO,
        tol=TOL,
    )

    manifest = {
        "dataset": "SIPP 1991 401(k) Eligibility & Net Financial Assets (sipp1991)",
        "data_provenance": "PRIMARY_PUBLIC_EMPIRICAL",
        "source_url": RAW_DTA_URL,
        "upstream_dta_sha256": raw_dta_sha,
        "preprocessing_note": (
            "Full-sample X-only covariate standardization, polynomial/spline orthogonalization, and "
            "interior quantile knot placement are computed once prior to cross-fitting (no Y or D labels used)."
        ),
        "main_g_note": (
            "g=6 (lambda_y=140, lambda_d=0.0014) is the shared middle-grid regularization point evaluated "
            "across all S=100 repeated splits; split-0 5-fold CV RMSE minima occur at g=3 (Y) and g=7 (D)."
        ),
        "dimensions": {
            "n_obs": n_obs,
            "p_features": int(x_mat.shape[1]),
            "k_folds": K_FOLDS,
            "g_grid": len(LAM_Y_GRID),
            "s_splits": S_SPLITS,
            "b_boot": B_BOOT,
            "main_g": MAIN_G,
            "l1_ratio": L1_RATIO,
            "tol": TOL,
            "cond_X": round(cond_x, 4),
        },
        "feature_names": feat_names,
        "lambda_y_grid": [float(v) for v in LAM_Y_GRID],
        "lambda_d_grid": [float(v) for v in LAM_D_GRID],
        "citations": [
            "Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. The Econometrics Journal, 21(1), C1-C68.",
            "Chernozhukov, V., & Hansen, C. (2004). The effects of 401(k) participation on the wealth distribution: an instrumental quantile regression analysis. Review of Economics and Statistics, 86(3), 735-751.",
            "Poterba, J. M., Venti, S. F., & Wise, D. A. (1995). Do 401(k) contributions crowd out other personal saving? Journal of Public Economics, 58(1), 1-32.",
            "Abadie, A. (2003). Semiparametric instrumental variable estimation of treatment response models. Journal of Econometrics, 113(2), 231-263.",
        ],
        "files": {
            "data/sipp1991_401k.csv": {
                "bytes": CSV_PATH.stat().st_size,
                "sha256": sha256_file(CSV_PATH),
            },
            "data/dml_401k.bin": {
                "bytes": BIN_PATH.stat().st_size,
                "sha256": sha256_file(BIN_PATH),
            },
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {CSV_PATH} ({CSV_PATH.stat().st_size:,} B, sha256={manifest['files']['data/sipp1991_401k.csv']['sha256'][:16]}...)")
    print(f"Wrote {BIN_PATH} ({BIN_PATH.stat().st_size:,} B, sha256={manifest['files']['data/dml_401k.bin']['sha256'][:16]}...)")
    print(f"Wrote {MANIFEST_PATH} (N={n_obs}, P={x_mat.shape[1]}, K={K_FOLDS}, G={len(LAM_Y_GRID)}, S={S_SPLITS}, B={B_BOOT}, cond(X)={cond_x:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or explicitly refresh SIPP 1991 401(k) DML1 artifacts.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Read-only checksum verification against manifest.json (default).")
    mode.add_argument("--refresh", action="store_true", help="Download upstream .dta, verify SHA-256, and rebuild artifacts.")
    args = parser.parse_args()
    if args.refresh:
        refresh_data()
    else:
        verify_manifest()


if __name__ == "__main__":
    main()
