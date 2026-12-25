# dml-silicon

![dml-silicon header](assets/header.jpg)

**Chernozhukov et al. (2018) Double/Debiased Machine Learning — Partially Linear Regression (PLR) with Cross-Fitted Covariance-Update Active-Set Coordinate-Descent Lasso / Elastic-Net, Robinson Orthogonal Scores, Simultaneous Multiplier Bootstrap, and 100 Repeated Sample-Splits in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/dml_arm64` is a **33,142-byte** standalone macOS Apple Silicon executable emitted directly from pure Python stdlib into raw 32-bit little-endian AArch64 + NEON FP64 machine words — **zero C compiler, zero assembler, zero linker, zero imported symbols (`nm -u` empty), direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`**. (The Mach-O header carries the standard `/usr/lib/libSystem.B.dylib` load command required by macOS `dyld`, while every runtime allocation, file I/O, and stdout write executes directly via kernel `svc #0x80` traps.)

On the canonical **SIPP 1991 401(k) eligibility dataset** (`VC2015/DMLonGitHub/sipp1991.dta`, `N = 9,915` households, `P = 64` orthogonalized polynomial + piecewise-linear spline + interaction features, `K = 5` cross-fitting folds), `dist/dml_arm64` executes the full pipeline — a warm-started `G = 9` regularization sensitivity path, `B = 2,000` simultaneous Rademacher multiplier bootstrap draws across all 9 penalties, and `S = 100` repeated 5-fold sample splits (`1,080` total Lasso fits) — in **664.52 ms** compute-only on Apple M5 Max (**2.40× faster** than portable `clang -O3 -mcpu=native` C [auto-vectorized, no `<arm_neon.h>`], **5.01× faster** compute / **6.47× faster** wall-clock than single-thread Python `DoubleML` + `scikit-learn` [cold-start, `1,090` fits, `tol=1e-13`], and **1.9% slower** than a matched 2×4 `<arm_neon.h>` NEON-intrinsics C baseline at **651.94 ms**, or `0.993×` in an 11-round alternating 2-way check) with **Parity Class A** (`worst scalar error = 1.22e-11`, `max error across all 200 individual split (theta_s, se_s) = 6.34e-12` vs `DoubleMLPLR`, `2.80e-14` vs 2×4 NEON-C, and `9.75e-14` vs Portable C).

![dml-silicon Benchmark](assets/dml_benchmark.png)

---

## Empirical Results: 401(k) Eligibility Effect on Net Financial Assets (SIPP 1991)

Using the canonical Chernozhukov & Hansen (2004) / Chernozhukov et al. (2018) SIPP 1991 401(k) dataset (`N = 9,915`, outcome `net_tfa`, treatment `e401`, base covariates `age`, `inc`, `educ`, `fsize`, `marr`, `twoearn`, `db`, `pira`, `hown` expanded into a full-rank `P = 64` orthogonalized cubic-polynomial + piecewise-linear spline + pairwise-interaction dictionary with `cond(X) = 20.87`). Under **conditional exogeneity (unconfoundedness) of 401(k) eligibility `e401` given `X`**, the Partially Linear Regression (PLR) coefficient $\theta_0$ identifies a **conditional-variance-weighted average treatment effect** (which coincides with the unconditional ATE under homogeneous treatment effects, or more generally weights conditional effects by $\operatorname{Var}(D \mid X)$). Covariate standardization, polynomial/spline orthogonalization, and interior quantile knot placement are computed once on the full sample of `X` only (without using `Y` or `D`) prior to cross-fitting.

### 100 Repeated 5-Fold Sample-Splits (`S = 100`, Shared Grid Point `g = 6`: $\lambda_y = 140$, $\lambda_d = 0.0014$)

On Split 0, 5-fold cross-validated RMSE reaches its minimum at **`g = 3`** for outcome $Y$ ($\lambda_y = 550$, `CV RMSE = 52,761.0`, split-0 $\hat{\theta}_3 = +\$9,213.30$) and at **`g = 7`** for treatment $D$ ($\lambda_d = 0.0009$, `CV RMSE = 0.44254`, split-0 $\hat{\theta}_7 = +\$9,669.13$). To evaluate a single common grid index across all `S = 100` repeated splits (bracketed between the $Y$ and $D$ CV minima), `main_g = 6` ($\lambda_y = 140$, $\lambda_d = 0.0014$, split-0 $\hat{\theta}_6 = +\$9,592.02$) is used as the shared middle-grid regularization point.

| Estimator / Summary | Estimate (USD) | Notes |
| :--- | ---: | :--- |
| **Median-over-Splits PLR Effect (`theta_med`)** | **`+$9,168.70`** | Exact median across `S = 100` 5-fold splits (Chernozhukov et al. 2018 Definition 3.3) |
| **Chernozhukov et al. (2018) Eq. (3.14) SE (`se_med_ccddhnr`)** | **`$1,328.67`** | $\sqrt{\operatorname{median}_s(\widehat{\text{SE}}_s^2 + (\hat{\theta}_s - \tilde{\theta}^{\text{med}})^2)}$ (`z = 6.90`; Eq. 3.13 is mean aggregation) |
| **`DoubleML` Upper-Bound Median SE (`se_med_dml`)** | **`$1,310.71`** | $(\operatorname{median}_s(\hat{\theta}_s + 1.96\,\widehat{\text{SE}}_s) - \tilde{\theta}^{\text{med}}) / 1.96$ (`z = 7.00`) |
| **Mean across 100 splits (`theta_mean`)** | `+$9,134.31` | Split dispersion: IQR `$8,991.90`–`$9,367.16` (`min $8,065.76`, `max $9,771.21`) |
| **Single Split 0 at `g = 6` (`split0_theta`, `split0_se`)** | `+$9,592.02` (`$1,330.55`) | Illustrates `+$423` single-split sampling variability vs 100-split median (cf. `+$9,213.30` at $Y$ CV min `g = 3`) |
| **Simultaneous Multiplier Bootstrap Critical Values (`B = 2,000`, `G = 9`)** | `c_90 = 1.7675`, **`c_95 = 2.0679`**, `c_99 = 2.6472` | Uniform 95% confidence band across the entire 9-penalty path excludes zero everywhere |

### Split-0 Warm-Started Regularization Sensitivity Path (`G = 9` Penalties, 5-Fold Cross-Fitted)

| Grid `g` | Outcome $\lambda_y$ | Treatment $\lambda_d$ | PLR $\hat{\theta}_g$ (USD) | Orthogonal $\widehat{\text{SE}}_g$ | Uniform 95% Band ($\pm 2.068\cdot\text{SE}$) | CV RMSE ($Y$) | CV RMSE ($D$) |
| :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `0` | `2500.0` | `0.0250` | `+$8,852.99` | `$1,297.65` | `[$6,169.6, $11,536.4]` | `53,762.6` | `0.44674` |
| `1` | `1500.0` | `0.0150` | `+$8,871.83` | `$1,297.76` | `[$6,188.2, $11,555.5]` | `53,158.1` | `0.44450` |
| `2` | `900.0` | `0.0090` | `+$9,021.18` | `$1,302.22` | `[$6,328.3, $11,714.1]` | `52,845.3` | `0.44328` |
| `3` *(Y CV min)* | `550.0` | `0.0055` | `+$9,213.30` | `$1,313.43` | `[$6,497.2, $11,929.4]` | **`52,761.0`** | `0.44283` |
| `4` | `350.0` | `0.0035` | `+$9,364.51` | `$1,318.80` | `[$6,637.3, $12,091.7]` | `52,761.9` | `0.44272` |
| `5` | `220.0` | `0.0022` | `+$9,483.59` | `$1,322.76` | `[$6,748.2, $12,218.9]` | `52,827.3` | `0.44265` |
| **`6`** *(100-split grid)* | **`140.0`** | **`0.0014`** | **`+$9,592.02`** | **`$1,330.55`** | **`[$6,840.6, $12,343.5]`** | `52,893.8` | `0.44256` |
| `7` *(D CV min)* | `90.0` | `0.0009` | `+$9,669.13` | `$1,337.97` | `[$6,902.3, $12,435.9]` | `52,945.3` | **`0.44254`** |
| `8` | `60.0` | `0.0006` | `+$9,701.95` | `$1,342.91` | `[$6,924.9, $12,479.0]` | `52,978.5` | `0.44261` |

Across a **41.7×** sweep in regularization penalties, Neyman orthogonality keeps the PLR point estimate tightly clustered around `+$8.85k–$9.70k`, and the simultaneous 95% multiplier bootstrap band remains strictly above `+$6,169` (minimum `+$6,169.6` at `g = 0`) at every penalty.

---

## Verified Interleaved Benchmarks & Parity Class A (`Apple M5 Max`, macOS arm64)

All four engines consume the identical `DML1` binary tensor (`data/dml_401k.bin`, `6,226,860` bytes) with exported deterministic fold assignments for all `S = 100` splits and fixed SplitMix64 bootstrap seed:
* **`dist/dml_arm64`**, **`dist/dml_c_simd`**, and **`dist/dml_c`** execute the exact same algorithm (`1,080` Lasso fits at `tol = 1e-12`): full-sample centering + single-pass fold-subtraction SYRK ($S_{XX}^{(k)} = X_{\text{val},k}^\top X_{\text{val},k}$) + warm-started active-set covariance-update coordinate-descent Lasso + sparse out-of-fold prediction + SplitMix64 Rademacher multiplier bootstrap GEMM + 100-split median aggregation (reusing Split-0 `main_g` rather than refitting it).
* **`baselines/python/dml_oracle.py`** is an **independent reference oracle** calling official **`DoubleML.DoubleMLPLR(n_folds=5, n_rep=100)`** + **`scikit-learn.linear_model.Lasso(precompute=True, tol=1e-13)`** + NumPy bootstrap matrix multiplication, with single-thread BLAS/OpenMP pinned (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`). Unlike the native engines, `DoubleMLPLR` + `scikit-learn` cold-starts every fit, performs **`1,090` total fits** (90 on Split-0 path + 1,000 across all 100 splits without reusing Split 0), uses tighter `tol = 1e-13`, and includes `DoubleMLData`/`DoubleMLPLR` setup inside its `compute_ms` timer — so the Python speedup reflects combined algorithmic (fold-subtraction Gram + warm-starting) and implementation gains rather than a pure kernel-for-kernel ratio.

All four engines are timed in an **interleaved round-robin schedule** (1 warmup round; 7 timed rounds for all native binaries, 5 timed rounds for Python) using Apple Silicon's fixed-frequency 24 MHz monotonic counter (`CNTVCT_EL0 / CNTFRQ_EL0` in ARM64 & C) and `time.perf_counter()` (Python), started strictly after file validation and workspace pre-allocation in the native engines.

### Interleaved Runtime Comparison (`Apple M5 Max`, Median of 7 Native / 5 Python Runs)

| Engine | Implementation / Stack | Compute-Only Median (Min–Max) | Ratio vs ARM64 | End-to-End Wall Median | Wall Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`dist/dml_c_simd`** | Matched 2×4 NEON-Intrinsics C (`clang -O3 -mcpu=native` + `<arm_neon.h>`) | **`651.94 ms`** (`648.43–696.17`) | `0.98×` | **`656.00 ms`** | `0.98×` |
| **`dist/dml_arm64`** | Raw ARM64 + 128-bit NEON (`33,142` B, 0 imported symbols) | **`664.52 ms`** (`652.09–668.42`) | **`1.00×`** | **`668.35 ms`** | **`1.00×`** |
| **`dist/dml_c`** | Portable C (`clang -O3 -mcpu=native`, auto-vectorized; `45` `fmla.2d`, no `<arm_neon.h>`) | `1,593.92 ms` (`1,572.97–1,614.63`) | **`2.40×`** | `1,597.79 ms` | **`2.39×`** |
| **`dml_oracle.py`** | Python 1-thread BLAS (`DoubleMLPLR` + `sklearn.Lasso`, cold-start, `1,090` fits, `tol=1e-13`) | `3,331.87 ms` (`3,292.38–3,389.38`) | **`5.01×`** | `4,321.93 ms` | **`6.47×`** |

**Honest Attribution:** Because `clang -O3 -mcpu=native` auto-vectorizes inner loops in portable C (`dist/dml_c` contains `191` `.2d` NEON ops including `45` `fmla.2d` instructions), the **`2.40×`** margin of `dist/dml_arm64` (`664.52 ms`) over `dist/dml_c` (`1,593.92 ms`) measures the gain of explicit **2×4 register-tiled 8-accumulator NEON SYRK, 4-wide NEON covariance AXPY, and 2×4 NEON bootstrap GEMM** over compiler-auto-vectorized portable C loops (not over purely scalar code). When `clang -O3 -mcpu=native` (strict IEEE-754, zero `-ffast-math`) is given the **exact same `<arm_neon.h>` 2×4 microkernels** (`baselines/c/dml_c_simd.c`), the two native engines reach statistical parity (`651.94 ms` vs `664.52 ms`, **`0.981×`** / `1.9%` in the 4-engine suite; **`660.10 ms` vs `664.92 ms` = `0.993×`** in an 11-round alternating 2-way check). Against single-thread `DoubleML` + `scikit-learn` (`3,331.87 ms` compute / `4,321.93 ms` wall), `dist/dml_arm64` is **`5.01×` faster compute (`6.47×` faster wall-clock)**, combining fold-subtraction Gram caching, warm-starting, and native execution.

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Audit Field | Verified Value |
| :--- | :--- |
| **`arm64_ms`** | **`664.52 ms`** (4-engine 7-round median; `664.92 ms` 11-round alternating 2-way; pre-fix M5 Max `715.20 ms`, prior M5 `746.75 ms`) |
| **`fair_c_ms`** | **`651.94 ms`** (4-engine 7-round median; `660.10 ms` 11-round alternating 2-way; pre-fix M5 Max `660.96 ms`, prior M5 `695.63 ms`) |
| **`live_ratio`** | **`0.981×`** (4-engine `651.94 / 664.52 ms`, `+1.9%`; 11-round alternating 2-way **`0.993×`** at `660.10 / 664.92 ms`, `+0.7%`; pre-fix live `0.924×`, prior M5 `0.932×`) |
| **`asm_handicap_found`** | **`YES` (Case B — Fixed, 0-diff bit-exact FP64 output):** `CNTVCT_EL0` phase profiling isolated 4 assembly-side handicaps totaling ~49 ms: (1) `_boot_bit_loop` used a 50%-mispredicted `tbnz x0, #0` branch across `19.83M` SplitMix64 bits (`43.39 ms` vs Clang branchless NEON `2.85 ms`, **`+40.54 ms`**) — fixed with branchless IEEE-754 sign-bit XOR `0xBFF0000000000000 ^ (bits << 63)` 4-wide `stp`; (2) `_build_split_fold_stats` zeroed the entire ~508 MB `xtk` buffer (`4.41 ms` vs C-SIMD tail-only `[nk..nkp)` zeroing `0.81 ms`, **`+3.60 ms`**) — fixed to match C-SIMD tail/pad-row zeroing; (3) top-tested `cbz`+`sub; b` inside 80M-iter inner NEON loops (`_syrk_t_loop`, `_bfs_jt_loop`, `_bg_t_loop`) converted to bottom-tested `subs; b.ne`; (4) self-`eor.16b` zeroing (false RAW dep on Apple Silicon) replaced 1:1 with `movi.16b #0`. |
| **`c_ffast_math_check`** | **`CLEAN (strict IEEE-754)`:** `clang -O3 -mcpu=native -Wall -Wextra -lm` produces **0 instruction differences** vs `clang -O3 -mcpu=native -fno-fast-math` (`otool -tV` diff empty). |
| **`verdict`** | **`TIE / PARITY`** (`0.981×` 4-engine / `0.993×` 2-way alternating; reclassified from `<0.95×` `LLVM_WINS` after fixing assembly-side handicaps; residual ~1% edge in 911k-sweep CD loop is genuine LLVM scheduling; `scripts/verify.sh` 6/6 PASS). |

### Exact 17-Digit Parity Verification — **Parity Class A** (`< 1e-10` vs Python, `< 1e-12` vs C Enforced)

Error metric: hybrid error $\lvert a - b \rvert / \max(1.0, \lvert b \rvert)$ (relative error for $\lvert b \rvert \ge 1$, absolute error for $\lvert b \rvert < 1$), checked with NaN-propagating bounds across all 4 engines.

| Quantity | `dist/dml_arm64` | `dist/dml_c_simd` (NEON-C) | `dist/dml_c` (Portable C) | Python `DoubleML` + `sklearn` | Err vs Py |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `theta_med` | `9.168701924572053e+03` | `9.168701924572026e+03` | `9.168701924572004e+03` | `9.168701924565774e+03` | **`6.85e-13`** |
| `se_med_ccddhnr` | `1.328674641840505e+03` | `1.328674641840515e+03` | `1.328674641840610e+03` | `1.328674641841587e+03` | **`8.14e-13`** |
| `se_med_dml` | `1.310710581080599e+03` | `1.310710581080581e+03` | `1.310710581080613e+03` | `1.310710581096534e+03` | **`1.22e-11`** |
| `split0_theta` | `9.592017516728109e+03` | `9.592017516728092e+03` | `9.592017516728083e+03` | `9.592017516682034e+03` | **`4.80e-12`** |
| `split0_se` | `1.330551131724748e+03` | `1.330551131724737e+03` | `1.330551131724739e+03` | `1.330551131719161e+03` | **`4.20e-12`** |
| `boot_crit_90` | `1.767512019908981e+00` | `1.767512019908981e+00` | `1.767512019908988e+00` | `1.767512019906128e+00` | **`1.61e-12`** |
| `boot_crit_95` | `2.067913193362148e+00` | `2.067913193362135e+00` | `2.067913193362157e+00` | `2.067913193362875e+00` | **`3.52e-13`** |
| `boot_crit_99` | `2.647248191195001e+00` | `2.647248191195002e+00` | `2.647248191195009e+00` | `2.647248191199125e+00` | **`1.56e-12`** |
| `theta_q25 / theta_q75` | `8991.90474358 / 9367.15909914` | `8991.90474358 / 9367.15909914` | `8991.90474358 / 9367.15909914` | `8991.90474356 / 9367.15909914` | **`1.68e-12`** |
| **All 200 split `(θ_s, SE_s)`** | 200 FP64 values | vs NEON-C: `2.80e-14` | vs Portable C: `9.75e-14` | vs `DoubleMLPLR`: `6.34e-12` | **`6.34e-12`** |

Additional tests in `tests/test_parity.py` verify direct **Lasso / Elastic-Net / Ridge KKT optimality residuals** ($\max_{j \in \mathcal{A}} \lvert g_j + \lambda_1 \operatorname{sign}(\beta_j) \rvert < 10^{-9}$ and $\max_{j \notin \mathcal{A}} (\lvert g_j \rvert - \lambda_1) \le 10^{-9}$ on synthetic problems, plus relative KKT residual $< 10^{-11}$ across all 90 SIPP 1991 fits), Elastic-Net (`l1_ratio = 0.5`), pure Ridge (`l1_ratio = 0.0`), non-multiple-of-4 dimensions (`N = 203, P = 7, G = 3, S = 7, B = 101`), direct shifted-vs-unshifted `+1e4` covariate mean-shift invariance, and malformed/trailing-byte/`NaN`/`Inf`/rescaled-`+Inf`-denominator/zero-score-norm/OOB-fold/empty-fold/singular-treatment/strict-`max_iter=2` safety cases across all three native binaries.

---

## Raw Machine-Code Disassembly (`otool -tvj dist/dml_arm64`)

`dist/dml_arm64` totals **`33,142` bytes** (`4,096` B Mach-O header + `12,032` B `__text` [`3,008` raw ARM64 instructions] + `612` B `__const` rodata + `16,028` B 16 KiB page padding + `374` B inline SHA-256 `LC_CODE_SIGNATURE`), with **`76` 128-bit NEON `.2d` SIMD instructions** (`42` `fmla.2d`, `fadd.2d`, `faddp.2d`, `dup.2d`), `46` zero-dependency `movi.16b #0` initializers, `12` NaN-propagating `fmax` instructions (`0` `fmaxnm`), `0` undecodable words, and `0` unexpected `xzr`/`wzr` or `sp` references.

### Entry Prologue & Direct XNU Syscalls

| Address | Raw Hex Word | ARM64 Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100001000` | `aa0003f4` | `mov x20, x0` | Save `argc` (zero `mov x*, sp` in prologue) |
| `0x100001004` | `aa0103f5` | `mov x21, x1` | Save `argv` |
| `0x100001034` | `d28018b0` | `mov x16, #0xc5` | XNU `SYS_mmap` (197) for 16 KiB state page |
| `0x100001038` | `d4001001` | `svc #0x80` | Direct kernel trap (zero `libc` `malloc`) |
| `0x10000103c` | `54000083` | `b.lo 0x10000104c` | Carry-flag check (`b.cc` ok, else exit 3) |
| `0x100001b14` | `d53be040` | `mrs x0, CNTVCT_EL0` | Start 24 MHz Apple Silicon hardware timer |
| `0x100001fe0` | `ca00fd02` | `eor x2, x8, x0, lsl #63` | Branchless SplitMix64 Rademacher sign-bit unpack (`-1.0` / `+1.0`) |

### 2×4 Register-Tiled 8-Accumulator NEON Microkernel (`_syrk_neon_2x4` & `_boot_gemm_tile`, 32 FP64 FMAs/iter)

| Address | Raw Hex Word | ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100002b40` | `acc11444` | `ldp q4, q5, [x2], #0x20` | Stream 4× FP64 from transposed fold row `b+0` |
| `0x100002b44` | `acc11c66` | `ldp q6, q7, [x3], #0x20` | Stream 4× FP64 from transposed fold row `b+1` |
| `0x100002b48` | `acc14490` | `ldp q16, q17, [x4], #0x20` | Stream 4× FP64 from transposed fold row `b+2` |
| `0x100002b4c` | `acc14cb2` | `ldp q18, q19, [x5], #0x20` | Stream 4× FP64 from transposed fold row `b+3` |
| `0x100002b50` | `4e64cc08` | `fmla.2d v8, v0, v4` | `C[a+0, b+0] += X[a+0, t..t+1] * X[b+0, t..t+1]` |
| `0x100002b54` | `4e66cc09` | `fmla.2d v9, v0, v6` | `C[a+0, b+1] += X[a+0, t..t+1] * X[b+1, t..t+1]` |
| `0x100002b58` | `4e70cc0a` | `fmla.2d v10, v0, v16` | `C[a+0, b+2] += X[a+0, t..t+1] * X[b+2, t..t+1]` |
| `0x100002b5c` | `4e72cc0b` | `fmla.2d v11, v0, v18` | `C[a+0, b+3] += X[a+0, t..t+1] * X[b+3, t..t+1]` |
| `0x100002b8c` | `4e73cc6f` | `fmla.2d v15, v3, v19` | `C[a+1, b+3] += X[a+1, t+2..t+3] * X[b+3, t+2..t+3]` |
| `0x100002b98` | `7e70d900` | `faddp.2d d0, v8` | Horizontal pairwise FP64 lane reduction |

---

## Primary-Source Dataset & Provenance

* **Dataset:** SIPP 1991 401(k) Eligibility & Net Financial Assets (`sipp1991.dta`, `9,915` households, 14 variables), from Victor Chernozhukov's official [`VC2015/DMLonGitHub`](https://github.com/VC2015/DMLonGitHub) companion repository (same upstream `VC2015/DMLonGitHub` `sipp1991.dta` file fetched by `doubleml.datasets.fetch_401K`).
* **Source URL:** `https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta`
* **Exact Checksums (LF-pinned via `.gitattributes`, verified read-only via `scripts/prepare_data.py --verify` in Gate 1 against `data/manifest.json`):**
  * Upstream `sipp1991.dta` (`260,726` bytes): SHA-256 `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2`
  * `data/sipp1991_401k.csv` (`510,098` bytes): SHA-256 `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4`
  * `data/dml_401k.bin` (`6,226,860` bytes): SHA-256 `73c553da9a18f537b28da9742d3e744a9f0bdf8fc4588ee0cd1c87251d3974df`

### Academic Citations
1. Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). *Double/debiased machine learning for treatment and structural parameters*. **The Econometrics Journal**, 21(1), C1–C68.
2. Chernozhukov, V., & Hansen, C. (2004). *The effects of 401(k) participation on the wealth distribution: an instrumental quantile regression analysis*. **Review of Economics and Statistics**, 86(3), 735–751.
3. Poterba, J. M., Venti, S. F., & Wise, D. A. (1995). *Do 401(k) contributions crowd out other personal saving?* **Journal of Public Economics**, 58(1), 1–32.
4. Abadie, A. (2003). *Semiparametric instrumental variable estimation of treatment response models*. **Journal of Econometrics**, 113(2), 231–263.

---

## Quick Reproduction

```bash
# 1. Verify pinned manifest read-only (use --refresh to re-download & verify upstream .dta SHA-256)
uv run --with numpy --with pandas python3 scripts/prepare_data.py --verify

# 2. Build raw ARM64+NEON binary (zero compiler/libc) & both C baselines
python3 silicon/build_dml.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c.c -o dist/dml_c
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c_simd.c -o dist/dml_c_simd

# 3. Run directly on the SIPP 1991 401(k) dataset (17-digit FP64 output + CNTVCT_EL0 compute_ms)
./dist/dml_arm64 data/dml_401k.bin

# 4. Run full 6-gate local verification suite (manifest, build, ruff, hygiene, Parity Class A, visuals/README sync, cost guard)
./scripts/verify.sh

# 5. Re-run interleaved 4-engine benchmarks & regenerate figure
uv run --with numpy python3 scripts/benchmark.py
uv run --with numpy --with matplotlib python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations, Safety Guards & Honest Attribution

* **Learners, Identification & Estimands:** `dist/dml_arm64` implements **Partially Linear Regression (PLR)** Robinson orthogonal scores (`partialling out`) with cross-fitted **Lasso (`l1_ratio = 1.0`), Elastic-Net (`0 < l1_ratio < 1`), and Ridge (`l1_ratio = 0.0`)** linear nuisance learners over explicit nonlinear feature dictionaries (polynomials, splines, interactions). Causal identification of the 401(k) eligibility effect requires **conditional exogeneity (unconfoundedness) given `X`**; under heterogeneous treatment effects, the PLR estimand is a **conditional-variance-weighted average effect** rather than necessarily the unconditional ATE. Full-sample `X`-only covariate standardization, orthogonalization, and interior spline-knot placement are performed prior to cross-fitting. It does **not** implement tree-based (random forest / XGBoost / LightGBM), neural-network, or Interactive Regression Model (IRM) nonlinear propensity learners.
* **Single-Threaded Execution & Where Compiled/Vendor Libraries Win:** `dist/dml_arm64` runs single-threaded on Apple Silicon (OS-scheduled without explicit core-affinity pinning). When `clang -O3 -mcpu=native` compiles the exact same `<arm_neon.h>` 2×4 NEON microkernels (`baselines/c/dml_c_simd.c`, `651.94 ms`), the two engines run at statistical parity (`dist/dml_arm64` at `664.52 ms` is `1.9%` longer in the 4-engine suite and `0.7%` longer [`0.993×`] in an 11-round alternating 2-way benchmark), with LLVM retaining a tiny instruction-scheduling margin in the 911k-sweep coordinate-descent loop. Multi-core BLAS / Apple Accelerate AMX (not benchmarked here) would widen that margin for much larger $P$ or $N$.
* **Timing, Benchmark Fairness & Mach-O ABI Transparency:** Native compute timers read Apple Silicon's 24 MHz fixed-frequency `CNTVCT_EL0 / CNTFRQ_EL0` monotonic counter strictly after file validation and workspace allocation. The Python reference oracle pins single-thread BLAS/OpenMP (`=1`), cold-starts every fit (`1,090` fits vs `1,080` warm-started native fits), uses `tol = 1e-13` (vs `1e-12` natively), and includes `DoubleMLData`/`DoubleMLPLR` setup inside `compute_ms`. As required by macOS `dyld`, `dist/dml_arm64`'s Mach-O header declares `/usr/lib/libSystem.B.dylib`, while `nm -u dist/dml_arm64` confirms **zero imported symbols** and all runtime syscalls execute directly via `svc #0x80`.
* **Runtime Safety Guards:** All three native binaries enforce overflow-checked exact payload length (rejecting both truncated files and trailing bytes), finite `y`/`d`/`X`/`lambda`/`tol` validation, fold-index validation (`0 <= fold[s, i] < K` and `1 <= count[s, k] < N`), finite non-negative coordinate-descent denominators, strict `<= max_iter` total coordinate-descent sweep ceilings (`exit 7`), NaN-propagating `fmax` + ordered `b.mi` convergence, finite Robinson score numerators/denominators (`isfinite(den) && den > 1e-14`), explicit rejection (`exit 6`) of overflowed (`+Inf`) denominators or degenerate zero score norms (`0/0` undefined studentized bootstrap), and NaN/Inf-safe 17-digit printing. `dist/dml_arm64` allocates its workspace via carry-checked anonymous `SYS_mmap`; `dml_c.c` and `dml_c_simd.c` allocate workspaces via `calloc`/`malloc` with explicit NULL checks (`exit 3`).
* **Platform Specificity:** `dist/dml_arm64` targets macOS Apple Silicon (ARM64 Mach-O + XNU `svc #0x80`). Cross-platform reproduction is provided via `baselines/c/dml_c.c` (with POSIX `clock_gettime(CLOCK_MONOTONIC)` fallback) and `baselines/python/dml_oracle.py`.

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (dml-silicon):** **No — Rust / C (LLVM) with explicit NEON intrinsics matches raw ASM at parity (`0.98×` 4-engine / `0.993×` 2-way vs matched NEON-C / LLVM) with far better ergonomics.** After fixing four assembly-side handicaps discovered in the Dec 25, 2026 lower-tail parity audit (branchless SplitMix64 Rademacher bit unpacking, tail-only `xtk` zeroing, bottom-tested inner NEON loops, and `movi.16b #0` zeroing), raw ARM64+NEON (`664.52 ms`) and matched 2×4 NEON-C (`651.94 ms`) are a dead tie (`0.981×` 4-engine / `0.993×` 2-way), and both beat auto-vectorized portable C by `2.40×`. Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers equivalent performance, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Portable C (`-O3 -mcpu=native`, auto-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`Chernozhukov DML 100-split cross-fitted Lasso`) | **`664.52 ms`** (`1.00×`) | `651.94 ms` (**`0.98×`**, `0.993×` 2-way) | `1,593.92 ms` (`2.40×`) | 3,331.87 ms (`5.01×` vs DoubleML + sklearn (6.47× wall)) |
| **Binary Footprint & Imports** | **`33,142 B`**, `152` NEON/Q ops, **`0` libc/libm imports** | `51,048 B` (`clang`/LLVM; same backend as `rustc`) | `51,032 B` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

## License

MIT — see [LICENSE](LICENSE).
