# dml-silicon

![dml-silicon header](assets/header.jpg)

**Chernozhukov et al. (2018) Double/Debiased Machine Learning — Partially Linear Regression (PLR) with Cross-Fitted Covariance-Update Active-Set Coordinate-Descent Lasso / Elastic-Net, Robinson Orthogonal Scores, Simultaneous Multiplier Bootstrap, and 100 Repeated Sample-Splits in Raw ARM64 + 128-bit NEON Machine Code.**

`dist/dml_arm64` is a **16,630-byte** standalone macOS Apple Silicon executable emitted directly from pure Python stdlib into raw 32-bit little-endian AArch64 + NEON FP64 machine words — **zero C compiler, zero assembler, zero linker, zero imported symbols (`nm -u` empty), direct XNU `svc #0x80` syscalls, inline SHA-256 `LC_CODE_SIGNATURE`**. (The Mach-O header carries the standard `/usr/lib/libSystem.B.dylib` load command required by macOS `dyld`, while every runtime allocation, file I/O, and stdout write executes directly via kernel `svc #0x80` traps.)

On the canonical **SIPP 1991 401(k) eligibility dataset** (`VC2015/DMLonGitHub/sipp1991.dta`, `N = 9,915` households, `P = 64` orthogonalized polynomial + piecewise-linear spline + interaction features, `K = 5` cross-fitting folds), `dist/dml_arm64` executes the full pipeline — a warm-started `G = 9` regularization sensitivity path, `B = 2,000` simultaneous Rademacher multiplier bootstrap draws across all 9 penalties, and `S = 100` repeated 5-fold sample splits (`1,080` total Lasso fits) — in **721.75 ms** compute-only on Apple M5 (**2.26× faster** than scalar strict-IEEE `clang -O3 -mcpu=native`, **5.14× faster** compute / **6.64× faster** wall-clock than official Python `DoubleML` + `scikit-learn`, and within **10.4%** of a matched 2×4 `<arm_neon.h>` NEON-intrinsics C baseline at **646.75 ms**) with **Parity Class A** (`worst scalar rel = 1.22e-11`, `max rel across all 200 individual split (theta_s, se_s) = 6.34e-12` vs `DoubleMLPLR` and `2.80e-14` vs 2×4 NEON-C).

![dml-silicon Benchmark](assets/dml_benchmark.png)

---

## Empirical Results: 401(k) Eligibility Effect on Net Financial Assets (SIPP 1991)

Using the canonical Chernozhukov & Hansen (2004) / Chernozhukov et al. (2018) SIPP 1991 401(k) dataset (`N = 9,915`, outcome `net_tfa`, treatment `e401`, base covariates `age`, `inc`, `educ`, `fsize`, `marr`, `twoearn`, `db`, `pira`, `hown` expanded into a full-rank `P = 64` orthogonalized cubic-polynomial + piecewise-linear spline + pairwise-interaction dictionary with `cond(X) = 20.87`):

### 100 Repeated 5-Fold Sample-Splits (`S = 100`, Primary Penalty $\lambda_y = 140$, $\lambda_d = 0.0014$)

| Estimator / Summary | Estimate (USD) | Notes |
| :--- | ---: | :--- |
| **Median-over-Splits PLR ATE (`theta_med`)** | **`+$9,168.70`** | Exact median across `S = 100` 5-fold splits (Chernozhukov et al. 2018 Section 3.4) |
| **Chernozhukov et al. (2018) Eq. (3.13) SE (`se_med_ccddhnr`)** | **`$1,328.67`** | $\sqrt{\operatorname{median}_s(\widehat{\text{SE}}_s^2 + (\hat{\theta}_s - \tilde{\theta}^{\text{med}})^2)}$ (`z = 6.90`) |
| **`DoubleML` Upper-Bound Median SE (`se_med_dml`)** | **`$1,310.71`** | $(\operatorname{median}_s(\hat{\theta}_s + 1.96\,\widehat{\text{SE}}_s) - \tilde{\theta}^{\text{med}}) / 1.96$ (`z = 7.00`) |
| **Mean across 100 splits (`theta_mean`)** | `+$9,134.31` | Split dispersion: IQR `$8,991.90`–`$9,367.16` (`min $8,065.76`, `max $9,771.21`) |
| **Single Split 0 (`split0_theta`, `split0_se`)** | `+$9,592.02` (`$1,330.55`) | Illustrates `+$423` single-split sampling variability vs 100-split median |
| **Simultaneous Multiplier Bootstrap Critical Values (`B = 2,000`, `G = 9`)** | `c_90 = 1.7675`, **`c_95 = 2.0679`**, `c_99 = 2.6472` | Uniform 95% confidence band across the entire 9-penalty path excludes zero everywhere |

### Split-0 Warm-Started Regularization Sensitivity Path (`G = 9` Penalties, 5-Fold Cross-Fitted)

| Grid `g` | Outcome $\lambda_y$ | Treatment $\lambda_d$ | PLR $\hat{\theta}_g$ (USD) | Orthogonal $\widehat{\text{SE}}_g$ | Uniform 95% Band ($\pm 2.068\cdot\text{SE}$) | CV RMSE ($Y$) | CV RMSE ($D$) |
| :---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `0` | `2500.0` | `0.0250` | `+$8,852.99` | `$1,297.65` | `[$6,169.6, $11,536.4]` | `53,762.6` | `0.44674` |
| `1` | `1500.0` | `0.0150` | `+$8,871.83` | `$1,297.76` | `[$6,188.2, $11,555.5]` | `53,158.1` | `0.44450` |
| `2` | `900.0` | `0.0090` | `+$9,021.18` | `$1,302.22` | `[$6,328.3, $11,714.1]` | `52,845.3` | `0.44328` |
| `3` | `550.0` | `0.0055` | `+$9,213.30` | `$1,313.43` | `[$6,497.2, $11,929.4]` | **`52,761.0`** | `0.44283` |
| `4` | `350.0` | `0.0035` | `+$9,364.51` | `$1,318.80` | `[$6,637.3, $12,091.7]` | `52,761.9` | `0.44272` |
| `5` | `220.0` | `0.0022` | `+$9,483.59` | `$1,322.76` | `[$6,748.2, $12,218.9]` | `52,827.3` | `0.44265` |
| **`6`** | **`140.0`** | **`0.0014`** | **`+$9,592.02`** | **`$1,330.55`** | **`[$6,840.5, $12,343.5]`** | `52,893.8` | `0.44256` |
| `7` | `90.0` | `0.0009` | `+$9,669.13` | `$1,337.97` | `[$6,902.3, $12,435.9]` | `52,945.3` | **`0.44254`** |
| `8` | `60.0` | `0.0006` | `+$9,701.95` | `$1,342.91` | `[$6,924.9, $12,479.0]` | `52,978.5` | `0.44261` |

Across a **41.7×** sweep in regularization penalties, Neyman orthogonality keeps the causal estimate tightly clustered around `+$8.85k–$9.70k`, and the simultaneous 95% multiplier bootstrap band remains strictly above `+$6.17k` at every penalty.

---

## Verified Interleaved Benchmarks & Parity Class A (`Apple M5`, macOS arm64)

All four engines consume the identical `DML1` binary tensor (`data/dml_401k.bin`, `6,226,860` bytes) with exported deterministic fold assignments for all `S = 100` splits and fixed SplitMix64 bootstrap seed:
* **`dist/dml_arm64`**, **`dist/dml_c_simd`**, and **`dist/dml_c`** execute the exact same algorithm: full-sample centering + single-pass fold-subtraction SYRK ($S_{XX}^{(k)} = X_{\text{val},k}^\top X_{\text{val},k}$) + active-set covariance-update coordinate-descent Lasso + sparse out-of-fold prediction + SplitMix64 Rademacher multiplier bootstrap GEMM + 100-split median aggregation.
* **`baselines/python/dml_oracle.py`** is an **independent reference oracle** calling official **`DoubleML.DoubleMLPLR(n_folds=5, n_rep=100)`** + **`scikit-learn.linear_model.Lasso(precompute=True, tol=1e-13)`** + NumPy bootstrap matrix multiplication.

All four engines are timed in an **interleaved round-robin schedule** (1 warmup round; 7 timed rounds for all native binaries, 5 timed rounds for Python) using Apple Silicon's fixed-frequency 24 MHz monotonic counter (`CNTVCT_EL0 / CNTFRQ_EL0` in ARM64 & C) and `time.perf_counter()` (Python), started strictly after file validation and workspace pre-allocation.

### Interleaved Runtime Comparison (`Apple M5`, Median of 7 Native / 5 Python Runs)

| Engine | Implementation / Stack | Compute-Only Median (Min–Max) | Ratio vs ARM64 | End-to-End Wall Median | Wall Ratio |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`dist/dml_c_simd`** | Matched 2×4 NEON-Intrinsics C (`clang -O3 -mcpu=native` + `<arm_neon.h>`) | **`646.75 ms`** (`637.20–744.71`) | `0.90×` | **`650.24 ms`** | `0.90×` |
| **`dist/dml_arm64`** | Raw ARM64 + 128-bit NEON (`16,630` B, 0 imported symbols) | **`721.75 ms`** (`709.74–872.71`) | **`1.00×`** | **`725.45 ms`** | **`1.00×`** |
| **`dist/dml_c`** | Scalar Strict-IEEE C (`clang -O3 -mcpu=native`, no `<arm_neon.h>`) | `1,628.33 ms` (`1,601.20–1,804.30`) | **`2.26×`** | `1,632.01 ms` | **`2.25×`** |
| **`dml_oracle.py`** | Python (`DoubleMLPLR` + `scikit-learn.Lasso(precompute=True)`) | `3,709.61 ms` (`3,343.06–4,173.39`) | **`5.14×`** | `4,819.35 ms` | **`6.64×`** |

**Causal Attribution:** Comparing `dist/dml_arm64` (`721.75 ms`) against `dist/dml_c` (`1,628.33 ms`) isolates the speedup of **2×4 register-tiled 8-accumulator NEON SYRK, 4-wide NEON covariance AXPY, and 2×4 NEON bootstrap GEMM** over scalar strict-IEEE C (`2.26×`). When `clang -O3` is given the **exact same `<arm_neon.h>` 2×4 microkernels** (`baselines/c/dml_c_simd.c`), it runs in `646.75 ms` (`0.90×`), showing that our hand-emitted raw ARM64 machine code captures ~90% of LLVM's peak scheduled NEON throughput while running **5.14× faster compute (6.64× wall-clock)** than `DoubleML` + `scikit-learn`.

### Exact 17-Digit Parity Verification — **Parity Class A** (`rel < 1e-10` Enforced Across All Outputs)

| Quantity | `dist/dml_arm64` | `dist/dml_c_simd` (NEON-C) | `dist/dml_c` (Scalar C) | Python `DoubleML` + `sklearn` | Rel vs Py |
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
| **All 200 split `(θ_s, SE_s)`** | 200 FP64 values | vs NEON-C: `2.80e-14` | vs Scalar C: `7.85e-14` | vs `DoubleMLPLR`: `6.34e-12` | **`6.34e-12`** |

Additional tests in `tests/test_parity.py` verify Elastic-Net (`l1_ratio = 0.5`), pure Ridge (`l1_ratio = 0.0`), non-multiple-of-4 dimensions (`N = 203, P = 7, G = 3, S = 7, B = 101`), `+1e4` covariate mean-shift invariance, and 12 malformed/NaN/OOB-fold/empty-fold/singular-treatment/non-convergence safety cases across all three native binaries.

---

## Raw Machine-Code Disassembly (`otool -tvj dist/dml_arm64`)

`dist/dml_arm64` totals **`16,630` bytes** (`4,096` B Mach-O header + `11,600` B `__text` [`2,900` raw ARM64 instructions] + `620` B `__const` rodata + `68` B page padding + `246` B inline SHA-256 `LC_CODE_SIGNATURE`), with **`76` 128-bit NEON `.2d` SIMD instructions** (`fmla.2d`, `fadd.2d`, `faddp.2d`, `dup.2d`), `12` NaN-propagating `fmax` instructions (`0` `fmaxnm`), `0` undecodable words, and `0` `mov *, xzr/wzr`.

### Entry Prologue & Direct XNU Syscalls

| Address | Raw Hex Word | ARM64 Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100001000` | `aa0003f4` | `mov x20, x0` | Save `argc` (zero `mov x*, sp` in prologue) |
| `0x100001004` | `aa0103f5` | `mov x21, x1` | Save `argv` |
| `0x100001034` | `d28018b0` | `mov x16, #0xc5` | XNU `SYS_mmap` (197) for 16 KiB state page |
| `0x100001038` | `d4001001` | `svc #0x80` | Direct kernel trap (zero `libc` `malloc`) |
| `0x10000103c` | `54000083` | `b.lo 0x10000104c` | Carry-flag check (`b.cc` ok, else exit 3) |
| `0x100001b14` | `d53be040` | `mrs x0, CNTVCT_EL0` | Start 24 MHz Apple Silicon hardware timer |

### 2×4 Register-Tiled 8-Accumulator NEON Microkernel (`_syrk_neon_2x4` & `_boot_gemm_tile`, 32 FP64 FMAs/iter)

| Address | Raw Hex Word | ARM64+NEON Instruction | Role |
| :--- | :--- | :--- | :--- |
| `0x100002b08` | `acc11444` | `ldp q4, q5, [x2], #0x20` | Stream 4× FP64 from transposed fold row `b+0` |
| `0x100002b0c` | `acc11c66` | `ldp q6, q7, [x3], #0x20` | Stream 4× FP64 from transposed fold row `b+1` |
| `0x100002b10` | `acc14490` | `ldp q16, q17, [x4], #0x20` | Stream 4× FP64 from transposed fold row `b+2` |
| `0x100002b14` | `acc14cb2` | `ldp q18, q19, [x5], #0x20` | Stream 4× FP64 from transposed fold row `b+3` |
| `0x100002b18` | `4e64cc08` | `fmla.2d v8, v0, v4` | `C[a+0, b+0] += X[a+0, t..t+1] * X[b+0, t..t+1]` |
| `0x100002b1c` | `4e66cc09` | `fmla.2d v9, v0, v6` | `C[a+0, b+1] += X[a+0, t..t+1] * X[b+1, t..t+1]` |
| `0x100002b20` | `4e70cc0a` | `fmla.2d v10, v0, v16` | `C[a+0, b+2] += X[a+0, t..t+1] * X[b+2, t..t+1]` |
| `0x100002b24` | `4e72cc0b` | `fmla.2d v11, v0, v18` | `C[a+0, b+3] += X[a+0, t..t+1] * X[b+3, t..t+1]` |
| `0x100002b54` | `4e73cc6f` | `fmla.2d v15, v3, v19` | `C[a+1, b+3] += X[a+1, t+2..t+3] * X[b+3, t+2..t+3]` |
| `0x100002b60` | `7e70d900` | `faddp.2d d0, v8` | Horizontal pairwise FP64 lane reduction |

---

## Primary-Source Dataset & Provenance

* **Dataset:** SIPP 1991 401(k) Eligibility & Net Financial Assets (`sipp1991.dta`, `9,915` households, 14 variables), from Victor Chernozhukov's official [`VC2015/DMLonGitHub`](https://github.com/VC2015/DMLonGitHub) companion repository (exact same source URL fetched by `doubleml.datasets.fetch_401K`).
* **Source URL:** `https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta`
* **Exact Checksums (LF-pinned via `.gitattributes`, verified read-only in Gate 1 against `data/manifest.json`):**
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
# 1. Build raw ARM64+NEON binary (zero compiler/libc) & both C baselines
python3 silicon/build_dml.py
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c.c -o dist/dml_c
clang -O3 -mcpu=native -Wall -Wextra -lm baselines/c/dml_c_simd.c -o dist/dml_c_simd

# 2. Run directly on the SIPP 1991 401(k) dataset (17-digit FP64 output + CNTVCT_EL0 compute_ms)
./dist/dml_arm64 data/dml_401k.bin

# 3. Run full 6-gate local verification suite (manifest, build, ruff, hygiene, Parity Class A, visuals, cost guard)
./scripts/verify.sh

# 4. Re-run interleaved 4-engine benchmarks & regenerate figure
uv run --with numpy python3 scripts/benchmark.py
uv run --with numpy --with matplotlib python3 scripts/plot_benchmark.py
```

---

## Scope, Limitations, Safety Guards & Honest Attribution

* **Learners & Estimands Implemented:** `dist/dml_arm64` implements **Partially Linear Regression (PLR)** Robinson orthogonal scores (`partialling out`) with cross-fitted **Lasso (`l1_ratio = 1.0`), Elastic-Net (`0 < l1_ratio < 1`), and Ridge (`l1_ratio = 0.0`)** linear nuisance learners over explicit nonlinear feature dictionaries (polynomials, splines, interactions). It does **not** implement tree-based (random forest / XGBoost / LightGBM), neural-network, or Interactive Regression Model (IRM) nonlinear propensity learners.
* **Single-Threaded Execution & Where Compiled/Vendor Libraries Win:** `dist/dml_arm64` runs single-threaded on one Apple Silicon performance core. When `clang -O3` compiles the exact same `<arm_neon.h>` 2×4 NEON microkernels (`baselines/c/dml_c_simd.c`, `646.75 ms`), LLVM's global register allocation and instruction scheduling beat our raw Python-emitted binary (`721.75 ms`) by ~10.4%. Multi-core BLAS / Apple Accelerate AMX (not benchmarked here) would widen that margin for much larger $P$ or $N$.
* **Timing & Mach-O ABI Transparency:** Native compute timers read Apple Silicon's 24 MHz fixed-frequency `CNTVCT_EL0 / CNTFRQ_EL0` monotonic counter strictly after file validation and workspace allocation. As required by macOS `dyld`, the Mach-O header declares `/usr/lib/libSystem.B.dylib`, while `nm -u dist/dml_arm64` confirms **zero imported symbols** and all runtime syscalls execute directly via `svc #0x80`.
* **Runtime Safety Guards:** All three native binaries enforce overflow-checked full payload bounds, finite `y`/`d`/`X`/`lambda` validation, fold-index validation (`0 <= fold[s, i] < K` and `1 <= count[s, k] < N`), carry-checked anonymous `SYS_mmap`, NaN-propagating `fmax` + ordered `b.mi` convergence, explicit exit codes on singularity (`exit 6`) and non-convergence (`exit 7`), and NaN/Inf-safe 17-digit printing.
* **Platform Specificity:** `dist/dml_arm64` targets macOS Apple Silicon (ARM64 Mach-O + XNU `svc #0x80`). Cross-platform reproduction is provided via `baselines/c/dml_c.c` (with POSIX `clock_gettime(CLOCK_MONOTONIC)` fallback) and `baselines/python/dml_oracle.py`.

## License

MIT — see [LICENSE](LICENSE).
