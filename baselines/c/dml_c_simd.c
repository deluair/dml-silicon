/*
 * Matched 2x4 NEON-Intrinsics C Baseline for `dml-silicon` (`clang -O3 -mcpu=native -lm`).
 *
 * Uses the exact same 2x4 register-tiled 8-accumulator `<arm_neon.h>` FP64 microkernels
 * for fold Gram SYRK, 4-wide NEON CD covariance AXPY, sparse NEON out-of-fold prediction,
 * and 2x4 NEON simultaneous multiplier bootstrap GEMM as `dist/dml_arm64`.
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define DML1_MAGIC 0x00000000314C4D44ULL

static inline uint64_t read_ticks(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_freq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline int is_finite_f64(double v) {
    uint64_t u;
    memcpy(&u, &v, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline double nan_fmax(double a, double b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (a >= b) ? a : b;
}

static void heapsort_f64(double *arr, uint64_t n) {
    if (n < 2) return;
    for (uint64_t start = n / 2; start > 0; start--) {
        uint64_t root = start - 1;
        while (2 * root + 1 < n) {
            uint64_t child = 2 * root + 1;
            if (child + 1 < n && arr[child] < arr[child + 1]) child++;
            if (arr[root] < arr[child]) {
                double tmp = arr[root];
                arr[root] = arr[child];
                arr[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
    for (uint64_t end = n - 1; end > 0; end--) {
        double tmp = arr[end];
        arr[end] = arr[0];
        arr[0] = tmp;
        uint64_t root = 0;
        while (2 * root + 1 < end) {
            uint64_t child = 2 * root + 1;
            if (child + 1 < end && arr[child] < arr[child + 1]) child++;
            if (arr[root] < arr[child]) {
                double t2 = arr[root];
                arr[root] = arr[child];
                arr[child] = t2;
                root = child;
            } else {
                break;
            }
        }
    }
}

static double sorted_quantile(const double *sorted, uint64_t n, double q) {
    if (n == 1) return sorted[0];
    double pos = q * (double)(n - 1);
    uint64_t lo = (uint64_t)pos;
    if (lo >= n - 1) return sorted[n - 1];
    double frac = pos - (double)lo;
    return sorted[lo] + frac * (sorted[lo + 1] - sorted[lo]);
}

static inline void axpy_neon_4(double *dst, const double *src, double scale, uint64_t len_pad4) {
    float64x2_t vs = vdupq_n_f64(scale);
    for (uint64_t m = 0; m < len_pad4; m += 4) {
        float64x2_t d0 = vld1q_f64(dst + m);
        float64x2_t d1 = vld1q_f64(dst + m + 2);
        float64x2_t s0 = vld1q_f64(src + m);
        float64x2_t s1 = vld1q_f64(src + m + 2);
        d0 = vfmaq_f64(d0, vs, s0);
        d1 = vfmaq_f64(d1, vs, s1);
        vst1q_f64(dst + m, d0);
        vst1q_f64(dst + m + 2, d1);
    }
}

static uint64_t cd_lasso_cov_neon(
    const double *gram,
    const double *c_vec,
    double *beta,
    double *g_vec,
    uint8_t *active,
    uint64_t p,
    uint64_t p_pad,
    double lam,
    double l1_ratio,
    double tol,
    uint64_t max_iter,
    int warm_start
) {
    double l1 = lam * l1_ratio;
    double l2 = lam * (1.0 - l1_ratio);

    if (!warm_start) {
        memset(beta, 0, p_pad * sizeof(double));
        memset(g_vec, 0, p_pad * sizeof(double));
        memset(active, 0, p);
    } else {
        memset(g_vec, 0, p_pad * sizeof(double));
        for (uint64_t j = 0; j < p; j++) {
            double bj = beta[j];
            active[j] = (bj != 0.0) ? 1 : 0;
            if (bj != 0.0) {
                axpy_neon_4(g_vec, gram + j * p_pad, bj, p_pad);
            }
        }
    }

    uint64_t iters = 0;
    for (;;) {
        double max_rel = 0.0;
        for (uint64_t j = 0; j < p; j++) {
            const double *row = gram + j * p_pad;
            double g_jj = row[j];
            double denom = g_jj + l2;
            if (!is_finite_f64(denom) || !(denom >= 0.0)) exit(6);
            double old_b = beta[j];
            double rho = c_vec[j] - g_vec[j] + g_jj * old_b;
            double new_b = 0.0;
            if (denom > 0.0) {
                if (rho > l1) {
                    new_b = (rho - l1) / denom;
                } else if (rho < -l1) {
                    new_b = (rho + l1) / denom;
                }
            }
            double delta = new_b - old_b;
            if (delta != 0.0) {
                beta[j] = new_b;
                active[j] = (new_b != 0.0) ? 1 : 0;
                axpy_neon_4(g_vec, row, delta, p_pad);
                double scale = nan_fmax(1.0, fabs(new_b));
                double rel = fabs(delta) / scale;
                max_rel = nan_fmax(max_rel, rel);
            }
        }
        iters++;
        if (max_rel < tol) {
            return iters;
        }
        if (iters >= max_iter) {
            exit(7);
        }
        if (iters + 1 >= max_iter) {
            continue;
        }

        for (;;) {
            double act_rel = 0.0;
            for (uint64_t j = 0; j < p; j++) {
                if (!active[j]) continue;
                const double *row = gram + j * p_pad;
                double g_jj = row[j];
                double denom = g_jj + l2;
                if (!is_finite_f64(denom) || !(denom >= 0.0)) exit(6);
                double old_b = beta[j];
                double rho = c_vec[j] - g_vec[j] + g_jj * old_b;
                double new_b = 0.0;
                if (denom > 0.0) {
                    if (rho > l1) {
                        new_b = (rho - l1) / denom;
                    } else if (rho < -l1) {
                        new_b = (rho + l1) / denom;
                    }
                }
                double delta = new_b - old_b;
                if (delta != 0.0) {
                    beta[j] = new_b;
                    if (new_b == 0.0) active[j] = 0;
                    axpy_neon_4(g_vec, row, delta, p_pad);
                    double scale = nan_fmax(1.0, fabs(new_b));
                    double rel = fabs(delta) / scale;
                    act_rel = nan_fmax(act_rel, rel);
                }
            }
            iters++;
            if (iters >= max_iter) {
                exit(7);
            }
            if (act_rel < tol || iters + 1 >= max_iter) {
                break;
            }
        }
    }
}

/* 2x4 register-tiled 8-accumulator NEON SYRK microkernel matching `dist/dml_arm64` */
static void syrk_neon_2x4(const double *xt, uint64_t p_pad, uint64_t nk_pad, double *out_gram) {
    for (uint64_t a = 0; a < p_pad; a += 2) {
        const double *ra0 = xt + a * nk_pad;
        const double *ra1 = xt + (a + 1) * nk_pad;
        uint64_t b_start = (a / 4) * 4;
        for (uint64_t b = b_start; b < p_pad; b += 4) {
            const double *rb0 = xt + (b + 0) * nk_pad;
            const double *rb1 = xt + (b + 1) * nk_pad;
            const double *rb2 = xt + (b + 2) * nk_pad;
            const double *rb3 = xt + (b + 3) * nk_pad;
            float64x2_t c00 = vdupq_n_f64(0.0);
            float64x2_t c01 = vdupq_n_f64(0.0);
            float64x2_t c02 = vdupq_n_f64(0.0);
            float64x2_t c03 = vdupq_n_f64(0.0);
            float64x2_t c10 = vdupq_n_f64(0.0);
            float64x2_t c11 = vdupq_n_f64(0.0);
            float64x2_t c12 = vdupq_n_f64(0.0);
            float64x2_t c13 = vdupq_n_f64(0.0);

            for (uint64_t t = 0; t < nk_pad; t += 4) {
                float64x2_t a0_lo = vld1q_f64(ra0 + t);
                float64x2_t a0_hi = vld1q_f64(ra0 + t + 2);
                float64x2_t a1_lo = vld1q_f64(ra1 + t);
                float64x2_t a1_hi = vld1q_f64(ra1 + t + 2);

                float64x2_t b0_lo = vld1q_f64(rb0 + t);
                float64x2_t b0_hi = vld1q_f64(rb0 + t + 2);
                float64x2_t b1_lo = vld1q_f64(rb1 + t);
                float64x2_t b1_hi = vld1q_f64(rb1 + t + 2);
                float64x2_t b2_lo = vld1q_f64(rb2 + t);
                float64x2_t b2_hi = vld1q_f64(rb2 + t + 2);
                float64x2_t b3_lo = vld1q_f64(rb3 + t);
                float64x2_t b3_hi = vld1q_f64(rb3 + t + 2);

                c00 = vfmaq_f64(c00, a0_lo, b0_lo);
                c01 = vfmaq_f64(c01, a0_lo, b1_lo);
                c02 = vfmaq_f64(c02, a0_lo, b2_lo);
                c03 = vfmaq_f64(c03, a0_lo, b3_lo);
                c10 = vfmaq_f64(c10, a1_lo, b0_lo);
                c11 = vfmaq_f64(c11, a1_lo, b1_lo);
                c12 = vfmaq_f64(c12, a1_lo, b2_lo);
                c13 = vfmaq_f64(c13, a1_lo, b3_lo);

                c00 = vfmaq_f64(c00, a0_hi, b0_hi);
                c01 = vfmaq_f64(c01, a0_hi, b1_hi);
                c02 = vfmaq_f64(c02, a0_hi, b2_hi);
                c03 = vfmaq_f64(c03, a0_hi, b3_hi);
                c10 = vfmaq_f64(c10, a1_hi, b0_hi);
                c11 = vfmaq_f64(c11, a1_hi, b1_hi);
                c12 = vfmaq_f64(c12, a1_hi, b2_hi);
                c13 = vfmaq_f64(c13, a1_hi, b3_hi);
            }

            double s00 = vaddvq_f64(c00);
            double s01 = vaddvq_f64(c01);
            double s02 = vaddvq_f64(c02);
            double s03 = vaddvq_f64(c03);
            double s10 = vaddvq_f64(c10);
            double s11 = vaddvq_f64(c11);
            double s12 = vaddvq_f64(c12);
            double s13 = vaddvq_f64(c13);

            out_gram[a * p_pad + b + 0] = s00;
            out_gram[a * p_pad + b + 1] = s01;
            out_gram[a * p_pad + b + 2] = s02;
            out_gram[a * p_pad + b + 3] = s03;
            out_gram[(a + 1) * p_pad + b + 0] = s10;
            out_gram[(a + 1) * p_pad + b + 1] = s11;
            out_gram[(a + 1) * p_pad + b + 2] = s12;
            out_gram[(a + 1) * p_pad + b + 3] = s13;

            out_gram[(b + 0) * p_pad + a] = s00;
            out_gram[(b + 1) * p_pad + a] = s01;
            out_gram[(b + 2) * p_pad + a] = s02;
            out_gram[(b + 3) * p_pad + a] = s03;
            out_gram[(b + 0) * p_pad + a + 1] = s10;
            out_gram[(b + 1) * p_pad + a + 1] = s11;
            out_gram[(b + 2) * p_pad + a + 1] = s12;
            out_gram[(b + 3) * p_pad + a + 1] = s13;
        }
    }
}

static void build_split_fold_stats_neon(
    const double *xc,
    const double *yc,
    const double *dc,
    const uint8_t *fold_s,
    uint64_t n,
    uint64_t p,
    uint64_t p_pad,
    uint64_t k_folds,
    uint64_t *fold_cnt,
    uint64_t *fold_off,
    uint64_t *fold_pos,
    uint64_t *idx_buf,
    double *xt_all,
    double *y_val_all,
    double *d_val_all,
    uint64_t *nk_pad_arr,
    uint64_t *xt_off_arr,
    double *sxx_k,
    double *sx_k,
    double *sxy_k,
    double *sxd_k,
    double *sy_k,
    double *sd_k
) {
    memset(fold_cnt, 0, k_folds * sizeof(uint64_t));
    for (uint64_t i = 0; i < n; i++) {
        fold_cnt[fold_s[i]]++;
    }
    uint64_t off = 0;
    uint64_t xt_off = 0;
    for (uint64_t k = 0; k < k_folds; k++) {
        fold_off[k] = off;
        fold_pos[k] = 0;
        uint64_t nkp = (fold_cnt[k] + 3ULL) & ~3ULL;
        off += nkp;
        nk_pad_arr[k] = nkp;
        xt_off_arr[k] = xt_off;
        double *xtk = xt_all + xt_off;
        for (uint64_t j = 0; j < p_pad; j++) {
            for (uint64_t t = fold_cnt[k]; t < nkp; t++) {
                xtk[j * nkp + t] = 0.0;
            }
        }
        for (uint64_t j = p; j < p_pad; j++) {
            memset(xtk + j * nkp, 0, nkp * sizeof(double));
        }
        for (uint64_t t = fold_cnt[k]; t < nkp; t++) {
            y_val_all[fold_off[k] + t] = 0.0;
            d_val_all[fold_off[k] + t] = 0.0;
        }
        xt_off += p_pad * nkp;
    }

    for (uint64_t i = 0; i < n; i++) {
        uint64_t k = fold_s[i];
        uint64_t pos = fold_pos[k]++;
        uint64_t gpos = fold_off[k] + pos;
        idx_buf[gpos] = i;
        y_val_all[gpos] = yc[i];
        d_val_all[gpos] = dc[i];
        uint64_t nkp = nk_pad_arr[k];
        double *xtk = xt_all + xt_off_arr[k];
        const double *xi = xc + i * p_pad;
        for (uint64_t j = 0; j < p; j++) {
            xtk[j * nkp + pos] = xi[j];
        }
    }

    for (uint64_t k = 0; k < k_folds; k++) {
        uint64_t nkp = nk_pad_arr[k];
        const double *xtk = xt_all + xt_off_arr[k];
        const double *yk = y_val_all + fold_off[k];
        const double *dk = d_val_all + fold_off[k];
        double *gram_k = sxx_k + k * p_pad * p_pad;
        syrk_neon_2x4(xtk, p_pad, nkp, gram_k);

        float64x2_t vsy = vdupq_n_f64(0.0);
        float64x2_t vsd = vdupq_n_f64(0.0);
        for (uint64_t t = 0; t < nkp; t += 4) {
            vsy = vaddq_f64(vsy, vaddq_f64(vld1q_f64(yk + t), vld1q_f64(yk + t + 2)));
            vsd = vaddq_f64(vsd, vaddq_f64(vld1q_f64(dk + t), vld1q_f64(dk + t + 2)));
        }
        sy_k[k] = vaddvq_f64(vsy);
        sd_k[k] = vaddvq_f64(vsd);

        double *sx = sx_k + k * p_pad;
        double *sxy = sxy_k + k * p_pad;
        double *sxd = sxd_k + k * p_pad;
        for (uint64_t j = 0; j < p_pad; j++) {
            const double *row = xtk + j * nkp;
            float64x2_t ax0 = vdupq_n_f64(0.0), ax1 = vdupq_n_f64(0.0);
            float64x2_t axy0 = vdupq_n_f64(0.0), axy1 = vdupq_n_f64(0.0);
            float64x2_t axd0 = vdupq_n_f64(0.0), axd1 = vdupq_n_f64(0.0);
            for (uint64_t t = 0; t < nkp; t += 4) {
                float64x2_t x0 = vld1q_f64(row + t);
                float64x2_t x1 = vld1q_f64(row + t + 2);
                float64x2_t y0 = vld1q_f64(yk + t);
                float64x2_t y1 = vld1q_f64(yk + t + 2);
                float64x2_t d0 = vld1q_f64(dk + t);
                float64x2_t d1 = vld1q_f64(dk + t + 2);
                ax0 = vaddq_f64(ax0, x0);
                ax1 = vaddq_f64(ax1, x1);
                axy0 = vfmaq_f64(axy0, x0, y0);
                axy1 = vfmaq_f64(axy1, x1, y1);
                axd0 = vfmaq_f64(axd0, x0, d0);
                axd1 = vfmaq_f64(axd1, x1, d1);
            }
            sx[j] = vaddvq_f64(vaddq_f64(ax0, ax1));
            sxy[j] = vaddvq_f64(vaddq_f64(axy0, axy1));
            sxd[j] = vaddvq_f64(vaddq_f64(axd0, axd1));
        }
    }
}

static void form_train_gram_and_rhs(
    uint64_t n,
    uint64_t nk,
    uint64_t p,
    uint64_t p_pad,
    const double *sxx_tot,
    const double *sx_tot,
    const double *sxy_tot,
    const double *sxd_tot,
    double sy_tot,
    double sd_tot,
    const double *sxx_k,
    const double *sx_k,
    const double *sxy_k,
    const double *sxd_k,
    double sy_k,
    double sd_k,
    double *xbar_tr,
    double *ybar_tr,
    double *dbar_tr,
    double *gram_tr,
    double *cy_tr,
    double *cd_tr
) {
    double inv_ntr = 1.0 / (double)(n - nk);
    double ym = (sy_tot - sy_k) * inv_ntr;
    double dm = (sd_tot - sd_k) * inv_ntr;
    *ybar_tr = ym;
    *dbar_tr = dm;
    for (uint64_t j = 0; j < p_pad; j++) {
        xbar_tr[j] = (j < p) ? ((sx_tot[j] - sx_k[j]) * inv_ntr) : 0.0;
    }
    for (uint64_t j = 0; j < p_pad; j++) {
        double xj = xbar_tr[j];
        cy_tr[j] = (j < p) ? ((sxy_tot[j] - sxy_k[j]) * inv_ntr - xj * ym) : 0.0;
        cd_tr[j] = (j < p) ? ((sxd_tot[j] - sxd_k[j]) * inv_ntr - xj * dm) : 0.0;
        for (uint64_t m = 0; m < p_pad; m++) {
            gram_tr[j * p_pad + m] = (j < p && m < p)
                ? ((sxx_tot[j * p_pad + m] - sxx_k[j * p_pad + m]) * inv_ntr - xj * xbar_tr[m])
                : 0.0;
        }
    }
}

static void predict_val_sparse_neon(
    const double *xtk,
    uint64_t nk_pad,
    uint64_t p,
    const double *beta,
    const double *xbar_tr,
    double ybar_tr,
    double *yhat_k
) {
    double b0 = ybar_tr;
    for (uint64_t j = 0; j < p; j++) {
        b0 -= xbar_tr[j] * beta[j];
    }
    float64x2_t vb0 = vdupq_n_f64(b0);
    for (uint64_t t = 0; t < nk_pad; t += 4) {
        vst1q_f64(yhat_k + t, vb0);
        vst1q_f64(yhat_k + t + 2, vb0);
    }
    for (uint64_t j = 0; j < p; j++) {
        double bj = beta[j];
        if (bj != 0.0) {
            axpy_neon_4(yhat_k, xtk + j * nk_pad, bj, nk_pad);
        }
    }
}

static int compute_plr_score(
    const double *yc,
    const double *dc,
    const double *l_hat,
    const double *m_hat,
    uint64_t n,
    double *out_theta,
    double *out_se,
    double *out_rmse_y,
    double *out_rmse_d,
    double *out_u_row
) {
    double num = 0.0, den = 0.0, sse_y = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double yt = yc[i] - l_hat[i];
        double dt = dc[i] - m_hat[i];
        sse_y += yt * yt;
        num += dt * yt;
        den += dt * dt;
    }
    if (!is_finite_f64(den) || !(den > 1e-14) || !is_finite_f64(num) || !is_finite_f64(sse_y)) {
        return -1;
    }
    double theta = num / den;
    if (!is_finite_f64(theta)) return -1;
    double s_psi2 = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double yt = yc[i] - l_hat[i];
        double dt = dc[i] - m_hat[i];
        double psi = (yt - theta * dt) * dt;
        s_psi2 += psi * psi;
        if (out_u_row) out_u_row[i] = psi;
    }
    if (!is_finite_f64(s_psi2) || !(s_psi2 >= 0.0)) return -1;
    double norm_psi = sqrt(s_psi2);
    double se = norm_psi / den;
    if (!is_finite_f64(se)) return -1;
    if (out_u_row) {
        if (!is_finite_f64(norm_psi) || !(norm_psi > 0.0)) return -1;
        double inv_norm = 1.0 / norm_psi;
        if (!is_finite_f64(inv_norm)) return -1;
        for (uint64_t i = 0; i < n; i++) {
            out_u_row[i] *= inv_norm;
        }
    }
    *out_theta = theta;
    *out_se = se;
    if (out_rmse_y) *out_rmse_y = sqrt(sse_y / (double)n);
    if (out_rmse_d) *out_rmse_d = sqrt(den / (double)n);
    return 0;
}

static inline uint64_t splitmix64_next(uint64_t *state) {
    *state += 0x9E3779B97F4A7C15ULL;
    uint64_t z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 96) {
        close(fd);
        return 2;
    }
    size_t fsize = (size_t)st.st_size;
    void *mapped = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 2;

    const uint8_t *base = (const uint8_t *)mapped;
    uint64_t hdr_u[10];
    double hdr_d[2];
    memcpy(hdr_u, base, 80);
    memcpy(hdr_d, base + 80, 16);

    uint64_t magic = hdr_u[0];
    uint64_t n = hdr_u[1];
    uint64_t p = hdr_u[2];
    uint64_t k_folds = hdr_u[3];
    uint64_t g_len = hdr_u[4];
    uint64_t s_splits = hdr_u[5];
    uint64_t b_boot = hdr_u[6];
    uint64_t max_iter = hdr_u[7];
    uint64_t main_g = hdr_u[8];
    uint64_t boot_seed = hdr_u[9];
    double l1_ratio = hdr_d[0];
    double tol = hdr_d[1];

    if (magic != DML1_MAGIC || n < 2 || n > 1000000ULL || p < 1 || p > 4096ULL || k_folds < 2 ||
        k_folds > 64ULL || n < k_folds || g_len < 1 || g_len > 128ULL || s_splits < 1 ||
        s_splits > 500ULL || b_boot < 1 || b_boot > 100000ULL || max_iter < 1 ||
        max_iter > 1000000ULL || main_g >= g_len || !is_finite_f64(l1_ratio) || l1_ratio < 0.0 ||
        l1_ratio > 1.0 || !is_finite_f64(tol) || !(tol > 0.0)) {
        munmap(mapped, fsize);
        return 2;
    }

    uint64_t expected = 96ULL + 8ULL * n + 8ULL * n + 8ULL * n * p + 8ULL * g_len + 8ULL * g_len +
                        s_splits * n;
    if ((uint64_t)fsize != expected) {
        munmap(mapped, fsize);
        return 2;
    }

    const double *y_in = (const double *)(base + 96ULL);
    const double *d_in = y_in + n;
    const double *x_in = d_in + n;
    const double *lam_y = x_in + n * p;
    const double *lam_d = lam_y + g_len;
    const uint8_t *folds_all = (const uint8_t *)(lam_d + g_len);

    for (uint64_t i = 0; i < n; i++) {
        if (!is_finite_f64(y_in[i]) || !is_finite_f64(d_in[i])) {
            munmap(mapped, fsize);
            return 2;
        }
    }
    for (uint64_t i = 0; i < n * p; i++) {
        if (!is_finite_f64(x_in[i])) {
            munmap(mapped, fsize);
            return 2;
        }
    }
    for (uint64_t g = 0; g < g_len; g++) {
        if (!is_finite_f64(lam_y[g]) || !is_finite_f64(lam_d[g]) || lam_y[g] < 0.0 || lam_d[g] < 0.0) {
            munmap(mapped, fsize);
            return 2;
        }
    }
    uint64_t val_cnt[64];
    for (uint64_t s = 0; s < s_splits; s++) {
        memset(val_cnt, 0, k_folds * sizeof(uint64_t));
        const uint8_t *fs = folds_all + s * n;
        for (uint64_t i = 0; i < n; i++) {
            if (fs[i] >= k_folds) {
                munmap(mapped, fsize);
                return 2;
            }
            val_cnt[fs[i]]++;
        }
        for (uint64_t k = 0; k < k_folds; k++) {
            if (val_cnt[k] == 0 || val_cnt[k] >= n) {
                munmap(mapped, fsize);
                return 2;
            }
        }
    }

    uint64_t p_pad = (p + 3ULL) & ~3ULL;
    uint64_t n_pad = (n + 3ULL) & ~3ULL;
    uint64_t n_val_cap = n + 4ULL * k_folds;
    double *xc = (double *)calloc(n * p_pad, sizeof(double));
    double *yc = (double *)malloc(n * sizeof(double));
    double *dc = (double *)malloc(n * sizeof(double));
    double *x_mean = (double *)calloc(p_pad, sizeof(double));
    double *xt_all = (double *)malloc(n_val_cap * p_pad * sizeof(double));
    double *y_val_all = (double *)malloc(n_val_cap * sizeof(double));
    double *d_val_all = (double *)malloc(n_val_cap * sizeof(double));
    uint64_t *idx_buf = (uint64_t *)malloc(n_val_cap * sizeof(uint64_t));
    double *sxx_k = (double *)malloc(k_folds * p_pad * p_pad * sizeof(double));
    double *sx_k = (double *)malloc(k_folds * p_pad * sizeof(double));
    double *sxy_k = (double *)malloc(k_folds * p_pad * sizeof(double));
    double *sxd_k = (double *)malloc(k_folds * p_pad * sizeof(double));
    double *sy_k = (double *)malloc(k_folds * sizeof(double));
    double *sd_k = (double *)malloc(k_folds * sizeof(double));
    double *sxx_tot = (double *)calloc(p_pad * p_pad, sizeof(double));
    double *sx_tot = (double *)calloc(p_pad, sizeof(double));
    double *sxy_tot = (double *)calloc(p_pad, sizeof(double));
    double *sxd_tot = (double *)calloc(p_pad, sizeof(double));
    double *gram_tr = (double *)malloc(p_pad * p_pad * sizeof(double));
    double *cy_tr = (double *)malloc(p_pad * sizeof(double));
    double *cd_tr = (double *)malloc(p_pad * sizeof(double));
    double *xbar_tr = (double *)malloc(p_pad * sizeof(double));
    double *beta_y = (double *)malloc(p_pad * sizeof(double));
    double *beta_d = (double *)malloc(p_pad * sizeof(double));
    double *beta_y_main = (double *)calloc(p_pad, sizeof(double));
    double *beta_d_main = (double *)calloc(p_pad, sizeof(double));
    double *g_y = (double *)malloc(p_pad * sizeof(double));
    double *g_d = (double *)malloc(p_pad * sizeof(double));
    uint8_t *active = (uint8_t *)malloc(p_pad);
    double *yhat_k = (double *)malloc(n_val_cap * sizeof(double));
    double *l_hat_grid = (double *)malloc(g_len * n * sizeof(double));
    double *m_hat_grid = (double *)malloc(g_len * n * sizeof(double));
    double *u_mat = (double *)calloc((g_len + 1ULL) * n_pad, sizeof(double));
    double *xi_tile = (double *)calloc(4ULL * n_pad, sizeof(double));
    double *m_boot = (double *)malloc(b_boot * sizeof(double));
    double *grid_theta = (double *)malloc(g_len * sizeof(double));
    double *grid_se = (double *)malloc(g_len * sizeof(double));
    double *grid_rmse_y = (double *)malloc(g_len * sizeof(double));
    double *grid_rmse_d = (double *)malloc(g_len * sizeof(double));
    double *split_thetas = (double *)malloc(s_splits * sizeof(double));
    double *split_ses = (double *)malloc(s_splits * sizeof(double));
    double *sort_buf = (double *)malloc(s_splits * sizeof(double));

    if (!xc || !yc || !dc || !x_mean || !xt_all || !y_val_all || !d_val_all || !idx_buf ||
        !sxx_k || !sx_k || !sxy_k || !sxd_k || !sy_k || !sd_k || !sxx_tot || !sx_tot ||
        !sxy_tot || !sxd_tot || !gram_tr || !cy_tr || !cd_tr || !xbar_tr || !beta_y || !beta_d ||
        !g_y || !g_d || !active || !yhat_k || !l_hat_grid || !m_hat_grid || !u_mat || !xi_tile ||
        !m_boot || !grid_theta || !grid_se || !grid_rmse_y || !grid_rmse_d || !split_thetas ||
        !split_ses || !sort_buf) {
        return 3;
    }

    uint64_t fold_cnt[64], fold_off[65], fold_pos[64], nk_pad_arr[64], xt_off_arr[64];

    uint64_t t0 = read_ticks();

    double y_mean = 0.0, d_mean = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        y_mean += y_in[i];
        d_mean += d_in[i];
        const double *xi = x_in + i * p;
        for (uint64_t j = 0; j < p; j++) x_mean[j] += xi[j];
    }
    double inv_n = 1.0 / (double)n;
    y_mean *= inv_n;
    d_mean *= inv_n;
    for (uint64_t j = 0; j < p; j++) x_mean[j] *= inv_n;
    for (uint64_t i = 0; i < n; i++) {
        yc[i] = y_in[i] - y_mean;
        dc[i] = d_in[i] - d_mean;
        const double *xi = x_in + i * p;
        double *xci = xc + i * p_pad;
        for (uint64_t j = 0; j < p; j++) xci[j] = xi[j] - x_mean[j];
    }

    build_split_fold_stats_neon(
        xc, yc, dc, folds_all, n, p, p_pad, k_folds,
        fold_cnt, fold_off, fold_pos, idx_buf, xt_all, y_val_all, d_val_all,
        nk_pad_arr, xt_off_arr, sxx_k, sx_k, sxy_k, sxd_k, sy_k, sd_k
    );
    double sy_tot = 0.0, sd_tot = 0.0;
    for (uint64_t k = 0; k < k_folds; k++) {
        sy_tot += sy_k[k];
        sd_tot += sd_k[k];
        const double *gk = sxx_k + k * p_pad * p_pad;
        for (uint64_t idx = 0; idx < p_pad * p_pad; idx++) sxx_tot[idx] += gk[idx];
        const double *sxk = sx_k + k * p_pad;
        const double *sxyk = sxy_k + k * p_pad;
        const double *sxdk = sxd_k + k * p_pad;
        for (uint64_t j = 0; j < p_pad; j++) {
            sx_tot[j] += sxk[j];
            sxy_tot[j] += sxyk[j];
            sxd_tot[j] += sxdk[j];
        }
    }

    uint64_t total_cd_iters = 0;
    for (uint64_t k = 0; k < k_folds; k++) {
        double ybar_tr = 0.0, dbar_tr = 0.0;
        form_train_gram_and_rhs(
            n, fold_cnt[k], p, p_pad, sxx_tot, sx_tot, sxy_tot, sxd_tot, sy_tot, sd_tot,
            sxx_k + k * p_pad * p_pad, sx_k + k * p_pad, sxy_k + k * p_pad, sxd_k + k * p_pad,
            sy_k[k], sd_k[k], xbar_tr, &ybar_tr, &dbar_tr, gram_tr, cy_tr, cd_tr
        );
        const double *xtk = xt_all + xt_off_arr[k];
        uint64_t nk = fold_cnt[k];
        uint64_t nkp = nk_pad_arr[k];
        const uint64_t *idx_k = idx_buf + fold_off[k];

        for (uint64_t g = 0; g < g_len; g++) {
            int warm = (g > 0) ? 1 : 0;
            total_cd_iters += cd_lasso_cov_neon(
                gram_tr, cy_tr, beta_y, g_y, active, p, p_pad, lam_y[g], l1_ratio, tol, max_iter, warm
            );
            predict_val_sparse_neon(xtk, nkp, p, beta_y, xbar_tr, ybar_tr, yhat_k);
            double *lh_g = l_hat_grid + g * n;
            for (uint64_t t = 0; t < nk; t++) lh_g[idx_k[t]] = yhat_k[t];

            total_cd_iters += cd_lasso_cov_neon(
                gram_tr, cd_tr, beta_d, g_d, active, p, p_pad, lam_d[g], l1_ratio, tol, max_iter, warm
            );
            predict_val_sparse_neon(xtk, nkp, p, beta_d, xbar_tr, dbar_tr, yhat_k);
            double *mh_g = m_hat_grid + g * n;
            for (uint64_t t = 0; t < nk; t++) mh_g[idx_k[t]] = yhat_k[t];
            if (k == 0 && g == main_g) {
                memcpy(beta_y_main, beta_y, p_pad * sizeof(double));
                memcpy(beta_d_main, beta_d, p_pad * sizeof(double));
            }
        }
    }

    uint64_t cv_best_y = 0, cv_best_d = 0;
    for (uint64_t g = 0; g < g_len; g++) {
        if (compute_plr_score(
                yc, dc, l_hat_grid + g * n, m_hat_grid + g * n, n,
                &grid_theta[g], &grid_se[g], &grid_rmse_y[g], &grid_rmse_d[g], u_mat + g * n_pad
            ) != 0) {
            return 6;
        }
        if (grid_rmse_y[g] < grid_rmse_y[cv_best_y]) cv_best_y = g;
        if (grid_rmse_d[g] < grid_rmse_d[cv_best_d]) cv_best_d = g;
    }

    /* 2x4 Register-Tiled NEON Simultaneous Multiplier Bootstrap GEMM */
    uint64_t rng_state = boot_seed;
    uint64_t n_words = (n + 63ULL) / 64ULL;
    for (uint64_t b0 = 0; b0 < b_boot; b0 += 4ULL) {
        uint64_t b_cnt = (b_boot - b0 >= 4ULL) ? 4ULL : (b_boot - b0);
        for (uint64_t r = 0; r < b_cnt; r++) {
            double *xi = xi_tile + r * n_pad;
            uint64_t i = 0;
            for (uint64_t w = 0; w < n_words; w++) {
                uint64_t bits = splitmix64_next(&rng_state);
                uint64_t lim = (n - i >= 64ULL) ? 64ULL : (n - i);
                for (uint64_t bit = 0; bit < lim; bit++) {
                    xi[i++] = ((bits >> bit) & 1ULL) ? 1.0 : -1.0;
                }
            }
            for (uint64_t t = n; t < n_pad; t++) xi[t] = 0.0;
        }
        for (uint64_t r = b_cnt; r < 4ULL; r++) {
            memset(xi_tile + r * n_pad, 0, n_pad * sizeof(double));
        }

        double max_abs[4] = {0.0, 0.0, 0.0, 0.0};
        const double *x0 = xi_tile + 0 * n_pad;
        const double *x1 = xi_tile + 1 * n_pad;
        const double *x2 = xi_tile + 2 * n_pad;
        const double *x3 = xi_tile + 3 * n_pad;
        for (uint64_t g = 0; g < g_len; g += 2) {
            const double *u0 = u_mat + g * n_pad;
            const double *u1 = (g + 1 < g_len) ? (u_mat + (g + 1) * n_pad) : (u_mat + g_len * n_pad);
            float64x2_t c00 = vdupq_n_f64(0.0), c01 = vdupq_n_f64(0.0);
            float64x2_t c02 = vdupq_n_f64(0.0), c03 = vdupq_n_f64(0.0);
            float64x2_t c10 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0);
            float64x2_t c12 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0);
            for (uint64_t t = 0; t < n_pad; t += 4) {
                float64x2_t a0_lo = vld1q_f64(u0 + t);
                float64x2_t a0_hi = vld1q_f64(u0 + t + 2);
                float64x2_t a1_lo = vld1q_f64(u1 + t);
                float64x2_t a1_hi = vld1q_f64(u1 + t + 2);

                float64x2_t b0_lo = vld1q_f64(x0 + t);
                float64x2_t b0_hi = vld1q_f64(x0 + t + 2);
                float64x2_t b1_lo = vld1q_f64(x1 + t);
                float64x2_t b1_hi = vld1q_f64(x1 + t + 2);
                float64x2_t b2_lo = vld1q_f64(x2 + t);
                float64x2_t b2_hi = vld1q_f64(x2 + t + 2);
                float64x2_t b3_lo = vld1q_f64(x3 + t);
                float64x2_t b3_hi = vld1q_f64(x3 + t + 2);

                c00 = vfmaq_f64(c00, a0_lo, b0_lo);
                c01 = vfmaq_f64(c01, a0_lo, b1_lo);
                c02 = vfmaq_f64(c02, a0_lo, b2_lo);
                c03 = vfmaq_f64(c03, a0_lo, b3_lo);
                c10 = vfmaq_f64(c10, a1_lo, b0_lo);
                c11 = vfmaq_f64(c11, a1_lo, b1_lo);
                c12 = vfmaq_f64(c12, a1_lo, b2_lo);
                c13 = vfmaq_f64(c13, a1_lo, b3_lo);

                c00 = vfmaq_f64(c00, a0_hi, b0_hi);
                c01 = vfmaq_f64(c01, a0_hi, b1_hi);
                c02 = vfmaq_f64(c02, a0_hi, b2_hi);
                c03 = vfmaq_f64(c03, a0_hi, b3_hi);
                c10 = vfmaq_f64(c10, a1_hi, b0_hi);
                c11 = vfmaq_f64(c11, a1_hi, b1_hi);
                c12 = vfmaq_f64(c12, a1_hi, b2_hi);
                c13 = vfmaq_f64(c13, a1_hi, b3_hi);
            }
            max_abs[0] = nan_fmax(max_abs[0], fabs(vaddvq_f64(c00)));
            max_abs[1] = nan_fmax(max_abs[1], fabs(vaddvq_f64(c01)));
            max_abs[2] = nan_fmax(max_abs[2], fabs(vaddvq_f64(c02)));
            max_abs[3] = nan_fmax(max_abs[3], fabs(vaddvq_f64(c03)));
            if (g + 1 < g_len) {
                max_abs[0] = nan_fmax(max_abs[0], fabs(vaddvq_f64(c10)));
                max_abs[1] = nan_fmax(max_abs[1], fabs(vaddvq_f64(c11)));
                max_abs[2] = nan_fmax(max_abs[2], fabs(vaddvq_f64(c12)));
                max_abs[3] = nan_fmax(max_abs[3], fabs(vaddvq_f64(c13)));
            }
        }
        for (uint64_t r = 0; r < b_cnt; r++) m_boot[b0 + r] = max_abs[r];
    }
    heapsort_f64(m_boot, b_boot);
    double boot_crit_90 = sorted_quantile(m_boot, b_boot, 0.90);
    double boot_crit_95 = sorted_quantile(m_boot, b_boot, 0.95);
    double boot_crit_99 = sorted_quantile(m_boot, b_boot, 0.99);

    split_thetas[0] = grid_theta[main_g];
    split_ses[0] = grid_se[main_g];
    double *l_hat_s = l_hat_grid;
    double *m_hat_s = m_hat_grid;
    for (uint64_t s = 1; s < s_splits; s++) {
        build_split_fold_stats_neon(
            xc, yc, dc, folds_all + s * n, n, p, p_pad, k_folds,
            fold_cnt, fold_off, fold_pos, idx_buf, xt_all, y_val_all, d_val_all,
            nk_pad_arr, xt_off_arr, sxx_k, sx_k, sxy_k, sxd_k, sy_k, sd_k
        );
        for (uint64_t k = 0; k < k_folds; k++) {
            double ybar_tr = 0.0, dbar_tr = 0.0;
            form_train_gram_and_rhs(
                n, fold_cnt[k], p, p_pad, sxx_tot, sx_tot, sxy_tot, sxd_tot, sy_tot, sd_tot,
                sxx_k + k * p_pad * p_pad, sx_k + k * p_pad, sxy_k + k * p_pad, sxd_k + k * p_pad,
                sy_k[k], sd_k[k], xbar_tr, &ybar_tr, &dbar_tr, gram_tr, cy_tr, cd_tr
            );
            const double *xtk = xt_all + xt_off_arr[k];
            uint64_t nk = fold_cnt[k];
            uint64_t nkp = nk_pad_arr[k];
            const uint64_t *idx_k = idx_buf + fold_off[k];

            total_cd_iters += cd_lasso_cov_neon(
                gram_tr, cy_tr, beta_y_main, g_y, active, p, p_pad, lam_y[main_g], l1_ratio, tol, max_iter, 1
            );
            predict_val_sparse_neon(xtk, nkp, p, beta_y_main, xbar_tr, ybar_tr, yhat_k);
            for (uint64_t t = 0; t < nk; t++) l_hat_s[idx_k[t]] = yhat_k[t];

            total_cd_iters += cd_lasso_cov_neon(
                gram_tr, cd_tr, beta_d_main, g_d, active, p, p_pad, lam_d[main_g], l1_ratio, tol, max_iter, 1
            );
            predict_val_sparse_neon(xtk, nkp, p, beta_d_main, xbar_tr, dbar_tr, yhat_k);
            for (uint64_t t = 0; t < nk; t++) m_hat_s[idx_k[t]] = yhat_k[t];
        }
        if (compute_plr_score(
                yc, dc, l_hat_s, m_hat_s, n, &split_thetas[s], &split_ses[s], NULL, NULL, NULL
            ) != 0) {
            return 6;
        }
    }

    double theta_sum = 0.0;
    for (uint64_t s = 0; s < s_splits; s++) {
        sort_buf[s] = split_thetas[s];
        theta_sum += split_thetas[s];
    }
    heapsort_f64(sort_buf, s_splits);
    double theta_med = sorted_quantile(sort_buf, s_splits, 0.5);
    double theta_mean = theta_sum / (double)s_splits;
    double theta_min = sort_buf[0];
    double theta_max = sort_buf[s_splits - 1];
    double theta_q25 = sorted_quantile(sort_buf, s_splits, 0.25);
    double theta_q75 = sorted_quantile(sort_buf, s_splits, 0.75);

    /* Chernozhukov et al. (2018) Definition 3.3, Eq. (3.14) median SE */
    for (uint64_t s = 0; s < s_splits; s++) {
        double diff = split_thetas[s] - theta_med;
        sort_buf[s] = split_ses[s] * split_ses[s] + diff * diff;
    }
    heapsort_f64(sort_buf, s_splits);
    double se_med_ccddhnr = sqrt(sorted_quantile(sort_buf, s_splits, 0.5));

    for (uint64_t s = 0; s < s_splits; s++) {
        sort_buf[s] = split_thetas[s] + 1.96 * split_ses[s];
    }
    heapsort_f64(sort_buf, s_splits);
    double se_med_dml = (sorted_quantile(sort_buf, s_splits, 0.5) - theta_med) / 1.96;

    uint64_t t1 = read_ticks();
    double compute_ms = ((double)(t1 - t0) * 1000.0) / (double)read_freq();

    if (argc >= 3) {
        FILE *fp = fopen(argv[2], "wb");
        if (!fp) return 4;
        if (fwrite(split_thetas, sizeof(double), s_splits, fp) != s_splits ||
            fwrite(split_ses, sizeof(double), s_splits, fp) != s_splits) {
            fclose(fp);
            return 5;
        }
        fclose(fp);
    }

    printf("n=%llu\n", (unsigned long long)n);
    printf("p=%llu\n", (unsigned long long)p);
    printf("k=%llu\n", (unsigned long long)k_folds);
    printf("g=%llu\n", (unsigned long long)g_len);
    printf("s=%llu\n", (unsigned long long)s_splits);
    printf("b=%llu\n", (unsigned long long)b_boot);
    printf("main_g=%llu\n", (unsigned long long)main_g);
    printf("cv_best_y=%llu\n", (unsigned long long)cv_best_y);
    printf("cv_best_d=%llu\n", (unsigned long long)cv_best_d);
    for (uint64_t g = 0; g < g_len; g++) {
        printf("grid_theta_%llu=%.16e\n", (unsigned long long)g, grid_theta[g]);
        printf("grid_se_%llu=%.16e\n", (unsigned long long)g, grid_se[g]);
        printf("grid_rmse_y_%llu=%.16e\n", (unsigned long long)g, grid_rmse_y[g]);
        printf("grid_rmse_d_%llu=%.16e\n", (unsigned long long)g, grid_rmse_d[g]);
    }
    printf("split0_theta=%.16e\n", grid_theta[main_g]);
    printf("split0_se=%.16e\n", grid_se[main_g]);
    printf("boot_crit_90=%.16e\n", boot_crit_90);
    printf("boot_crit_95=%.16e\n", boot_crit_95);
    printf("boot_crit_99=%.16e\n", boot_crit_99);
    printf("theta_med=%.16e\n", theta_med);
    printf("se_med_ccddhnr=%.16e\n", se_med_ccddhnr);
    printf("se_med_dml=%.16e\n", se_med_dml);
    printf("theta_mean=%.16e\n", theta_mean);
    printf("theta_min=%.16e\n", theta_min);
    printf("theta_max=%.16e\n", theta_max);
    printf("theta_q25=%.16e\n", theta_q25);
    printf("theta_q75=%.16e\n", theta_q75);
    printf("total_cd_iters=%llu\n", (unsigned long long)total_cd_iters);
    printf("compute_ms=%.16e\n", compute_ms);

    munmap(mapped, fsize);
    return 0;
}
