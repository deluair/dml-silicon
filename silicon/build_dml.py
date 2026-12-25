#!/usr/bin/env python3
"""Raw ARM64 + 128-bit NEON machine-code compiler for `dml-silicon` (`dist/dml_arm64`).

Emits a standalone macOS Apple Silicon Mach-O executable directly from pure Python stdlib:
  - Zero C compiler, zero assembler, zero linker, zero libc/libm calls (`nm -u` empty)
  - Direct XNU kernel traps (`svc #0x80`: open, lseek, mmap, close, write, exit)
  - Inline SHA-256 `LC_CODE_SIGNATURE`
  - 2x4 register-tiled 8-accumulator NEON SYRK (`S_XX^(k) = X_val_k' X_val_k`)
  - 4-wide NEON covariance-update active-set coordinate-descent Lasso / Elastic-Net / Ridge
  - 2x4 register-tiled 8-accumulator NEON simultaneous multiplier bootstrap GEMM (`B = 2,000`)
  - Robinson PLR Neyman-orthogonal score + S repeated sample-splits (Chernozhukov et al. 2018 Definition 3.3 Eq. 3.14 + DoubleML)
"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64
from silicon.runtime_helpers import (
    SYS_EXIT,
    SYS_WRITE,
    emit_exit,
    emit_mmap_anon,
    emit_open_lseek_mmap_ro_subroutine,
    emit_print_u64_subroutine,
    emit_write_file_subroutine,
    emit_write_literal,
)

DML1_MAGIC = int.from_bytes(b"DML1\x00\x00\x00\x00", "little")

# State struct (pointed to by callee-saved X19 throughout the entire executable)
ST = 19

# Header & dimensions
OFF_ARGC = 0x000
OFF_ARGV = 0x008
OFF_IN_BASE = 0x010
OFF_IN_SIZE = 0x018
OFF_N = 0x020
OFF_P = 0x028
OFF_K = 0x030
OFF_G = 0x038
OFF_S = 0x040
OFF_B = 0x048
OFF_MAX_ITER = 0x050
OFF_MAIN_G = 0x058
OFF_BOOT_SEED = 0x060
OFF_L1_RATIO = 0x068
OFF_TOL = 0x070
OFF_P_PAD = 0x078
OFF_N_PAD = 0x080
OFF_N_VAL_CAP = 0x088

# Input buffer pointers (into mmap'd file)
OFF_Y_IN = 0x090
OFF_D_IN = 0x098
OFF_X_IN = 0x0A0
OFF_LAM_Y = 0x0A8
OFF_LAM_D = 0x0B0
OFF_FOLDS_ALL = 0x0B8

# Workspace buffer pointers (sub-allocated from one anonymous SYS_mmap slab)
OFF_XC = 0x0C0
OFF_YC = 0x0C8
OFF_DC = 0x0D0
OFF_X_MEAN = 0x0D8
OFF_XT_ALL = 0x0E0
OFF_Y_VAL_ALL = 0x0E8
OFF_D_VAL_ALL = 0x0F0
OFF_IDX_BUF = 0x0F8
OFF_SXX_K = 0x100
OFF_SX_K = 0x108
OFF_SXY_K = 0x110
OFF_SXD_K = 0x118
OFF_SY_K = 0x120
OFF_SD_K = 0x128
OFF_SXX_TOT = 0x130
OFF_SX_TOT = 0x138
OFF_SXY_TOT = 0x140
OFF_SXD_TOT = 0x148
OFF_GRAM_TR = 0x150
OFF_CY_TR = 0x158
OFF_CD_TR = 0x160
OFF_XBAR_TR = 0x168
OFF_BETA_Y = 0x170
OFF_BETA_D = 0x178
OFF_BETA_Y_MAIN = 0x180
OFF_BETA_D_MAIN = 0x188
OFF_G_Y = 0x190
OFF_G_D = 0x198
OFF_ACTIVE = 0x1A0
OFF_YHAT_K = 0x1A8
OFF_L_HAT_GRID = 0x1B0
OFF_M_HAT_GRID = 0x1B8
OFF_U_MAT = 0x1C0
OFF_XI_TILE = 0x1C8
OFF_M_BOOT = 0x1D0
OFF_GRID_THETA = 0x1D8
OFF_GRID_SE = 0x1E0
OFF_GRID_RMSE_Y = 0x1E8
OFF_GRID_RMSE_D = 0x1F0
OFF_SPLIT_THETAS = 0x1F8
OFF_SPLIT_SES = 0x200
OFF_SORT_BUF = 0x208

# Scalar results & temporaries
OFF_SY_TOT = 0x220
OFF_SD_TOT = 0x228
OFF_YBAR_TR = 0x230
OFF_DBAR_TR = 0x238
OFF_TOTAL_CD_ITERS = 0x240
OFF_T0_TICKS = 0x248
OFF_T1_TICKS = 0x250
OFF_COMPUTE_MS = 0x258
OFF_CV_BEST_Y = 0x260
OFF_CV_BEST_D = 0x268
OFF_BOOT_CRIT_90 = 0x270
OFF_BOOT_CRIT_95 = 0x278
OFF_BOOT_CRIT_99 = 0x280
OFF_THETA_MED = 0x288
OFF_SE_MED_CC = 0x290
OFF_SE_MED_DML = 0x298
OFF_THETA_MEAN = 0x2A0
OFF_THETA_MIN = 0x2A8
OFF_THETA_MAX = 0x2B0
OFF_THETA_Q25 = 0x2B8
OFF_THETA_Q75 = 0x2C0
OFF_RNG_STATE = 0x2C8
OFF_TMP_THETA = 0x2D0
OFF_TMP_SE = 0x2D8
OFF_TMP_RMSE_Y = 0x2E0
OFF_TMP_RMSE_D = 0x2E8
OFF_CD_LAM = 0x2F0
OFF_CD_L1 = 0x2F8
OFF_CD_L2 = 0x300
OFF_CD_WARM = 0x308

# Inline per-fold arrays inside the 16 KiB state page (K <= 64)
OFF_FOLD_CNT = 0x400
OFF_FOLD_OFF = 0x600
OFF_FOLD_POS = 0x810
OFF_NK_PAD_ARR = 0xA10
OFF_XT_OFF_ARR = 0xC10


def emit_zero_bytes_subroutine(asm: Arm64Asm) -> None:
    """_zero_bytes(x0=ptr, x1=nbytes): zero memory via 32B NEON stp + 8B/1B tails."""
    asm.label("_zero_bytes")
    asm.movi_v16b(0, 0)
    asm.label("_zb_32")
    asm.cmp_imm(1, 32)
    asm.b_cond("lo", "_zb_8")
    asm.stp_q_post(0, 0, 0, 32)
    asm.sub_imm(1, 1, 32)
    asm.b("_zb_32")
    asm.label("_zb_8")
    asm.cmp_imm(1, 8)
    asm.b_cond("lo", "_zb_1")
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(1, 1, 8)
    asm.b("_zb_8")
    asm.label("_zb_1")
    asm.cbz(1, "_zb_done")
    asm.movz(2, 0)
    asm.strb_post(2, 0, 1)
    asm.sub_imm(1, 1, 1)
    asm.b("_zb_1")
    asm.label("_zb_done")
    asm.ret()


def emit_copy_f64_subroutine(asm: Arm64Asm) -> None:
    """_copy_f64(x0=dst, x1=src, x2=count_f64): copy FP64 array via 32B NEON + 8B tail."""
    asm.label("_copy_f64")
    asm.label("_cf_4")
    asm.cmp_imm(2, 4)
    asm.b_cond("lo", "_cf_1")
    asm.ldp_q_post(0, 1, 1, 32)
    asm.stp_q_post(0, 1, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_cf_4")
    asm.label("_cf_1")
    asm.cbz(2, "_cf_done")
    asm.ldr_d_post(0, 1, 8)
    asm.str_d_post(0, 0, 8)
    asm.sub_imm(2, 2, 1)
    asm.b("_cf_1")
    asm.label("_cf_done")
    asm.ret()


def emit_axpy_neon_4_subroutine(asm: Arm64Asm) -> None:
    """_axpy_neon_4(x0=dst, x1=src, x2=len_pad4, d0=scale): dst[m] += scale * src[m].

    Processes 4x FP64 per iteration using paired 128-bit NEON loads/stores and FMLA.2D.
    Preserves x19-x28, d8-d15, FP, LR. Clobbers x0-x2, v0-v4.
    """
    asm.label("_axpy_neon_4")
    asm.dup_2d_elem0(0, 0)
    asm.label("_axpy_loop")
    asm.cbz(2, "_axpy_done")
    asm.ldp_q(1, 2, 0, 0)
    asm.ldp_q_post(3, 4, 1, 32)
    asm.fmla_2d(1, 0, 3)
    asm.fmla_2d(2, 0, 4)
    asm.stp_q_post(1, 2, 0, 32)
    asm.sub_imm(2, 2, 4)
    asm.b("_axpy_loop")
    asm.label("_axpy_done")
    asm.ret()


def emit_syrk_neon_2x4_subroutine(asm: Arm64Asm) -> None:
    """_syrk_neon_2x4(x0=xt, x1=p_pad, x2=nk_pad, x3=out_gram): 2x4 register-tiled 8-acc NEON SYRK.

    Computes out_gram = xt @ xt' (p_pad x p_pad symmetric) where xt is (p_pad x nk_pad) FP64,
    with both p_pad and nk_pad multiples of 4. Uses 8 independent 128-bit FP64 accumulators
    (v8..v15) and 16 FMLA.2D per 4-element step (32 FP64 FMAs per iteration).
    """
    asm.label("_syrk_neon_2x4")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)

    asm.mov(20, 0)  # x20 = xt
    asm.mov(21, 1)  # x21 = p_pad
    asm.mov(22, 2)  # x22 = nk_pad
    asm.mov(23, 3)  # x23 = out_gram
    asm.lsl_imm(24, 22, 3)  # x24 = row_stride_xt = nk_pad * 8
    asm.lsl_imm(25, 21, 3)  # x25 = row_stride_gram = p_pad * 8

    asm.movz(26, 0)  # a = 0
    asm.label("_syrk_a_loop")
    asm.cmp(26, 21)
    asm.b_cond("hs", "_syrk_done")

    # b = (a // 4) * 4 = a & ~3
    asm.lsr_imm(27, 26, 2)
    asm.lsl_imm(27, 27, 2)

    asm.label("_syrk_b_loop")
    asm.cmp(27, 21)
    asm.b_cond("hs", "_syrk_a_next")

    # Pointers: x0=ra0, x1=ra1, x2=rb0, x3=rb1, x4=rb2, x5=rb3
    asm.madd(0, 26, 24, 20)
    asm.add(1, 0, 24)
    asm.madd(2, 27, 24, 20)
    asm.add(3, 2, 24)
    asm.add(4, 3, 24)
    asm.add(5, 4, 24)

    # Zero 8x 128-bit FP64 accumulators v8..v15 (movi #0 avoids eor false read dep on Apple Silicon)
    for v in range(8, 16):
        asm.movi_v16b(v, 0)

    asm.mov(6, 22)  # t_rem = nk_pad
    asm.cbz(6, "_syrk_t_done")
    asm.label("_syrk_t_loop")

    asm.ldp_q_post(0, 1, 0, 32)  # a0[t..t+3]
    asm.ldp_q_post(2, 3, 1, 32)  # a1[t..t+3]
    asm.ldp_q_post(4, 5, 2, 32)  # b0[t..t+3]
    asm.ldp_q_post(6, 7, 3, 32)  # b1[t..t+3]
    asm.ldp_q_post(16, 17, 4, 32)  # b2[t..t+3]
    asm.ldp_q_post(18, 19, 5, 32)  # b3[t..t+3]

    # Low 2 FP64 lanes
    asm.fmla_2d(8, 0, 4)
    asm.fmla_2d(9, 0, 6)
    asm.fmla_2d(10, 0, 16)
    asm.fmla_2d(11, 0, 18)
    asm.fmla_2d(12, 2, 4)
    asm.fmla_2d(13, 2, 6)
    asm.fmla_2d(14, 2, 16)
    asm.fmla_2d(15, 2, 18)

    # High 2 FP64 lanes
    asm.fmla_2d(8, 1, 5)
    asm.fmla_2d(9, 1, 7)
    asm.fmla_2d(10, 1, 17)
    asm.fmla_2d(11, 1, 19)
    asm.fmla_2d(12, 3, 5)
    asm.fmla_2d(13, 3, 7)
    asm.fmla_2d(14, 3, 17)
    asm.fmla_2d(15, 3, 19)

    asm.subs_imm(6, 6, 4)
    asm.b_cond("ne", "_syrk_t_loop")

    asm.label("_syrk_t_done")
    # Horizontal pairwise sums into d0..d7
    for idx, v in enumerate(range(8, 16)):
        asm.faddp_d(idx, v)

    # Store upper block [a..a+1, b..b+3]
    asm.madd(7, 26, 25, 23)  # &gram[a, 0]
    asm.add(7, 7, 27, shift_lsl=3)  # &gram[a, b]
    asm.stp_d(0, 1, 7, 0)
    asm.stp_d(2, 3, 7, 16)
    asm.add(8, 7, 25)  # &gram[a+1, b]
    asm.stp_d(4, 5, 8, 0)
    asm.stp_d(6, 7, 8, 16)

    # Mirror symmetric lower block [b..b+3, a..a+1]
    asm.madd(7, 27, 25, 23)  # &gram[b, 0]
    asm.add(7, 7, 26, shift_lsl=3)  # &gram[b, a]
    asm.stp_d(0, 4, 7, 0)
    asm.add(7, 7, 25)
    asm.stp_d(1, 5, 7, 0)
    asm.add(7, 7, 25)
    asm.stp_d(2, 6, 7, 0)
    asm.add(7, 7, 25)
    asm.stp_d(3, 7, 7, 0)

    asm.add_imm(27, 27, 4)
    asm.b("_syrk_b_loop")

    asm.label("_syrk_a_next")
    asm.add_imm(26, 26, 2)
    asm.b("_syrk_a_loop")

    asm.label("_syrk_done")
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_build_split_fold_stats_subroutine(asm: Arm64Asm) -> None:
    """_build_split_fold_stats(x0=fold_s_ptr): scatter rows to transposed fold buffers + NEON SYRK + sums."""
    asm.label("_build_split_fold_stats")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)

    asm.mov(20, 0)  # x20 = fold_s_ptr
    asm.ldr(21, ST, OFF_N)  # x21 = N
    asm.ldr(22, ST, OFF_P)  # x22 = P
    asm.ldr(23, ST, OFF_P_PAD)  # x23 = P_pad
    asm.ldr(24, ST, OFF_K)  # x24 = K

    # Zero fold_cnt[0..K-1]
    asm.add_imm(0, ST, OFF_FOLD_CNT)
    asm.lsl_imm(1, 24, 3)
    asm.bl("_zero_bytes")

    # Count observations per fold
    asm.add_imm(2, ST, OFF_FOLD_CNT)
    asm.movz(3, 0)
    asm.label("_bfs_cnt_loop")
    asm.cmp(3, 21)
    asm.b_cond("hs", "_bfs_cnt_done")
    asm.ldrb_reg(4, 20, 3)
    asm.ldr_reg_lsl3(5, 2, 4)
    asm.add_imm(5, 5, 1)
    asm.str_reg_lsl3(5, 2, 4)
    asm.add_imm(3, 3, 1)
    asm.b("_bfs_cnt_loop")
    asm.label("_bfs_cnt_done")

    # Prefix-sum fold_off, nk_pad_arr, xt_off_arr, zero fold_pos & tail padding
    asm.movz(25, 0)  # off = 0
    asm.movz(26, 0)  # xt_off = 0
    asm.movz(27, 0)  # k = 0
    asm.label("_bfs_off_loop")
    asm.cmp(27, 24)
    asm.b_cond("hs", "_bfs_off_done")

    asm.add_imm(2, ST, OFF_FOLD_OFF)
    asm.str_reg_lsl3(25, 2, 27)
    asm.add_imm(2, ST, OFF_FOLD_POS)
    asm.movz(3, 0)
    asm.str_reg_lsl3(3, 2, 27)

    asm.add_imm(2, ST, OFF_FOLD_CNT)
    asm.ldr_reg_lsl3(28, 2, 27)  # x28 = nk
    # nkp = (nk + 3) & ~3
    asm.add_imm(4, 28, 3)
    asm.lsr_imm(4, 4, 2)
    asm.lsl_imm(4, 4, 2)  # x4 = nkp
    asm.add_imm(2, ST, OFF_NK_PAD_ARR)
    asm.str_reg_lsl3(4, 2, 27)
    asm.add_imm(2, ST, OFF_XT_OFF_ARR)
    asm.str_reg_lsl3(26, 2, 27)

    # Zero only tail padding [nk..nkp) for active rows [0..P-1] and full pad rows [P..P_pad-1]
    # Matches baselines/c/dml_c_simd.c instead of zeroing the entire ~1 MB xtk slice before scatter.
    asm.movi_v16b(0, 0)
    asm.cmp(28, 4)
    asm.b_cond("hs", "_bfs_zxt_padrows")
    asm.ldr(5, ST, OFF_XT_ALL)
    asm.add(5, 5, 26, shift_lsl=3)  # x5 = xtk
    asm.lsl_imm(6, 4, 3)  # x6 = nkp * 8 (row stride)
    asm.movz(7, 0)  # j = 0
    asm.label("_bfs_zxt_j")
    asm.mov(8, 28)  # t = nk
    asm.label("_bfs_zxt_t")
    asm.str_d_reg_lsl3(0, 5, 8)
    asm.add_imm(8, 8, 1)
    asm.cmp(8, 4)
    asm.b_cond("lo", "_bfs_zxt_t")
    asm.add(5, 5, 6)
    asm.add_imm(7, 7, 1)
    asm.cmp(7, 22)
    asm.b_cond("lo", "_bfs_zxt_j")
    asm.label("_bfs_zxt_padrows")
    asm.cmp(22, 23)
    asm.b_cond("hs", "_bfs_zxt_done")
    asm.ldr(0, ST, OFF_XT_ALL)
    asm.add(0, 0, 26, shift_lsl=3)
    asm.mul(5, 22, 4)
    asm.add(0, 0, 5, shift_lsl=3)  # &xtk[P * nkp]
    asm.sub(1, 23, 22)
    asm.mul(1, 1, 4)
    asm.lsl_imm(1, 1, 3)
    asm.bl("_zero_bytes")
    asm.add_imm(2, ST, OFF_NK_PAD_ARR)
    asm.ldr_reg_lsl3(4, 2, 27)  # reload nkp
    asm.label("_bfs_zxt_done")

    # Zero tail slots of y_val_all & d_val_all for [off + nk .. off + nkp)
    asm.movi_v16b(0, 0)
    asm.ldr(5, ST, OFF_Y_VAL_ALL)
    asm.ldr(6, ST, OFF_D_VAL_ALL)
    asm.mov(7, 28)  # t = nk
    asm.label("_bfs_zyd")
    asm.cmp(7, 4)
    asm.b_cond("hs", "_bfs_zyd_done")
    asm.add(8, 25, 7)
    asm.str_d_reg_lsl3(0, 5, 8)
    asm.str_d_reg_lsl3(0, 6, 8)
    asm.add_imm(7, 7, 1)
    asm.b("_bfs_zyd")
    asm.label("_bfs_zyd_done")

    asm.add(25, 25, 4)  # off += nkp
    asm.mul(5, 23, 4)
    asm.add(26, 26, 5)  # xt_off += p_pad * nkp
    asm.add_imm(27, 27, 1)
    asm.b("_bfs_off_loop")
    asm.label("_bfs_off_done")

    # Scatter rows i = 0..N-1 into transposed fold buffers
    asm.ldr(25, ST, OFF_XC)
    asm.ldr(26, ST, OFF_YC)
    asm.ldr(27, ST, OFF_DC)
    asm.movz(28, 0)  # i = 0
    asm.label("_bfs_scat_loop")
    asm.cmp(28, 21)
    asm.b_cond("hs", "_bfs_scat_done")

    asm.ldrb_reg(0, 20, 28)  # x0 = k = fold_s[i]
    asm.add_imm(1, ST, OFF_FOLD_POS)
    asm.ldr_reg_lsl3(2, 1, 0)  # x2 = pos
    asm.add_imm(3, 2, 1)
    asm.str_reg_lsl3(3, 1, 0)

    asm.add_imm(1, ST, OFF_FOLD_OFF)
    asm.ldr_reg_lsl3(3, 1, 0)
    asm.add(3, 3, 2)  # x3 = gpos = fold_off[k] + pos

    asm.ldr(4, ST, OFF_IDX_BUF)
    asm.str_reg_lsl3(28, 4, 3)
    asm.ldr_d_reg_lsl3(0, 26, 28)
    asm.ldr(4, ST, OFF_Y_VAL_ALL)
    asm.str_d_reg_lsl3(0, 4, 3)
    asm.ldr_d_reg_lsl3(0, 27, 28)
    asm.ldr(4, ST, OFF_D_VAL_ALL)
    asm.str_d_reg_lsl3(0, 4, 3)

    # Scatter Xc[i, 0..P-1] -> xtk[j * nkp + pos]
    asm.add_imm(1, ST, OFF_NK_PAD_ARR)
    asm.ldr_reg_lsl3(4, 1, 0)  # x4 = nkp
    asm.lsl_imm(5, 4, 3)  # x5 = nkp * 8 (row stride in xtk)
    asm.add_imm(1, ST, OFF_XT_OFF_ARR)
    asm.ldr_reg_lsl3(6, 1, 0)  # x6 = xt_off
    asm.ldr(7, ST, OFF_XT_ALL)
    asm.add(7, 7, 6, shift_lsl=3)
    asm.add(7, 7, 2, shift_lsl=3)  # x7 = &xtk[0, pos]

    asm.mul(8, 28, 23)
    asm.add(8, 25, 8, shift_lsl=3)  # x8 = &xc[i, 0]
    asm.movz(9, 0)  # j = 0
    asm.label("_bfs_scat_j")
    asm.cmp(9, 22)
    asm.b_cond("hs", "_bfs_scat_j_done")
    asm.ldr_d_post(0, 8, 8)
    asm.str_d(0, 7, 0)
    asm.add(7, 7, 5)
    asm.add_imm(9, 9, 1)
    asm.b("_bfs_scat_j")
    asm.label("_bfs_scat_j_done")

    asm.add_imm(28, 28, 1)
    asm.b("_bfs_scat_loop")
    asm.label("_bfs_scat_done")

    # Per-fold SYRK (2x4 NEON) + NEON sums (sy_k, sd_k, sx_k, sxy_k, sxd_k)
    asm.movz(27, 0)  # k = 0
    asm.label("_bfs_k_loop")
    asm.cmp(27, 24)
    asm.b_cond("hs", "_bfs_done")

    asm.add_imm(1, ST, OFF_XT_OFF_ARR)
    asm.ldr_reg_lsl3(2, 1, 27)
    asm.ldr(25, ST, OFF_XT_ALL)
    asm.add(25, 25, 2, shift_lsl=3)  # x25 = xtk

    asm.add_imm(1, ST, OFF_NK_PAD_ARR)
    asm.ldr_reg_lsl3(26, 1, 27)  # x26 = nkp

    # out_gram = sxx_k + k * p_pad * p_pad * 8
    asm.mul(3, 23, 23)
    asm.mul(3, 3, 27)
    asm.ldr(4, ST, OFF_SXX_K)
    asm.add(3, 4, 3, shift_lsl=3)

    asm.mov(0, 25)
    asm.mov(1, 23)
    asm.mov(2, 26)
    asm.bl("_syrk_neon_2x4")

    # NEON sum of yk and dk over [0..nkp)
    asm.add_imm(1, ST, OFF_FOLD_OFF)
    asm.ldr_reg_lsl3(2, 1, 27)  # x2 = fold_off[k]
    asm.ldr(3, ST, OFF_Y_VAL_ALL)
    asm.add(3, 3, 2, shift_lsl=3)  # x3 = yk
    asm.ldr(4, ST, OFF_D_VAL_ALL)
    asm.add(4, 4, 2, shift_lsl=3)  # x4 = dk

    asm.movi_v16b(0, 0)  # vsy
    asm.movi_v16b(1, 0)  # vsd
    asm.mov(5, 3)
    asm.mov(6, 4)
    asm.mov(7, 26)  # rem = nkp
    asm.label("_bfs_yd_loop")
    asm.cbz(7, "_bfs_yd_done")
    asm.ldp_q_post(2, 3, 5, 32)
    asm.ldp_q_post(4, 5, 6, 32)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(4, 4, 5)
    asm.fadd_2d(0, 0, 2)
    asm.fadd_2d(1, 1, 4)
    asm.sub_imm(7, 7, 4)
    asm.b("_bfs_yd_loop")
    asm.label("_bfs_yd_done")
    asm.faddp_d(0, 0)
    asm.faddp_d(1, 1)
    asm.ldr(5, ST, OFF_SY_K)
    asm.str_d_reg_lsl3(0, 5, 27)
    asm.ldr(5, ST, OFF_SD_K)
    asm.str_d_reg_lsl3(1, 5, 27)

    # NEON sx_k[k, j], sxy_k[k, j], sxd_k[k, j] for j = 0..p_pad-1
    asm.mul(8, 27, 23)
    asm.ldr(9, ST, OFF_SX_K)
    asm.add(9, 9, 8, shift_lsl=3)
    asm.ldr(10, ST, OFF_SXY_K)
    asm.add(10, 10, 8, shift_lsl=3)
    asm.ldr(11, ST, OFF_SXD_K)
    asm.add(11, 11, 8, shift_lsl=3)

    asm.mov(12, 25)  # row ptr = xtk
    asm.movz(13, 0)  # j = 0
    asm.label("_bfs_j_loop")
    asm.cmp(13, 23)
    asm.b_cond("hs", "_bfs_k_next")

    for v in (0, 1, 2, 3, 4, 5):
        asm.movi_v16b(v, 0)
    asm.mov(5, 3)  # yk
    asm.mov(6, 4)  # dk
    asm.mov(7, 26)  # rem = nkp
    asm.cbz(7, "_bfs_jt_done")
    asm.label("_bfs_jt_loop")
    asm.ldp_q_post(6, 7, 12, 32)  # x0, x1
    asm.ldp_q_post(16, 17, 5, 32)  # y0, y1
    asm.ldp_q_post(18, 19, 6, 32)  # d0, d1
    asm.fadd_2d(0, 0, 6)
    asm.fadd_2d(1, 1, 7)
    asm.fmla_2d(2, 6, 16)
    asm.fmla_2d(3, 7, 17)
    asm.fmla_2d(4, 6, 18)
    asm.fmla_2d(5, 7, 19)
    asm.subs_imm(7, 7, 4)
    asm.b_cond("ne", "_bfs_jt_loop")
    asm.label("_bfs_jt_done")
    asm.fadd_2d(0, 0, 1)
    asm.fadd_2d(2, 2, 3)
    asm.fadd_2d(4, 4, 5)
    asm.faddp_d(0, 0)
    asm.faddp_d(2, 2)
    asm.faddp_d(4, 4)
    asm.str_d_reg_lsl3(0, 9, 13)
    asm.str_d_reg_lsl3(2, 10, 13)
    asm.str_d_reg_lsl3(4, 11, 13)

    asm.add_imm(13, 13, 1)
    asm.b("_bfs_j_loop")

    asm.label("_bfs_k_next")
    asm.add_imm(27, 27, 1)
    asm.b("_bfs_k_loop")

    asm.label("_bfs_done")
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_form_train_gram_and_rhs_subroutine(asm: Arm64Asm) -> None:
    """_form_train_gram_and_rhs(x0=k): form centered training Gram matrix and RHS vectors."""
    asm.label("_form_train_gram_and_rhs")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.mov(20, 0)  # x20 = k
    asm.ldr(21, ST, OFF_N)
    asm.ldr(22, ST, OFF_P)
    asm.ldr(23, ST, OFF_P_PAD)

    asm.add_imm(1, ST, OFF_FOLD_CNT)
    asm.ldr_reg_lsl3(2, 1, 20)  # nk
    asm.sub(2, 21, 2)  # n_tr = N - nk
    asm.ucvtf_d_x(0, 2)
    asm.ldr_d_lit(1, "_c_one")
    asm.fdiv_d(8, 1, 0)  # d8 = inv_ntr

    # ybar_tr = (sy_tot - sy_k[k]) * inv_ntr
    asm.ldr_d(0, ST, OFF_SY_TOT)
    asm.ldr(3, ST, OFF_SY_K)
    asm.ldr_d_reg_lsl3(1, 3, 20)
    asm.fsub_d(0, 0, 1)
    asm.fmul_d(9, 0, 8)  # d9 = ybar_tr
    asm.str_d(9, ST, OFF_YBAR_TR)

    # dbar_tr = (sd_tot - sd_k[k]) * inv_ntr
    asm.ldr_d(0, ST, OFF_SD_TOT)
    asm.ldr(3, ST, OFF_SD_K)
    asm.ldr_d_reg_lsl3(1, 3, 20)
    asm.fsub_d(0, 0, 1)
    asm.fmul_d(10, 0, 8)  # d10 = dbar_tr
    asm.str_d(10, ST, OFF_DBAR_TR)

    # xbar_tr[0..P_pad-1], cy_tr[0..P_pad-1], cd_tr[0..P_pad-1]
    asm.mul(24, 20, 23)  # k * P_pad
    asm.ldr(3, ST, OFF_SX_TOT)
    asm.ldr(4, ST, OFF_SX_K)
    asm.add(4, 4, 24, shift_lsl=3)
    asm.ldr(5, ST, OFF_XBAR_TR)
    asm.ldr(6, ST, OFF_SXY_TOT)
    asm.ldr(7, ST, OFF_SXY_K)
    asm.add(7, 7, 24, shift_lsl=3)
    asm.ldr(8, ST, OFF_CY_TR)
    asm.ldr(9, ST, OFF_SXD_TOT)
    asm.ldr(10, ST, OFF_SXD_K)
    asm.add(10, 10, 24, shift_lsl=3)
    asm.ldr(11, ST, OFF_CD_TR)

    asm.movi_v16b(11, 0)  # d11 = 0.0
    asm.movz(12, 0)  # j = 0
    asm.label("_ftg_v_loop")
    asm.cmp(12, 23)
    asm.b_cond("hs", "_ftg_v_done")
    asm.cmp(12, 22)
    asm.b_cond("hs", "_ftg_v_zero")
    asm.ldr_d_reg_lsl3(0, 3, 12)
    asm.ldr_d_reg_lsl3(1, 4, 12)
    asm.fsub_d(0, 0, 1)
    asm.fmul_d(2, 0, 8)  # d2 = xbar_tr[j]
    asm.str_d_reg_lsl3(2, 5, 12)

    asm.ldr_d_reg_lsl3(0, 6, 12)
    asm.ldr_d_reg_lsl3(1, 7, 12)
    asm.fsub_d(0, 0, 1)
    asm.fmul_d(0, 0, 8)
    asm.fmsub_d(0, 2, 9, 0)  # (sxy_tot - sxy_k)*inv_ntr - xbar[j]*ybar
    asm.str_d_reg_lsl3(0, 8, 12)

    asm.ldr_d_reg_lsl3(0, 9, 12)
    asm.ldr_d_reg_lsl3(1, 10, 12)
    asm.fsub_d(0, 0, 1)
    asm.fmul_d(0, 0, 8)
    asm.fmsub_d(0, 2, 10, 0)
    asm.str_d_reg_lsl3(0, 11, 12)
    asm.b("_ftg_v_next")

    asm.label("_ftg_v_zero")
    asm.str_d_reg_lsl3(11, 5, 12)
    asm.str_d_reg_lsl3(11, 8, 12)
    asm.str_d_reg_lsl3(11, 11, 12)

    asm.label("_ftg_v_next")
    asm.add_imm(12, 12, 1)
    asm.b("_ftg_v_loop")
    asm.label("_ftg_v_done")

    # gram_tr[j, m] = (sxx_tot[j, m] - sxx_k[k, j, m]) * inv_ntr - xbar_tr[j] * xbar_tr[m]
    asm.mul(25, 23, 23)
    asm.mul(25, 25, 20)
    asm.ldr(3, ST, OFF_SXX_TOT)
    asm.ldr(4, ST, OFF_SXX_K)
    asm.add(4, 4, 25, shift_lsl=3)
    asm.ldr(6, ST, OFF_GRAM_TR)
    asm.ldr(5, ST, OFF_XBAR_TR)

    asm.movz(12, 0)  # j = 0
    asm.label("_ftg_g_j")
    asm.cmp(12, 23)
    asm.b_cond("hs", "_ftg_done")
    asm.ldr_d_reg_lsl3(2, 5, 12)  # d2 = xbar[j]
    asm.mul(13, 12, 23)  # row_off = j * P_pad
    asm.movz(14, 0)  # m = 0
    asm.label("_ftg_g_m")
    asm.cmp(14, 23)
    asm.b_cond("hs", "_ftg_g_j_next")
    asm.add(15, 13, 14)
    asm.cmp(12, 22)
    asm.b_cond("hs", "_ftg_g_zero")
    asm.cmp(14, 22)
    asm.b_cond("hs", "_ftg_g_zero")
    asm.ldr_d_reg_lsl3(0, 3, 15)
    asm.ldr_d_reg_lsl3(1, 4, 15)
    asm.fsub_d(0, 0, 1)
    asm.fmul_d(0, 0, 8)
    asm.ldr_d_reg_lsl3(3, 5, 14)  # xbar[m]
    asm.fmsub_d(0, 2, 3, 0)
    asm.str_d_reg_lsl3(0, 6, 15)
    asm.b("_ftg_g_m_next")
    asm.label("_ftg_g_zero")
    asm.str_d_reg_lsl3(11, 6, 15)
    asm.label("_ftg_g_m_next")
    asm.add_imm(14, 14, 1)
    asm.b("_ftg_g_m")
    asm.label("_ftg_g_j_next")
    asm.add_imm(12, 12, 1)
    asm.b("_ftg_g_j")

    asm.label("_ftg_done")
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_cd_lasso_cov_subroutine(asm: Arm64Asm) -> None:
    """_cd_lasso_cov(x0=c_vec, x1=beta, x2=g_vec, x3=warm_start, d0=lam) -> x0=iters.

    Active-set + covariance-update NEON coordinate-descent Lasso / Elastic-Net / Ridge.
    - Uses NaN-propagating `fmax_d` (ZERO `fmaxnm`) and ordered `fcmp` + `b.mi` convergence.
    - Explicit singularity exit(6) if `G[j,j] + l2` is negative or NaN.
    - Explicit non-convergence exit(7) if `iters >= max_iter`.
    """
    asm.label("_cd_lasso_cov")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)
    asm.stp_pre(26, 27, SP, -16)
    asm.stp_pre(28, 19, SP, -16)

    asm.mov(20, 0)  # x20 = c_vec
    asm.mov(21, 1)  # x21 = beta
    asm.mov(22, 2)  # x22 = g_vec
    asm.str(3, ST, OFF_CD_WARM)

    # Compute l1 = lam * l1_ratio, l2 = lam * (1 - l1_ratio)
    asm.str_d(0, ST, OFF_CD_LAM)
    asm.ldr_d(1, ST, OFF_L1_RATIO)
    asm.fmul_d(2, 0, 1)
    asm.str_d(2, ST, OFF_CD_L1)
    asm.ldr_d_lit(3, "_c_one")
    asm.fsub_d(3, 3, 1)
    asm.fmul_d(2, 0, 3)
    asm.str_d(2, ST, OFF_CD_L2)

    asm.ldr(23, ST, OFF_P)  # x23 = P
    asm.ldr(24, ST, OFF_P_PAD)  # x24 = P_pad
    asm.ldr(25, ST, OFF_GRAM_TR)  # x25 = gram_tr
    asm.ldr(26, ST, OFF_ACTIVE)  # x26 = active

    # Zero g_vec always; if cold-start also zero beta & active
    asm.mov(0, 22)
    asm.lsl_imm(1, 24, 3)
    asm.bl("_zero_bytes")

    asm.ldr(3, ST, OFF_CD_WARM)
    asm.cbnz(3, "_cd_warm_init")

    asm.mov(0, 21)
    asm.lsl_imm(1, 24, 3)
    asm.bl("_zero_bytes")
    asm.mov(0, 26)
    asm.mov(1, 23)
    asm.bl("_zero_bytes")
    asm.b("_cd_start_loop")

    # Warm-start: recompute exact g_vec = G @ beta and refresh active[j]
    asm.label("_cd_warm_init")
    asm.movz(27, 0)  # j = 0
    asm.label("_cd_wi_loop")
    asm.cmp(27, 23)
    asm.b_cond("hs", "_cd_start_loop")
    asm.ldr_d_reg_lsl3(0, 21, 27)  # bj = beta[j]
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_cd_wi_zero")
    asm.movz(4, 1)
    asm.strb_reg(4, 26, 27)
    # _axpy_neon_4(g_vec, gram_tr + j*P_pad*8, P_pad, bj)
    asm.mov(0, 22)
    asm.mul(1, 27, 24)
    asm.add(1, 25, 1, shift_lsl=3)
    asm.mov(2, 24)
    asm.bl("_axpy_neon_4")
    asm.b("_cd_wi_next")
    asm.label("_cd_wi_zero")
    asm.movz(4, 0)
    asm.strb_reg(4, 26, 27)
    asm.label("_cd_wi_next")
    asm.add_imm(27, 27, 1)
    asm.b("_cd_wi_loop")

    # Main outer KKT + inner active-set CD loop
    # Hoist loop-invariant scalars into FP registers d9..d12 (preserved since NEON AXPY is inlined!)
    asm.label("_cd_start_loop")
    asm.ldr_d(9, ST, OFF_CD_L1)  # d9 = l1
    asm.fneg_d(10, 9)  # d10 = -l1
    asm.ldr_d(11, ST, OFF_CD_L2)  # d11 = l2
    asm.ldr_d_lit(12, "_c_one")  # d12 = 1.0
    asm.ldr_d(13, ST, OFF_TOL)  # d13 = tol
    asm.lsl_imm(14, 24, 3)  # x14 = row_stride = P_pad * 8
    asm.movz(28, 0)  # x28 = iters = 0

    def _emit_coord_sweep(tag: str, check_active: bool) -> None:
        # Uses d8 = max_rel, d9 = l1, d10 = -l1, d11 = l2, d12 = 1.0, x14 = P_pad*8, x27 = j
        asm.movi_v16b(8, 0)  # max_rel = 0.0
        asm.movz(27, 0)
        asm.mov(5, 25)  # x5 = row = gram_tr (incremented by x14 each j)
        asm.label(f"{tag}_j_loop")
        asm.cmp(27, 23)
        asm.b_cond("hs", f"{tag}_j_done")
        if check_active:
            asm.ldrb_reg(4, 26, 27)
            asm.cbz(4, f"{tag}_j_next")

        asm.ldr_d_reg_lsl3(1, 5, 27)  # d1 = g_jj
        asm.fadd_d(3, 1, 11)  # d3 = denom = g_jj + l2
        # Check denom finite and >= 0.0 (ordered! +Inf, NaN, or negative -> exit 6)
        asm.fmov_x_d(4, 3)
        asm.ubfx(4, 4, 52, 11)
        asm.cmp_imm(4, 0x7FF)
        asm.b_cond("ne", f"{tag}_denom_fin")
        emit_exit(asm, 6)
        asm.label(f"{tag}_denom_fin")
        asm.fcmp_d_zero(3)
        asm.b_cond("ge", f"{tag}_denom_ok")
        emit_exit(asm, 6)
        asm.label(f"{tag}_denom_ok")

        asm.ldr_d_reg_lsl3(4, 21, 27)  # d4 = old_b
        asm.ldr_d_reg_lsl3(16, 20, 27)  # d16 = c[j]
        asm.ldr_d_reg_lsl3(17, 22, 27)  # d17 = g[j]
        asm.fsub_d(16, 16, 17)
        asm.fmadd_d(16, 1, 4, 16)  # d16 = rho = c[j] - g[j] + g_jj * old_b

        # new_b = 0.0 if denom == 0 else soft_threshold(rho, l1) / denom
        asm.movi_v16b(6, 0)  # d6 = new_b = 0.0
        asm.fcmp_d_zero(3)
        asm.b_cond("le", f"{tag}_got_new")
        asm.fcmp_d(16, 9)  # cmp rho, l1
        asm.b_cond("le", f"{tag}_chk_neg")
        asm.fsub_d(6, 16, 9)
        asm.fdiv_d(6, 6, 3)
        asm.b(f"{tag}_got_new")
        asm.label(f"{tag}_chk_neg")
        asm.fcmp_d(16, 10)  # cmp rho, -l1
        asm.b_cond("ge", f"{tag}_got_new")
        asm.fadd_d(6, 16, 9)
        asm.fdiv_d(6, 6, 3)

        asm.label(f"{tag}_got_new")
        asm.fsub_d(0, 6, 4)  # d0 = delta = new_b - old_b
        asm.fcmp_d_zero(0)
        asm.b_cond("eq", f"{tag}_j_next")

        # Update beta[j], active[j]
        asm.str_d_reg_lsl3(6, 21, 27)
        asm.fcmp_d_zero(6)
        asm.cset(4, "ne")
        asm.strb_reg(4, 26, 27)

        # Update max_rel using NaN-propagating fmax_d (ZERO fmaxnm!)
        asm.fabs_d(1, 0)  # d1 = |delta|
        asm.fabs_d(2, 6)  # d2 = |new_b|
        asm.fmax_d(2, 12, 2)  # scale = fmax(1.0, |new_b|)
        asm.fdiv_d(1, 1, 2)  # rel = |delta| / scale
        asm.fmax_d(8, 8, 1)  # max_rel = fmax(max_rel, rel)

        # Inlined 4-wide NEON covariance update: g_vec[0..P_pad-1] += delta * row[0..P_pad-1]
        asm.dup_2d_elem0(0, 0)
        asm.mov(0, 22)  # dst = g_vec
        asm.mov(1, 5)  # src = row
        asm.mov(2, 24)  # rem = P_pad (multiple of 4)
        asm.label(f"{tag}_axpy")
        asm.ldp_q(1, 2, 0, 0)
        asm.ldp_q_post(3, 4, 1, 32)
        asm.fmla_2d(1, 0, 3)
        asm.fmla_2d(2, 0, 4)
        asm.stp_q_post(1, 2, 0, 32)
        asm.subs_imm(2, 2, 4)
        asm.b_cond("ne", f"{tag}_axpy")

        asm.label(f"{tag}_j_next")
        asm.add(5, 5, 14)
        asm.add_imm(27, 27, 1)
        asm.b(f"{tag}_j_loop")
        asm.label(f"{tag}_j_done")

    asm.label("_cd_outer")
    _emit_coord_sweep("_cd_full", check_active=False)
    asm.add_imm(28, 28, 1)
    asm.fcmp_d(8, 13)
    asm.b_cond("mi", "_cd_converged")  # Ordered strictly-less (< tol); NaN never passes!
    asm.ldr(4, ST, OFF_MAX_ITER)
    asm.cmp(28, 4)
    asm.b_cond("lo", "_cd_chk_active")
    emit_exit(asm, 7)  # Explicit non-convergence exit

    asm.label("_cd_chk_active")
    asm.add_imm(5, 28, 1)
    asm.cmp(5, 4)
    asm.b_cond("hs", "_cd_outer")  # Only 1 sweep left in budget -> run full KKT sweep directly

    asm.label("_cd_active_loop")
    _emit_coord_sweep("_cd_act", check_active=True)
    asm.add_imm(28, 28, 1)
    asm.ldr(4, ST, OFF_MAX_ITER)
    asm.cmp(28, 4)
    asm.b_cond("lo", "_cd_act_chk_conv")
    emit_exit(asm, 7)  # Strictly enforce total sweep count <= max_iter

    asm.label("_cd_act_chk_conv")
    asm.fcmp_d(8, 13)
    asm.b_cond("mi", "_cd_outer")  # Active set converged -> re-verify full KKT
    asm.add_imm(5, 28, 1)
    asm.cmp(5, 4)
    asm.b_cond("hs", "_cd_outer")  # Only 1 sweep left in budget -> run full KKT sweep directly
    asm.b("_cd_active_loop")

    asm.label("_cd_converged")
    asm.mov(0, 28)
    asm.ldp_post(28, 19, SP, 16)
    asm.ldp_post(26, 27, SP, 16)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_predict_val_sparse_subroutine(asm: Arm64Asm) -> None:
    """_predict_val_sparse(x0=k, x1=beta, d0=ybar_tr): compute yhat_k via sparse NEON AXPY."""
    asm.label("_predict_val_sparse")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.mov(20, 0)  # x20 = k
    asm.mov(21, 1)  # x21 = beta
    asm.ldr(22, ST, OFF_P)  # x22 = P

    # b0 = ybar_tr - dot(xbar_tr, beta)
    asm.ldr(2, ST, OFF_XBAR_TR)
    asm.movz(3, 0)
    asm.label("_pvs_b0_loop")
    asm.cmp(3, 22)
    asm.b_cond("hs", "_pvs_b0_done")
    asm.ldr_d_reg_lsl3(1, 2, 3)
    asm.ldr_d_reg_lsl3(2, 21, 3)
    asm.fmsub_d(0, 1, 2, 0)
    asm.add_imm(3, 3, 1)
    asm.b("_pvs_b0_loop")
    asm.label("_pvs_b0_done")

    # Fill yhat_k[0..nkp-1] with b0 using NEON stp q, q
    asm.add_imm(2, ST, OFF_NK_PAD_ARR)
    asm.ldr_reg_lsl3(23, 2, 20)  # x23 = nkp
    asm.add_imm(2, ST, OFF_XT_OFF_ARR)
    asm.ldr_reg_lsl3(3, 2, 20)
    asm.ldr(24, ST, OFF_XT_ALL)
    asm.add(24, 24, 3, shift_lsl=3)  # x24 = xtk

    asm.dup_2d_elem0(0, 0)
    asm.ldr(4, ST, OFF_YHAT_K)
    asm.mov(5, 23)
    asm.label("_pvs_fill")
    asm.cbz(5, "_pvs_fill_done")
    asm.stp_q_post(0, 0, 4, 32)
    asm.sub_imm(5, 5, 4)
    asm.b("_pvs_fill")
    asm.label("_pvs_fill_done")

    # Sparse NEON AXPY over active beta[j] != 0
    asm.movz(25, 0)  # j = 0
    asm.label("_pvs_j_loop")
    asm.cmp(25, 22)
    asm.b_cond("hs", "_pvs_done")
    asm.ldr_d_reg_lsl3(0, 21, 25)
    asm.fcmp_d_zero(0)
    asm.b_cond("eq", "_pvs_j_next")
    asm.ldr(0, ST, OFF_YHAT_K)
    asm.mul(1, 25, 23)
    asm.add(1, 24, 1, shift_lsl=3)
    asm.mov(2, 23)
    asm.bl("_axpy_neon_4")
    asm.label("_pvs_j_next")
    asm.add_imm(25, 25, 1)
    asm.b("_pvs_j_loop")

    asm.label("_pvs_done")
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_compute_plr_score_subroutine(asm: Arm64Asm) -> None:
    """_compute_plr_score(x0=l_hat, x1=m_hat, x2=u_row_or_null): Robinson PLR score + SE.

    Stores results into ST[OFF_TMP_THETA, OFF_TMP_SE, OFF_TMP_RMSE_Y, OFF_TMP_RMSE_D].
    Exits with code 6 on singular denominator (den <= 1e-14 or NaN) or non-finite variance.
    """
    asm.label("_compute_plr_score")
    asm.stp_pre(FP, LR, SP, -16)
    asm.ldr(3, ST, OFF_N)
    asm.ldr(4, ST, OFF_YC)
    asm.ldr(5, ST, OFF_DC)

    asm.movi_v16b(0, 0)  # num
    asm.movi_v16b(1, 0)  # den
    asm.movi_v16b(2, 0)  # sse_y
    asm.movz(6, 0)
    asm.label("_plr_l1")
    asm.cmp(6, 3)
    asm.b_cond("hs", "_plr_l1_done")
    asm.ldr_d_reg_lsl3(3, 4, 6)
    asm.ldr_d_reg_lsl3(4, 0, 6)
    asm.fsub_d(3, 3, 4)  # yt
    asm.ldr_d_reg_lsl3(5, 5, 6)
    asm.ldr_d_reg_lsl3(6, 1, 6)
    asm.fsub_d(5, 5, 6)  # dt
    asm.fmadd_d(2, 3, 3, 2)  # sse_y += yt*yt
    asm.fmadd_d(0, 5, 3, 0)  # num += dt*yt
    asm.fmadd_d(1, 5, 5, 1)  # den += dt*dt
    asm.add_imm(6, 6, 1)
    asm.b("_plr_l1")
    asm.label("_plr_l1_done")

    def _emit_check_f64_finite(d_reg: int, ok_lbl: str) -> None:
        asm.fmov_x_d(7, d_reg)
        asm.ubfx(8, 7, 52, 11)
        asm.cmp_imm(8, 0x7FF)
        asm.b_cond("ne", ok_lbl)
        emit_exit(asm, 6)
        asm.label(ok_lbl)

    # Require finite den, num, sse_y and ordered den > 1e-14 (rejects +Inf, NaN, and <= 1e-14)
    _emit_check_f64_finite(1, "_plr_den_fin")
    _emit_check_f64_finite(0, "_plr_num_fin")
    _emit_check_f64_finite(2, "_plr_ssey_fin")
    asm.ldr_d_lit(7, "_c_eps14")
    asm.fcmp_d(1, 7)
    asm.b_cond("gt", "_plr_den_ok")
    emit_exit(asm, 6)
    asm.label("_plr_den_ok")

    asm.fdiv_d(8, 0, 1)  # d8 = theta = num / den
    _emit_check_f64_finite(8, "_plr_theta_fin")
    asm.str_d(8, ST, OFF_TMP_THETA)

    # rmse_y = sqrt(sse_y / N), rmse_d = sqrt(den / N)
    asm.ucvtf_d_x(7, 3)
    asm.fdiv_d(2, 2, 7)
    asm.fsqrt_d(2, 2)
    asm.str_d(2, ST, OFF_TMP_RMSE_Y)
    asm.fdiv_d(7, 1, 7)
    asm.fsqrt_d(7, 7)
    asm.str_d(7, ST, OFF_TMP_RMSE_D)

    # Second pass: psi_i = (yt - theta * dt) * dt, s_psi2 = sum(psi^2)
    asm.movi_v16b(0, 0)  # s_psi2
    asm.movz(6, 0)
    asm.label("_plr_l2")
    asm.cmp(6, 3)
    asm.b_cond("hs", "_plr_l2_done")
    asm.ldr_d_reg_lsl3(3, 4, 6)
    asm.ldr_d_reg_lsl3(4, 0, 6)
    asm.fsub_d(3, 3, 4)  # yt
    asm.ldr_d_reg_lsl3(5, 5, 6)
    asm.ldr_d_reg_lsl3(6, 1, 6)
    asm.fsub_d(5, 5, 6)  # dt
    asm.fmsub_d(3, 8, 5, 3)  # yt - theta * dt
    asm.fmul_d(3, 3, 5)  # psi
    asm.fmadd_d(0, 3, 3, 0)  # s_psi2 += psi^2
    asm.cbz(2, "_plr_skip_u")
    asm.str_d_reg_lsl3(3, 2, 6)
    asm.label("_plr_skip_u")
    asm.add_imm(6, 6, 1)
    asm.b("_plr_l2")
    asm.label("_plr_l2_done")

    # Check s_psi2 finite and >= 0.0
    _emit_check_f64_finite(0, "_plr_psi_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_plr_psi_ge0")
    emit_exit(asm, 6)
    asm.label("_plr_psi_ge0")

    asm.fsqrt_d(0, 0)  # d0 = norm_psi
    asm.fdiv_d(2, 0, 1)  # se = norm_psi / den
    _emit_check_f64_finite(2, "_plr_se_fin")
    asm.str_d(2, ST, OFF_TMP_SE)

    asm.cbz(2, "_plr_done")
    # Studentized bootstrap requires strictly positive finite score norm (reject undefined 0/0)
    _emit_check_f64_finite(0, "_plr_np_fin")
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_plr_np_gt0")
    emit_exit(asm, 6)
    asm.label("_plr_np_gt0")
    asm.ldr_d_lit(4, "_c_one")
    asm.fdiv_d(3, 4, 0)
    _emit_check_f64_finite(3, "_plr_invn_fin")
    asm.movz(6, 0)
    asm.label("_plr_u_loop")
    asm.cmp(6, 3)
    asm.b_cond("hs", "_plr_done")
    asm.ldr_d_reg_lsl3(4, 2, 6)
    asm.fmul_d(4, 4, 3)
    asm.str_d_reg_lsl3(4, 2, 6)
    asm.add_imm(6, 6, 1)
    asm.b("_plr_u_loop")

    asm.label("_plr_done")
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_heapsort_f64_subroutine(asm: Arm64Asm) -> None:
    """_heapsort_f64(x0=arr, x1=n): iterative O(n log n) ascending heapsort of FP64 array."""
    asm.label("_heapsort_f64")
    asm.cmp_imm(1, 2)
    asm.b_cond("lo", "_hs_ret")

    # Build max-heap: start = n // 2 down to 1
    asm.lsr_imm(2, 1, 1)
    asm.label("_hs_build")
    asm.cbz(2, "_hs_extract_init")
    asm.sub_imm(3, 2, 1)  # root = start - 1
    asm.label("_hs_sift1")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)  # child = 2*root + 1
    asm.cmp(4, 1)
    asm.b_cond("hs", "_hs_build_next")
    asm.add_imm(5, 4, 1)
    asm.cmp(5, 1)
    asm.b_cond("hs", "_hs_s1_cmp")
    asm.ldr_d_reg_lsl3(0, 0, 4)
    asm.ldr_d_reg_lsl3(1, 0, 5)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_s1_cmp")
    asm.mov(4, 5)
    asm.label("_hs_s1_cmp")
    asm.ldr_d_reg_lsl3(0, 0, 3)
    asm.ldr_d_reg_lsl3(1, 0, 4)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_build_next")
    asm.str_d_reg_lsl3(1, 0, 3)
    asm.str_d_reg_lsl3(0, 0, 4)
    asm.mov(3, 4)
    asm.b("_hs_sift1")
    asm.label("_hs_build_next")
    asm.sub_imm(2, 2, 1)
    asm.b("_hs_build")

    # Extract max: end = n - 1 down to 1
    asm.label("_hs_extract_init")
    asm.sub_imm(2, 1, 1)
    asm.label("_hs_extract")
    asm.cbz(2, "_hs_ret")
    asm.ldr_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(1, 0, 2)
    asm.str_d(1, 0, 0)
    asm.str_d_reg_lsl3(0, 0, 2)

    asm.movz(3, 0)  # root = 0
    asm.label("_hs_sift2")
    asm.lsl_imm(4, 3, 1)
    asm.add_imm(4, 4, 1)
    asm.cmp(4, 2)
    asm.b_cond("hs", "_hs_extract_next")
    asm.add_imm(5, 4, 1)
    asm.cmp(5, 2)
    asm.b_cond("hs", "_hs_s2_cmp")
    asm.ldr_d_reg_lsl3(0, 0, 4)
    asm.ldr_d_reg_lsl3(1, 0, 5)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_s2_cmp")
    asm.mov(4, 5)
    asm.label("_hs_s2_cmp")
    asm.ldr_d_reg_lsl3(0, 0, 3)
    asm.ldr_d_reg_lsl3(1, 0, 4)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_hs_extract_next")
    asm.str_d_reg_lsl3(1, 0, 3)
    asm.str_d_reg_lsl3(0, 0, 4)
    asm.mov(3, 4)
    asm.b("_hs_sift2")
    asm.label("_hs_extract_next")
    asm.sub_imm(2, 2, 1)
    asm.b("_hs_extract")

    asm.label("_hs_ret")
    asm.ret()


def emit_sorted_quantile_subroutine(asm: Arm64Asm) -> None:
    """_sorted_quantile(x0=sorted_arr, x1=n, d0=q) -> d0 (linear interpolation, matches numpy.quantile)."""
    asm.label("_sorted_quantile")
    asm.cmp_imm(1, 1)
    asm.b_cond("hi", "_sq_multi")
    asm.ldr_d(0, 0, 0)
    asm.ret()
    asm.label("_sq_multi")
    asm.sub_imm(2, 1, 1)  # n - 1
    asm.ucvtf_d_x(1, 2)
    asm.fmul_d(1, 0, 1)  # pos = q * (n - 1)
    asm.fcvtms_x_d(3, 1)  # lo = floor(pos)
    asm.cmp(3, 2)
    asm.b_cond("lo", "_sq_interp")
    asm.ldr_d_reg_lsl3(0, 0, 2)
    asm.ret()
    asm.label("_sq_interp")
    asm.ucvtf_d_x(2, 3)
    asm.fsub_d(2, 1, 2)  # frac = pos - lo
    asm.ldr_d_reg_lsl3(3, 0, 3)  # sorted[lo]
    asm.add_imm(4, 3, 1)
    asm.ldr_d_reg_lsl3(4, 0, 4)  # sorted[lo + 1]
    asm.fsub_d(4, 4, 3)
    asm.fmadd_d(0, 2, 4, 3)
    asm.ret()


def emit_boot_gemm_tile_subroutine(asm: Arm64Asm) -> None:
    """_boot_gemm_tile() -> d0..d3 = max_g |dot(U[g, :], Xi[0..3, :])| via 2x4 NEON 8-acc GEMM."""
    asm.label("_boot_gemm_tile")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(20, 21, SP, -16)
    asm.stp_pre(22, 23, SP, -16)
    asm.stp_pre(24, 25, SP, -16)

    asm.ldr(20, ST, OFF_G)  # G
    asm.ldr(21, ST, OFF_N_PAD)  # N_pad
    asm.lsl_imm(22, 21, 3)  # row_bytes = N_pad * 8
    asm.ldr(23, ST, OFF_U_MAT)  # U
    asm.ldr(24, ST, OFF_XI_TILE)  # Xi[0..3]

    # Running max_abs[0..3] in d20..d23
    for v in (20, 21, 22, 23):
        asm.movi_v16b(v, 0)

    asm.movz(25, 0)  # g = 0
    asm.label("_bg_g_loop")
    asm.cmp(25, 20)
    asm.b_cond("hs", "_bg_done")

    # u0 = U + g * row_bytes; u1 = u0 + row_bytes (safe: U has extra zero row at G!)
    asm.madd(0, 25, 22, 23)
    asm.add(1, 0, 22)
    asm.mov(2, 24)  # x0
    asm.add(3, 2, 22)  # x1
    asm.add(4, 3, 22)  # x2
    asm.add(5, 4, 22)  # x3

    for v in range(8, 16):
        asm.movi_v16b(v, 0)

    asm.mov(6, 21)  # t_rem = N_pad
    asm.cbz(6, "_bg_t_done")
    asm.label("_bg_t_loop")
    asm.ldp_q_post(0, 1, 0, 32)
    asm.ldp_q_post(2, 3, 1, 32)
    asm.ldp_q_post(4, 5, 2, 32)
    asm.ldp_q_post(6, 7, 3, 32)
    asm.ldp_q_post(16, 17, 4, 32)
    asm.ldp_q_post(18, 19, 5, 32)

    asm.fmla_2d(8, 0, 4)
    asm.fmla_2d(9, 0, 6)
    asm.fmla_2d(10, 0, 16)
    asm.fmla_2d(11, 0, 18)
    asm.fmla_2d(12, 2, 4)
    asm.fmla_2d(13, 2, 6)
    asm.fmla_2d(14, 2, 16)
    asm.fmla_2d(15, 2, 18)

    asm.fmla_2d(8, 1, 5)
    asm.fmla_2d(9, 1, 7)
    asm.fmla_2d(10, 1, 17)
    asm.fmla_2d(11, 1, 19)
    asm.fmla_2d(12, 3, 5)
    asm.fmla_2d(13, 3, 7)
    asm.fmla_2d(14, 3, 17)
    asm.fmla_2d(15, 3, 19)

    asm.subs_imm(6, 6, 4)
    asm.b_cond("ne", "_bg_t_loop")

    asm.label("_bg_t_done")
    # Row g -> max_abs[0..3] via NaN-propagating fmax_d
    for r in range(4):
        asm.faddp_d(r, 8 + r)
        asm.fabs_d(r, r)
        asm.fmax_d(20 + r, 20 + r, r)

    # Row g+1 (if g + 1 < G)
    asm.add_imm(7, 25, 1)
    asm.cmp(7, 20)
    asm.b_cond("hs", "_bg_g_next")
    for r in range(4):
        asm.faddp_d(r, 12 + r)
        asm.fabs_d(r, r)
        asm.fmax_d(20 + r, 20 + r, r)

    asm.label("_bg_g_next")
    asm.add_imm(25, 25, 2)
    asm.b("_bg_g_loop")

    asm.label("_bg_done")
    for r in range(4):
        asm.fmov_d(r, 20 + r)
    asm.ldp_post(24, 25, SP, 16)
    asm.ldp_post(22, 23, SP, 16)
    asm.ldp_post(20, 21, SP, 16)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_print_f64_17_subroutine(asm: Arm64Asm) -> None:
    """Emit hardened `_print_f64_17`: prints D0 with 17 significant digits + NaN/Inf guard (zero libc)."""
    asm.add_f64_const("_f17_1e16", 1e16)
    asm.add_f64_const("_f17_1e8", 1e8)
    asm.add_f64_const("_f17_1e4", 1e4)
    asm.add_f64_const("_f17_1e2", 1e2)
    asm.add_f64_const("_f17_10", 10.0)
    asm.add_f64_const("_f17_1", 1.0)
    asm.add_f64_const("_f17_0p1", 0.1)
    asm.add_f64_const("_f17_1e_3", 1e-3)
    asm.add_f64_const("_f17_1e_7", 1e-7)
    asm.add_f64_const("_f17_1e_15", 1e-15)
    asm.add_f64_const("_f17_half", 0.5)
    asm.add_rodata("_f17_zero_str", b"0.0000000000000000e+00", align=4)
    asm.add_rodata("_f17_nan_str", b"nan", align=4)
    asm.add_rodata("_f17_inf_str", b"inf", align=4)
    asm.add_rodata("_f17_ninf_str", b"-inf", align=4)

    asm.label("_print_f64_17")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 64)

    # Guard IEEE-754 NaN / +Inf / -Inf
    asm.fmov_x_d(9, 0)
    asm.ubfx(10, 9, 52, 11)
    asm.cmp_imm(10, 0x7FF)
    asm.b_cond("ne", "_f17_finite")
    asm.lsl_imm(11, 9, 12)
    asm.cbz(11, "_f17_is_inf")
    asm.adr(1, "_f17_nan_str")
    asm.movz(2, 3)
    asm.b("_f17_special_write")
    asm.label("_f17_is_inf")
    asm.tbnz(9, 63, "_f17_is_ninf")
    asm.adr(1, "_f17_inf_str")
    asm.movz(2, 3)
    asm.b("_f17_special_write")
    asm.label("_f17_is_ninf")
    asm.adr(1, "_f17_ninf_str")
    asm.movz(2, 4)
    asm.label("_f17_special_write")
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_f17_finite")
    asm.fcmp_d_zero(0)
    asm.b_cond("ne", "_f17_nonzero")
    asm.movz(0, 1)
    asm.adr(1, "_f17_zero_str")
    asm.movz(2, 22)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_f17_nonzero")
    asm.movz(9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_f17_pos")
    asm.movz(9, 1)
    asm.fneg_d(0, 0)
    asm.label("_f17_pos")

    asm.movz(10, 0)
    asm.ldr_d_lit(1, "_f17_1e16")
    asm.label("_f17_dn16")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn8")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 16)
    asm.b("_f17_dn16")

    asm.label("_f17_dn8")
    asm.ldr_d_lit(1, "_f17_1e8")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn4")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 8)

    asm.label("_f17_dn4")
    asm.ldr_d_lit(1, "_f17_1e4")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn2")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 4)

    asm.label("_f17_dn2")
    asm.ldr_d_lit(1, "_f17_1e2")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_dn1")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 2)

    asm.label("_f17_dn1")
    asm.ldr_d_lit(1, "_f17_10")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_up16")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)

    asm.label("_f17_up16")
    asm.ldr_d_lit(1, "_f17_1e_15")
    asm.ldr_d_lit(2, "_f17_1e16")
    asm.label("_f17_up16_loop")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up8")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 16)
    asm.b("_f17_up16_loop")

    asm.label("_f17_up8")
    asm.ldr_d_lit(1, "_f17_1e_7")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up4")
    asm.ldr_d_lit(2, "_f17_1e8")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 8)

    asm.label("_f17_up4")
    asm.ldr_d_lit(1, "_f17_1e_3")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up2")
    asm.ldr_d_lit(2, "_f17_1e4")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 4)

    asm.label("_f17_up2")
    asm.ldr_d_lit(1, "_f17_0p1")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_up1")
    asm.ldr_d_lit(2, "_f17_1e2")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 2)

    asm.label("_f17_up1")
    asm.ldr_d_lit(1, "_f17_1")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_f17_guard")
    asm.ldr_d_lit(2, "_f17_10")
    asm.fmul_d(0, 0, 2)
    asm.sub_imm(10, 10, 1)

    asm.label("_f17_guard")
    asm.ldr_d_lit(1, "_f17_10")
    asm.fcmp_d(0, 1)
    asm.b_cond("lt", "_f17_split")
    asm.fdiv_d(0, 0, 1)
    asm.add_imm(10, 10, 1)

    asm.label("_f17_split")
    asm.ldr_d_lit(1, "_f17_1e8")
    asm.fmul_d(2, 0, 1)
    asm.fcvtms_x_d(11, 2)
    asm.scvtf_d_x(3, 11)
    asm.fsub_d(2, 2, 3)
    asm.ldr_d_lit(4, "_f17_half")
    asm.fmadd_d(2, 2, 1, 4)
    asm.fcvtms_x_d(12, 2)

    asm.mov_imm64(13, 100_000_000)
    asm.cmp(12, 13)
    asm.b_cond("lt", "_f17_no_carry_lo")
    asm.movz(12, 0)
    asm.add_imm(11, 11, 1)
    asm.label("_f17_no_carry_lo")

    asm.mov_imm64(14, 1_000_000_000)
    asm.cmp(11, 14)
    asm.b_cond("lt", "_f17_no_carry_hi")
    asm.mov(11, 13)
    asm.add_imm(10, 10, 1)
    asm.label("_f17_no_carry_hi")

    # Intentional ADD X14, SP, #0 (1 of 2 allowed stack-buffer mov x*, sp)
    asm.mov(14, SP)
    asm.cbz(9, "_f17_skip_sign")
    asm.movz(7, 45)
    asm.strb_post(7, 14, 1)
    asm.label("_f17_skip_sign")

    asm.udiv(6, 11, 13)
    asm.msub(11, 6, 13, 11)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.movz(7, 46)
    asm.strb_post(7, 14, 1)

    asm.add_imm(5, 14, 8)
    asm.movz(15, 10)
    asm.movz(8, 8)
    asm.label("_f17_hi_loop")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(5, 5, 1)
    asm.strb(7, 5, 0)
    asm.mov(11, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_f17_hi_loop")
    asm.add_imm(14, 14, 8)

    asm.add_imm(5, 14, 8)
    asm.movz(8, 8)
    asm.label("_f17_lo_loop")
    asm.udiv(6, 12, 15)
    asm.msub(7, 6, 15, 12)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(5, 5, 1)
    asm.strb(7, 5, 0)
    asm.mov(12, 6)
    asm.subs_imm(8, 8, 1)
    asm.b_cond("ne", "_f17_lo_loop")
    asm.add_imm(14, 14, 8)

    asm.movz(7, 101)
    asm.strb_post(7, 14, 1)
    asm.movz(7, 43)
    asm.cmp_imm(10, 0)
    asm.b_cond("ge", "_f17_exp_pos")
    asm.movz(7, 45)
    asm.neg(10, 10)
    asm.label("_f17_exp_pos")
    asm.strb_post(7, 14, 1)

    asm.cmp_imm(10, 100)
    asm.b_cond("lt", "_f17_exp2")
    asm.movz(15, 100)
    asm.udiv(6, 10, 15)
    asm.msub(10, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.strb_post(6, 14, 1)
    asm.label("_f17_exp2")
    asm.movz(15, 10)
    asm.udiv(6, 10, 15)
    asm.msub(7, 6, 15, 10)
    asm.add_imm(6, 6, 48)
    asm.add_imm(7, 7, 48)
    asm.strb_post(6, 14, 1)
    asm.strb_post(7, 14, 1)

    # Intentional ADD X1, SP, #0 (2 of 2 allowed stack-buffer mov x*, sp)
    asm.mov(1, SP)
    asm.sub(2, 14, 1)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)

    asm.add_imm(SP, SP, 64)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_check_finite_array_subroutine(asm: Arm64Asm) -> None:
    """_check_finite_f64(x0=ptr, x1=count): exit(2) if any FP64 element is NaN/Inf."""
    asm.label("_check_finite_f64")
    asm.label("_cf_loop")
    asm.cbz(1, "_cf_ok")
    asm.ldr(2, 0, 0)
    asm.ubfx(3, 2, 52, 11)
    asm.cmp_imm(3, 0x7FF)
    asm.b_cond("ne", "_cf_next")
    emit_exit(asm, 2)
    asm.label("_cf_next")
    asm.add_imm(0, 0, 8)
    asm.sub_imm(1, 1, 1)
    asm.b("_cf_loop")
    asm.label("_cf_ok")
    asm.ret()


def build_dml_arm64(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Shared FP64 constants
    asm.add_f64_const("_c_one", 1.0)
    asm.add_f64_const("_c_eps14", 1e-14)
    asm.add_f64_const("_c_1000", 1000.0)
    asm.add_f64_const("_c_1p96", 1.96)
    asm.add_f64_const("_c_q25", 0.25)
    asm.add_f64_const("_c_q50", 0.50)
    asm.add_f64_const("_c_q75", 0.75)
    asm.add_f64_const("_c_q90", 0.90)
    asm.add_f64_const("_c_q95", 0.95)
    asm.add_f64_const("_c_q99", 0.99)
    asm.add_rodata("_str_eq", b"=", align=4)
    asm.add_rodata("_str_nl", b"\n", align=4)

    # ---------------- Entry Point (LC_MAIN): x0 = argc, x1 = argv ----------------
    asm.mov(20, 0)  # save argc
    asm.mov(21, 1)  # save argv
    asm.cmp_imm(20, 2)
    asm.b_cond("hs", "_argc_ok")
    emit_exit(asm, 1)
    asm.label("_argc_ok")

    # Allocate 16 KiB state page via anonymous SYS_mmap (checked carry flag, exit 3)
    asm.mov_imm64(1, 16384)
    emit_mmap_anon(asm, 1, ST, err_code=3)
    asm.str(20, ST, OFF_ARGC)
    asm.str(21, ST, OFF_ARGV)

    # Open & mmap input DML1 file (min_size = 96)
    asm.ldr(0, 21, 8)  # argv[1]
    asm.movz(1, 96)
    asm.bl("_open_mmap_ro")
    asm.str(0, ST, OFF_IN_BASE)
    asm.str(1, ST, OFF_IN_SIZE)
    asm.mov(20, 0)  # x20 = in_base
    asm.mov(21, 1)  # x21 = in_size

    # Parse & validate 96-byte DML1 header
    asm.ldr(2, 20, 0x00)
    asm.mov_imm64(3, DML1_MAGIC)
    asm.cmp(2, 3)
    asm.b_cond("eq", "_hdr_magic_ok")
    emit_exit(asm, 2)
    asm.label("_hdr_magic_ok")

    # Load header integers & store in ST
    hdr_fields = [
        (0x08, OFF_N, 2, 1_000_000),
        (0x10, OFF_P, 1, 4096),
        (0x18, OFF_K, 2, 64),
        (0x20, OFF_G, 1, 128),
        (0x28, OFF_S, 1, 500),
        (0x30, OFF_B, 1, 100_000),
        (0x38, OFF_MAX_ITER, 1, 1_000_000),
    ]
    for src_off, st_off, lo_b, hi_b in hdr_fields:
        asm.ldr(2, 20, src_off)
        asm.str(2, ST, st_off)
        asm.mov_imm64(3, lo_b)
        asm.cmp(2, 3)
        asm.b_cond("hs", f"_hb_lo_{st_off}")
        emit_exit(asm, 2)
        asm.label(f"_hb_lo_{st_off}")
        asm.mov_imm64(3, hi_b)
        asm.cmp(2, 3)
        asm.b_cond("ls", f"_hb_hi_{st_off}")
        emit_exit(asm, 2)
        asm.label(f"_hb_hi_{st_off}")

    # Check N >= K
    asm.ldr(2, ST, OFF_N)
    asm.ldr(3, ST, OFF_K)
    asm.cmp(2, 3)
    asm.b_cond("hs", "_hdr_nk_ok")
    emit_exit(asm, 2)
    asm.label("_hdr_nk_ok")

    # main_g < G
    asm.ldr(2, 20, 0x40)
    asm.str(2, ST, OFF_MAIN_G)
    asm.ldr(3, ST, OFF_G)
    asm.cmp(2, 3)
    asm.b_cond("lo", "_hdr_mg_ok")
    emit_exit(asm, 2)
    asm.label("_hdr_mg_ok")

    # boot_seed
    asm.ldr(2, 20, 0x48)
    asm.str(2, ST, OFF_BOOT_SEED)

    # Validate l1_ratio finite and in [0.0, 1.0]
    asm.ldr(2, 20, 0x50)
    asm.str(2, ST, OFF_L1_RATIO)
    asm.ubfx(3, 2, 52, 11)
    asm.cmp_imm(3, 0x7FF)
    asm.b_cond("ne", "_hdr_l1_fin")
    emit_exit(asm, 2)
    asm.label("_hdr_l1_fin")
    asm.ldr_d(0, ST, OFF_L1_RATIO)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_hdr_l1_ge0")
    emit_exit(asm, 2)
    asm.label("_hdr_l1_ge0")
    asm.ldr_d_lit(1, "_c_one")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_hdr_l1_le1")
    emit_exit(asm, 2)
    asm.label("_hdr_l1_le1")

    # Validate tol finite and > 0.0
    asm.ldr(2, 20, 0x58)
    asm.str(2, ST, OFF_TOL)
    asm.ubfx(3, 2, 52, 11)
    asm.cmp_imm(3, 0x7FF)
    asm.b_cond("ne", "_hdr_tol_fin")
    emit_exit(asm, 2)
    asm.label("_hdr_tol_fin")
    asm.ldr_d(0, ST, OFF_TOL)
    asm.fcmp_d_zero(0)
    asm.b_cond("gt", "_hdr_tol_gt0")
    emit_exit(asm, 2)
    asm.label("_hdr_tol_gt0")

    # Compute exact overflow-safe expected payload length & section pointers
    # Because N<=1e6, P<=4096, G<=128, S<=500, no intermediate can overflow 64-bit unsigned.
    asm.ldr(2, ST, OFF_N)
    asm.ldr(3, ST, OFF_P)
    asm.ldr(4, ST, OFF_G)
    asm.ldr(5, ST, OFF_S)

    asm.add_imm(6, 20, 96)  # y_in
    asm.str(6, ST, OFF_Y_IN)
    asm.add(6, 6, 2, shift_lsl=3)  # d_in
    asm.str(6, ST, OFF_D_IN)
    asm.add(6, 6, 2, shift_lsl=3)  # x_in
    asm.str(6, ST, OFF_X_IN)
    asm.mul(7, 2, 3)  # N * P
    asm.add(6, 6, 7, shift_lsl=3)  # lam_y
    asm.str(6, ST, OFF_LAM_Y)
    asm.add(6, 6, 4, shift_lsl=3)  # lam_d
    asm.str(6, ST, OFF_LAM_D)
    asm.add(6, 6, 4, shift_lsl=3)  # folds_all
    asm.str(6, ST, OFF_FOLDS_ALL)
    asm.mul(7, 5, 2)  # S * N
    asm.add(6, 6, 7)  # end_ptr
    asm.sub(6, 6, 20)  # expected_bytes
    asm.cmp(21, 6)
    asm.b_cond("eq", "_hdr_size_ok")  # Exact length match (rejects truncated & trailing bytes)
    emit_exit(asm, 2)
    asm.label("_hdr_size_ok")

    # Validate finite inputs: y_in, d_in, x_in, lam_y, lam_d
    asm.ldr(0, ST, OFF_Y_IN)
    asm.ldr(1, ST, OFF_N)
    asm.bl("_check_finite_f64")
    asm.ldr(0, ST, OFF_D_IN)
    asm.ldr(1, ST, OFF_N)
    asm.bl("_check_finite_f64")
    asm.ldr(0, ST, OFF_X_IN)
    asm.ldr(1, ST, OFF_N)
    asm.ldr(2, ST, OFF_P)
    asm.mul(1, 1, 2)
    asm.bl("_check_finite_f64")
    asm.ldr(0, ST, OFF_LAM_Y)
    asm.ldr(1, ST, OFF_G)
    asm.bl("_check_finite_f64")
    asm.ldr(0, ST, OFF_LAM_D)
    asm.ldr(1, ST, OFF_G)
    asm.bl("_check_finite_f64")

    # Validate lam_y[g] >= 0 and lam_d[g] >= 0
    asm.ldr(2, ST, OFF_LAM_Y)
    asm.ldr(3, ST, OFF_LAM_D)
    asm.ldr(4, ST, OFF_G)
    asm.movz(5, 0)
    asm.label("_val_lam_loop")
    asm.cmp(5, 4)
    asm.b_cond("hs", "_val_lam_done")
    asm.ldr_d_reg_lsl3(0, 2, 5)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_val_ly_ok")
    emit_exit(asm, 2)
    asm.label("_val_ly_ok")
    asm.ldr_d_reg_lsl3(0, 3, 5)
    asm.fcmp_d_zero(0)
    asm.b_cond("ge", "_val_ld_ok")
    emit_exit(asm, 2)
    asm.label("_val_ld_ok")
    asm.add_imm(5, 5, 1)
    asm.b("_val_lam_loop")
    asm.label("_val_lam_done")

    # Validate fold indices: 0 <= folds[s, i] < K AND 1 <= count[s, k] < N for all s, k
    asm.ldr(20, ST, OFF_FOLDS_ALL)
    asm.ldr(21, ST, OFF_N)
    asm.ldr(22, ST, OFF_K)
    asm.ldr(23, ST, OFF_S)
    asm.movz(24, 0)  # s = 0
    asm.label("_vf_s_loop")
    asm.cmp(24, 23)
    asm.b_cond("hs", "_vf_done")
    asm.add_imm(0, ST, OFF_FOLD_CNT)
    asm.lsl_imm(1, 22, 3)
    asm.bl("_zero_bytes")
    asm.mul(25, 24, 21)
    asm.add(25, 20, 25)  # fs = folds_all + s * N
    asm.add_imm(2, ST, OFF_FOLD_CNT)
    asm.movz(3, 0)  # i = 0
    asm.label("_vf_i_loop")
    asm.cmp(3, 21)
    asm.b_cond("hs", "_vf_chk_cnt")
    asm.ldrb_reg(4, 25, 3)
    asm.cmp(4, 22)
    asm.b_cond("lo", "_vf_idx_ok")
    emit_exit(asm, 2)
    asm.label("_vf_idx_ok")
    asm.ldr_reg_lsl3(5, 2, 4)
    asm.add_imm(5, 5, 1)
    asm.str_reg_lsl3(5, 2, 4)
    asm.add_imm(3, 3, 1)
    asm.b("_vf_i_loop")
    asm.label("_vf_chk_cnt")
    asm.movz(3, 0)  # k = 0
    asm.label("_vf_k_loop")
    asm.cmp(3, 22)
    asm.b_cond("hs", "_vf_s_next")
    asm.ldr_reg_lsl3(4, 2, 3)
    asm.cbnz(4, "_vf_k_nz")
    emit_exit(asm, 2)
    asm.label("_vf_k_nz")
    asm.cmp(4, 21)
    asm.b_cond("lo", "_vf_k_lt_n")
    emit_exit(asm, 2)
    asm.label("_vf_k_lt_n")
    asm.add_imm(3, 3, 1)
    asm.b("_vf_k_loop")
    asm.label("_vf_s_next")
    asm.add_imm(24, 24, 1)
    asm.b("_vf_s_loop")
    asm.label("_vf_done")

    # ---------------- Pre-allocate Single Contiguous Workspace Slab via SYS_mmap ----------------
    asm.ldr(20, ST, OFF_N)
    asm.ldr(21, ST, OFF_P)
    asm.ldr(22, ST, OFF_K)
    asm.ldr(23, ST, OFF_G)
    asm.ldr(24, ST, OFF_S)
    asm.ldr(25, ST, OFF_B)

    # P_pad = (P + 3) & ~3; N_pad = (N + 3) & ~3; N_val_cap = N + 4*K
    asm.add_imm(2, 21, 3)
    asm.lsr_imm(2, 2, 2)
    asm.lsl_imm(2, 2, 2)
    asm.str(2, ST, OFF_P_PAD)  # x2 = P_pad

    asm.add_imm(3, 20, 3)
    asm.lsr_imm(3, 3, 2)
    asm.lsl_imm(3, 3, 2)
    asm.str(3, ST, OFF_N_PAD)  # x3 = N_pad

    asm.add(4, 20, 22, shift_lsl=2)
    asm.str(4, ST, OFF_N_VAL_CAP)  # x4 = N_val_cap

    # Helper to bump-allocate aligned offsets in x26 (total slab size)
    # First pass computes offsets relative to slab_base (stored in ST[off]); then we mmap and add base!
    alloc_list = [
        (OFF_XC, lambda: (asm.mul(8, 20, 2), asm.lsl_imm(8, 8, 3))),
        (OFF_YC, lambda: asm.lsl_imm(8, 20, 3)),
        (OFF_DC, lambda: asm.lsl_imm(8, 20, 3)),
        (OFF_X_MEAN, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_XT_ALL, lambda: (asm.mul(8, 4, 2), asm.lsl_imm(8, 8, 3))),
        (OFF_Y_VAL_ALL, lambda: asm.lsl_imm(8, 4, 3)),
        (OFF_D_VAL_ALL, lambda: asm.lsl_imm(8, 4, 3)),
        (OFF_IDX_BUF, lambda: asm.lsl_imm(8, 4, 3)),
        (OFF_SXX_K, lambda: (asm.mul(8, 2, 2), asm.mul(8, 8, 22), asm.lsl_imm(8, 8, 3))),
        (OFF_SX_K, lambda: (asm.mul(8, 22, 2), asm.lsl_imm(8, 8, 3))),
        (OFF_SXY_K, lambda: (asm.mul(8, 22, 2), asm.lsl_imm(8, 8, 3))),
        (OFF_SXD_K, lambda: (asm.mul(8, 22, 2), asm.lsl_imm(8, 8, 3))),
        (OFF_SY_K, lambda: asm.lsl_imm(8, 22, 3)),
        (OFF_SD_K, lambda: asm.lsl_imm(8, 22, 3)),
        (OFF_SXX_TOT, lambda: (asm.mul(8, 2, 2), asm.lsl_imm(8, 8, 3))),
        (OFF_SX_TOT, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_SXY_TOT, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_SXD_TOT, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_GRAM_TR, lambda: (asm.mul(8, 2, 2), asm.lsl_imm(8, 8, 3))),
        (OFF_CY_TR, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_CD_TR, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_XBAR_TR, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_BETA_Y, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_BETA_D, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_BETA_Y_MAIN, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_BETA_D_MAIN, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_G_Y, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_G_D, lambda: asm.lsl_imm(8, 2, 3)),
        (OFF_ACTIVE, lambda: asm.mov(8, 2)),
        (OFF_YHAT_K, lambda: asm.lsl_imm(8, 4, 3)),
        (OFF_L_HAT_GRID, lambda: (asm.mul(8, 23, 20), asm.lsl_imm(8, 8, 3))),
        (OFF_M_HAT_GRID, lambda: (asm.mul(8, 23, 20), asm.lsl_imm(8, 8, 3))),
        (OFF_U_MAT, lambda: (asm.add_imm(8, 23, 1), asm.mul(8, 8, 3), asm.lsl_imm(8, 8, 3))),
        (OFF_XI_TILE, lambda: asm.lsl_imm(8, 3, 5)),  # 4 * N_pad * 8
        (OFF_M_BOOT, lambda: asm.lsl_imm(8, 25, 3)),
        (OFF_GRID_THETA, lambda: asm.lsl_imm(8, 23, 3)),
        (OFF_GRID_SE, lambda: asm.lsl_imm(8, 23, 3)),
        (OFF_GRID_RMSE_Y, lambda: asm.lsl_imm(8, 23, 3)),
        (OFF_GRID_RMSE_D, lambda: asm.lsl_imm(8, 23, 3)),
        # Keep split_thetas and split_ses CONTIGUOUS (zero gap!) for single _write_file call!
        (OFF_SPLIT_THETAS, lambda: asm.lsl_imm(8, 24, 3)),
    ]

    asm.movz(26, 0)  # cursor = 0
    for st_off, size_fn in alloc_list:
        asm.str(26, ST, st_off)
        size_fn()
        if st_off == OFF_SPLIT_THETAS:
            # Place split_ses immediately after split_thetas (no 64B gap!)
            asm.add(9, 26, 8)
            asm.str(9, ST, OFF_SPLIT_SES)
            asm.add(26, 9, 8)
            asm.add_imm(26, 26, 63)
            asm.lsr_imm(26, 26, 6)
            asm.lsl_imm(26, 26, 6)
        else:
            asm.add(26, 26, 8)
            asm.add_imm(26, 26, 63)
            asm.lsr_imm(26, 26, 6)
            asm.lsl_imm(26, 26, 6)

    asm.str(26, ST, OFF_SORT_BUF)
    asm.add(26, 26, 24, shift_lsl=3)
    asm.add_imm(26, 26, 4095)  # extra headroom

    emit_mmap_anon(asm, 26, 27, err_code=3)  # x27 = slab_base

    # Add slab_base to every workspace pointer in ST
    for st_off, _ in alloc_list:
        asm.ldr(8, ST, st_off)
        asm.add(8, 8, 27)
        asm.str(8, ST, st_off)
    for st_off in (OFF_SPLIT_SES, OFF_SORT_BUF):
        asm.ldr(8, ST, st_off)
        asm.add(8, 8, 27)
        asm.str(8, ST, st_off)

    # ==================== START HARDWARE COMPUTE TIMER (CNTVCT_EL0) ====================
    asm.mrs_cntvct(0)
    asm.str(0, ST, OFF_T0_TICKS)

    # 1. Full-sample centering of (X, y, d) -> (xc, yc, dc)
    asm.ldr(20, ST, OFF_N)
    asm.ldr(21, ST, OFF_P)
    asm.ldr(22, ST, OFF_P_PAD)
    asm.ldr(23, ST, OFF_Y_IN)
    asm.ldr(24, ST, OFF_D_IN)
    asm.ldr(25, ST, OFF_X_IN)
    asm.ldr(26, ST, OFF_X_MEAN)

    asm.movi_v16b(8, 0)  # y_mean
    asm.movi_v16b(9, 0)  # d_mean
    asm.movz(27, 0)  # i = 0
    asm.label("_cen_sum_i")
    asm.cmp(27, 20)
    asm.b_cond("hs", "_cen_sum_done")
    asm.ldr_d_reg_lsl3(0, 23, 27)
    asm.fadd_d(8, 8, 0)
    asm.ldr_d_reg_lsl3(0, 24, 27)
    asm.fadd_d(9, 9, 0)
    asm.mul(2, 27, 21)
    asm.add(2, 25, 2, shift_lsl=3)
    asm.movz(3, 0)
    asm.label("_cen_sum_j")
    asm.cmp(3, 21)
    asm.b_cond("hs", "_cen_sum_i_next")
    asm.ldr_d_post(0, 2, 8)
    asm.ldr_d_reg_lsl3(1, 26, 3)
    asm.fadd_d(1, 1, 0)
    asm.str_d_reg_lsl3(1, 26, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_cen_sum_j")
    asm.label("_cen_sum_i_next")
    asm.add_imm(27, 27, 1)
    asm.b("_cen_sum_i")
    asm.label("_cen_sum_done")

    asm.ucvtf_d_x(0, 20)
    asm.ldr_d_lit(1, "_c_one")
    asm.fdiv_d(10, 1, 0)  # inv_n
    asm.fmul_d(8, 8, 10)  # y_mean
    asm.fmul_d(9, 9, 10)  # d_mean
    asm.movz(3, 0)
    asm.label("_cen_xm_div")
    asm.cmp(3, 21)
    asm.b_cond("hs", "_cen_xm_done")
    asm.ldr_d_reg_lsl3(0, 26, 3)
    asm.fmul_d(0, 0, 10)
    asm.str_d_reg_lsl3(0, 26, 3)
    asm.add_imm(3, 3, 1)
    asm.b("_cen_xm_div")
    asm.label("_cen_xm_done")

    asm.ldr(27, ST, OFF_XC)
    asm.ldr(28, ST, OFF_YC)
    asm.ldr(10, ST, OFF_DC)
    asm.movz(4, 0)  # i = 0
    asm.label("_cen_sub_i")
    asm.cmp(4, 20)
    asm.b_cond("hs", "_cen_done")
    asm.ldr_d_reg_lsl3(0, 23, 4)
    asm.fsub_d(0, 0, 8)
    asm.str_d_reg_lsl3(0, 28, 4)
    asm.ldr_d_reg_lsl3(0, 24, 4)
    asm.fsub_d(0, 0, 9)
    asm.str_d_reg_lsl3(0, 10, 4)
    asm.mul(5, 4, 21)
    asm.add(5, 25, 5, shift_lsl=3)  # &x_in[i, 0]
    asm.mul(6, 4, 22)
    asm.add(6, 27, 6, shift_lsl=3)  # &xc[i, 0]
    asm.movz(7, 0)
    asm.label("_cen_sub_j")
    asm.cmp(7, 21)
    asm.b_cond("hs", "_cen_sub_i_next")
    asm.ldr_d_post(0, 5, 8)
    asm.ldr_d_reg_lsl3(1, 26, 7)
    asm.fsub_d(0, 0, 1)
    asm.str_d_post(0, 6, 8)
    asm.add_imm(7, 7, 1)
    asm.b("_cen_sub_j")
    asm.label("_cen_sub_i_next")
    asm.add_imm(4, 4, 1)
    asm.b("_cen_sub_i")
    asm.label("_cen_done")

    # 2. Phase 1 (Split 0): build fold stats + sum across K folds to form full-sample S_XX once
    asm.ldr(0, ST, OFF_FOLDS_ALL)
    asm.bl("_build_split_fold_stats")

    asm.ldr(20, ST, OFF_K)
    asm.ldr(21, ST, OFF_P_PAD)
    asm.mul(22, 21, 21)  # P_pad^2
    asm.movi_v16b(8, 0)  # sy_tot
    asm.movi_v16b(9, 0)  # sd_tot
    asm.movz(23, 0)  # k = 0
    asm.label("_tot_k_loop")
    asm.cmp(23, 20)
    asm.b_cond("hs", "_tot_k_done")
    asm.ldr(2, ST, OFF_SY_K)
    asm.ldr_d_reg_lsl3(0, 2, 23)
    asm.fadd_d(8, 8, 0)
    asm.ldr(2, ST, OFF_SD_K)
    asm.ldr_d_reg_lsl3(0, 2, 23)
    asm.fadd_d(9, 9, 0)

    # sxx_tot += sxx_k[k] via NEON _axpy_neon_4 with scale 1.0
    asm.ldr(0, ST, OFF_SXX_TOT)
    asm.mul(1, 23, 22)
    asm.ldr(2, ST, OFF_SXX_K)
    asm.add(1, 2, 1, shift_lsl=3)
    asm.mov(2, 22)
    asm.ldr_d_lit(0, "_c_one")
    asm.bl("_axpy_neon_4")

    # sx_tot, sxy_tot, sxd_tot += fold k
    for tot_off, k_off in ((OFF_SX_TOT, OFF_SX_K), (OFF_SXY_TOT, OFF_SXY_K), (OFF_SXD_TOT, OFF_SXD_K)):
        asm.ldr(0, ST, tot_off)
        asm.mul(1, 23, 21)
        asm.ldr(2, ST, k_off)
        asm.add(1, 2, 1, shift_lsl=3)
        asm.mov(2, 21)
        asm.ldr_d_lit(0, "_c_one")
        asm.bl("_axpy_neon_4")

    asm.add_imm(23, 23, 1)
    asm.b("_tot_k_loop")
    asm.label("_tot_k_done")
    asm.str_d(8, ST, OFF_SY_TOT)
    asm.str_d(9, ST, OFF_SD_TOT)

    # Phase 1 cross-fitting across K folds x G descending penalties (warm-started)
    asm.movz(23, 0)  # k = 0
    asm.label("_p1_k_loop")
    asm.ldr(20, ST, OFF_K)
    asm.cmp(23, 20)
    asm.b_cond("hs", "_p1_k_done")

    asm.mov(0, 23)
    asm.bl("_form_train_gram_and_rhs")

    asm.movz(24, 0)  # g = 0
    asm.label("_p1_g_loop")
    asm.ldr(21, ST, OFF_G)
    asm.cmp(24, 21)
    asm.b_cond("hs", "_p1_k_next")

    # Fit outcome equation y
    asm.ldr(0, ST, OFF_CY_TR)
    asm.ldr(1, ST, OFF_BETA_Y)
    asm.ldr(2, ST, OFF_G_Y)
    asm.cmp_imm(24, 0)
    asm.cset(3, "ne")  # warm = (g > 0)
    asm.ldr(4, ST, OFF_LAM_Y)
    asm.ldr_d_reg_lsl3(0, 4, 24)
    asm.bl("_cd_lasso_cov")
    asm.ldr(4, ST, OFF_TOTAL_CD_ITERS)
    asm.add(4, 4, 0)
    asm.str(4, ST, OFF_TOTAL_CD_ITERS)

    # Predict out-of-fold l_hat_grid[g, idx_k[t]]
    asm.mov(0, 23)
    asm.ldr(1, ST, OFF_BETA_Y)
    asm.ldr_d(0, ST, OFF_YBAR_TR)
    asm.bl("_predict_val_sparse")

    asm.ldr(2, ST, OFF_N)
    asm.mul(3, 24, 2)
    asm.ldr(4, ST, OFF_L_HAT_GRID)
    asm.add(4, 4, 3, shift_lsl=3)  # lh_g
    asm.add_imm(5, ST, OFF_FOLD_OFF)
    asm.ldr_reg_lsl3(6, 5, 23)
    asm.ldr(7, ST, OFF_IDX_BUF)
    asm.add(7, 7, 6, shift_lsl=3)  # idx_k
    asm.add_imm(5, ST, OFF_FOLD_CNT)
    asm.ldr_reg_lsl3(8, 5, 23)  # nk
    asm.ldr(9, ST, OFF_YHAT_K)
    asm.movz(10, 0)
    asm.label("_p1_sc_y")
    asm.cmp(10, 8)
    asm.b_cond("hs", "_p1_sc_y_done")
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.ldr_reg_lsl3(11, 7, 10)
    asm.str_d_reg_lsl3(0, 4, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_p1_sc_y")
    asm.label("_p1_sc_y_done")

    # Fit treatment equation d
    asm.ldr(0, ST, OFF_CD_TR)
    asm.ldr(1, ST, OFF_BETA_D)
    asm.ldr(2, ST, OFF_G_D)
    asm.cmp_imm(24, 0)
    asm.cset(3, "ne")
    asm.ldr(4, ST, OFF_LAM_D)
    asm.ldr_d_reg_lsl3(0, 4, 24)
    asm.bl("_cd_lasso_cov")
    asm.ldr(4, ST, OFF_TOTAL_CD_ITERS)
    asm.add(4, 4, 0)
    asm.str(4, ST, OFF_TOTAL_CD_ITERS)

    asm.mov(0, 23)
    asm.ldr(1, ST, OFF_BETA_D)
    asm.ldr_d(0, ST, OFF_DBAR_TR)
    asm.bl("_predict_val_sparse")

    asm.ldr(2, ST, OFF_N)
    asm.mul(3, 24, 2)
    asm.ldr(4, ST, OFF_M_HAT_GRID)
    asm.add(4, 4, 3, shift_lsl=3)
    asm.add_imm(5, ST, OFF_FOLD_OFF)
    asm.ldr_reg_lsl3(6, 5, 23)
    asm.ldr(7, ST, OFF_IDX_BUF)
    asm.add(7, 7, 6, shift_lsl=3)
    asm.add_imm(5, ST, OFF_FOLD_CNT)
    asm.ldr_reg_lsl3(8, 5, 23)
    asm.ldr(9, ST, OFF_YHAT_K)
    asm.movz(10, 0)
    asm.label("_p1_sc_d")
    asm.cmp(10, 8)
    asm.b_cond("hs", "_p1_sc_d_done")
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.ldr_reg_lsl3(11, 7, 10)
    asm.str_d_reg_lsl3(0, 4, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_p1_sc_d")
    asm.label("_p1_sc_d_done")

    # Save k==0, g==main_g coefficients to warm-start S repeated splits
    asm.cbnz(23, "_p1_g_next")
    asm.ldr(4, ST, OFF_MAIN_G)
    asm.cmp(24, 4)
    asm.b_cond("ne", "_p1_g_next")
    asm.ldr(0, ST, OFF_BETA_Y_MAIN)
    asm.ldr(1, ST, OFF_BETA_Y)
    asm.ldr(2, ST, OFF_P_PAD)
    asm.bl("_copy_f64")
    asm.ldr(0, ST, OFF_BETA_D_MAIN)
    asm.ldr(1, ST, OFF_BETA_D)
    asm.ldr(2, ST, OFF_P_PAD)
    asm.bl("_copy_f64")

    asm.label("_p1_g_next")
    asm.add_imm(24, 24, 1)
    asm.b("_p1_g_loop")
    asm.label("_p1_k_next")
    asm.add_imm(23, 23, 1)
    asm.b("_p1_k_loop")
    asm.label("_p1_k_done")

    # Compute PLR score across all G grid points + CV best indices
    asm.movz(24, 0)  # g = 0
    asm.movz(25, 0)  # cv_best_y = 0
    asm.movz(26, 0)  # cv_best_d = 0
    asm.label("_p1_score_loop")
    asm.ldr(21, ST, OFF_G)
    asm.cmp(24, 21)
    asm.b_cond("hs", "_p1_score_done")

    asm.ldr(2, ST, OFF_N)
    asm.mul(3, 24, 2)
    asm.ldr(0, ST, OFF_L_HAT_GRID)
    asm.add(0, 0, 3, shift_lsl=3)
    asm.ldr(1, ST, OFF_M_HAT_GRID)
    asm.add(1, 1, 3, shift_lsl=3)
    asm.ldr(4, ST, OFF_N_PAD)
    asm.mul(5, 24, 4)
    asm.ldr(2, ST, OFF_U_MAT)
    asm.add(2, 2, 5, shift_lsl=3)
    asm.bl("_compute_plr_score")

    asm.ldr_d(0, ST, OFF_TMP_THETA)
    asm.ldr(4, ST, OFF_GRID_THETA)
    asm.str_d_reg_lsl3(0, 4, 24)
    asm.ldr_d(0, ST, OFF_TMP_SE)
    asm.ldr(4, ST, OFF_GRID_SE)
    asm.str_d_reg_lsl3(0, 4, 24)
    asm.ldr_d(0, ST, OFF_TMP_RMSE_Y)
    asm.ldr(4, ST, OFF_GRID_RMSE_Y)
    asm.str_d_reg_lsl3(0, 4, 24)
    asm.ldr_d_reg_lsl3(1, 4, 25)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_p1_cvy_keep")
    asm.mov(25, 24)
    asm.label("_p1_cvy_keep")

    asm.ldr_d(0, ST, OFF_TMP_RMSE_D)
    asm.ldr(4, ST, OFF_GRID_RMSE_D)
    asm.str_d_reg_lsl3(0, 4, 24)
    asm.ldr_d_reg_lsl3(1, 4, 26)
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_p1_cvd_keep")
    asm.mov(26, 24)
    asm.label("_p1_cvd_keep")

    asm.add_imm(24, 24, 1)
    asm.b("_p1_score_loop")
    asm.label("_p1_score_done")
    asm.str(25, ST, OFF_CV_BEST_Y)
    asm.str(26, ST, OFF_CV_BEST_D)

    # 3. Phase 2: Simultaneous Multiplier Bootstrap (B draws, 4 draws/tile via 2x4 NEON GEMM)
    asm.ldr(0, ST, OFF_BOOT_SEED)
    asm.str(0, ST, OFF_RNG_STATE)
    asm.ldr(20, ST, OFF_B)
    asm.ldr(21, ST, OFF_N)
    asm.ldr(22, ST, OFF_N_PAD)
    asm.add_imm(23, 21, 63)
    asm.lsr_imm(23, 23, 6)  # x23 = n_words = (N + 63) // 64

    asm.movz(24, 0)  # b0 = 0
    asm.label("_boot_tile_loop")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_boot_tile_done")

    # b_cnt = min(4, B - b0)
    asm.sub(25, 20, 24)
    asm.cmp_imm(25, 4)
    asm.b_cond("ls", "_boot_bcnt_ok")
    asm.movz(25, 4)
    asm.label("_boot_bcnt_ok")

    # Generate b_cnt Rademacher vectors into xi_tile via exact SplitMix64
    asm.ldr(26, ST, OFF_RNG_STATE)
    asm.mov_imm64(27, 0x9E3779B97F4A7C15)
    asm.mov_imm64(28, 0xBF58476D1CE4E5B9)
    asm.mov_imm64(15, 0x94D049BB133111EB)
    asm.mov_imm64(8, 0xBFF0000000000000)  # IEEE-754 -1.0 bits (XOR bit 63 -> +1.0)
    asm.movi_v16b(5, 0)  # 0.0

    asm.movz(10, 0)  # r = 0
    asm.label("_boot_r_loop")
    asm.cmp(10, 25)
    asm.b_cond("hs", "_boot_r_pad")

    asm.mul(11, 10, 22)
    asm.ldr(12, ST, OFF_XI_TILE)
    asm.add(12, 12, 11, shift_lsl=3)  # xi_ptr
    asm.movz(13, 0)  # i = 0
    asm.movz(14, 0)  # w = 0
    asm.label("_boot_w_loop")
    asm.cmp(14, 23)
    asm.b_cond("hs", "_boot_tail_zero")

    # SplitMix64 step
    asm.add(26, 26, 27)
    asm.eor_reg_lsr(0, 26, 26, 30)
    asm.mul(0, 0, 28)
    asm.eor_reg_lsr(0, 0, 0, 27)
    asm.mul(0, 0, 15)
    asm.eor_reg_lsr(0, 0, 0, 31)  # x0 = bits

    # lim = min(64, N - i)
    asm.sub(1, 21, 13)
    asm.cmp_imm(1, 64)
    asm.b_cond("ls", "_boot_lim_ok")
    asm.movz(1, 64)
    asm.label("_boot_lim_ok")

    # Branchless Rademacher bit unpacking: 0xBFF0... ^ (bit << 63) -> exact IEEE-754 -1.0 / +1.0
    # Eliminates ~9.9M 50%-mispredicted tbnz branches across B * N = 19.83M SplitMix64 bits.
    asm.add(13, 13, 1)
    asm.cmp_imm(1, 64)
    asm.b_cond("ne", "_boot_bit_tail")
    asm.movz(9, 16)
    asm.label("_boot_bit_4")
    asm.eor_reg(2, 8, 0, shift_lsl=63)
    asm.lsr_imm(0, 0, 1)
    asm.eor_reg(3, 8, 0, shift_lsl=63)
    asm.lsr_imm(0, 0, 1)
    asm.stp_post(2, 3, 12, 16)
    asm.eor_reg(2, 8, 0, shift_lsl=63)
    asm.lsr_imm(0, 0, 1)
    asm.eor_reg(3, 8, 0, shift_lsl=63)
    asm.lsr_imm(0, 0, 1)
    asm.stp_post(2, 3, 12, 16)
    asm.subs_imm(9, 9, 1)
    asm.b_cond("ne", "_boot_bit_4")
    asm.b("_boot_w_next")

    asm.label("_boot_bit_tail")
    asm.cbz(1, "_boot_w_next")
    asm.label("_boot_bit_loop")
    asm.eor_reg(2, 8, 0, shift_lsl=63)
    asm.lsr_imm(0, 0, 1)
    asm.str(2, 12, 0)
    asm.add_imm(12, 12, 8)
    asm.subs_imm(1, 1, 1)
    asm.b_cond("ne", "_boot_bit_loop")

    asm.label("_boot_w_next")
    asm.add_imm(14, 14, 1)
    asm.b("_boot_w_loop")

    asm.label("_boot_tail_zero")
    asm.cmp(13, 22)
    asm.b_cond("hs", "_boot_r_next")
    asm.str_d_post(5, 12, 8)
    asm.add_imm(13, 13, 1)
    asm.b("_boot_tail_zero")

    asm.label("_boot_r_next")
    asm.add_imm(10, 10, 1)
    asm.b("_boot_r_loop")

    asm.label("_boot_r_pad")
    asm.str(26, ST, OFF_RNG_STATE)
    # Zero unused tile rows r = b_cnt .. 3
    asm.label("_boot_rp_loop")
    asm.cmp_imm(10, 4)
    asm.b_cond("hs", "_boot_run_gemm")
    asm.mul(11, 10, 22)
    asm.ldr(0, ST, OFF_XI_TILE)
    asm.add(0, 0, 11, shift_lsl=3)
    asm.lsl_imm(1, 22, 3)
    asm.bl("_zero_bytes")
    asm.add_imm(10, 10, 1)
    asm.b("_boot_rp_loop")

    asm.label("_boot_run_gemm")
    asm.bl("_boot_gemm_tile")  # returns max_abs[0..3] in d0..d3
    asm.ldr(4, ST, OFF_M_BOOT)
    asm.add(4, 4, 24, shift_lsl=3)
    # Store b_cnt results
    asm.str_d(0, 4, 0)
    asm.cmp_imm(25, 2)
    asm.b_cond("lo", "_boot_tile_next")
    asm.str_d(1, 4, 8)
    asm.cmp_imm(25, 3)
    asm.b_cond("lo", "_boot_tile_next")
    asm.str_d(2, 4, 16)
    asm.cmp_imm(25, 4)
    asm.b_cond("lo", "_boot_tile_next")
    asm.str_d(3, 4, 24)

    asm.label("_boot_tile_next")
    asm.add_imm(24, 24, 4)
    asm.b("_boot_tile_loop")
    asm.label("_boot_tile_done")

    # Heapsort m_boot and extract 90%, 95%, 99% simultaneous critical values
    asm.ldr(0, ST, OFF_M_BOOT)
    asm.ldr(1, ST, OFF_B)
    asm.bl("_heapsort_f64")
    for q_lit, out_off in (("_c_q90", OFF_BOOT_CRIT_90), ("_c_q95", OFF_BOOT_CRIT_95), ("_c_q99", OFF_BOOT_CRIT_99)):
        asm.ldr(0, ST, OFF_M_BOOT)
        asm.ldr(1, ST, OFF_B)
        asm.ldr_d_lit(0, q_lit)
        asm.bl("_sorted_quantile")
        asm.str_d(0, ST, out_off)

    # 4. Phase 3: Repeated Sample-Splitting DML (s = 0..S-1) at main_g
    asm.ldr(2, ST, OFF_MAIN_G)
    asm.ldr(3, ST, OFF_GRID_THETA)
    asm.ldr_d_reg_lsl3(0, 3, 2)
    asm.ldr(4, ST, OFF_SPLIT_THETAS)
    asm.str_d(0, 4, 0)
    asm.ldr(3, ST, OFF_GRID_SE)
    asm.ldr_d_reg_lsl3(0, 3, 2)
    asm.ldr(4, ST, OFF_SPLIT_SES)
    asm.str_d(0, 4, 0)

    asm.movz(24, 1)  # s = 1
    asm.label("_p3_s_loop")
    asm.ldr(20, ST, OFF_S)
    asm.cmp(24, 20)
    asm.b_cond("hs", "_p3_s_done")

    asm.ldr(2, ST, OFF_N)
    asm.mul(3, 24, 2)
    asm.ldr(0, ST, OFF_FOLDS_ALL)
    asm.add(0, 0, 3)
    asm.bl("_build_split_fold_stats")

    asm.movz(23, 0)  # k = 0
    asm.label("_p3_k_loop")
    asm.ldr(21, ST, OFF_K)
    asm.cmp(23, 21)
    asm.b_cond("hs", "_p3_k_done")

    asm.mov(0, 23)
    asm.bl("_form_train_gram_and_rhs")

    # Outcome equation warm-started from beta_y_main
    asm.ldr(0, ST, OFF_CY_TR)
    asm.ldr(1, ST, OFF_BETA_Y_MAIN)
    asm.ldr(2, ST, OFF_G_Y)
    asm.movz(3, 1)
    asm.ldr(4, ST, OFF_MAIN_G)
    asm.ldr(5, ST, OFF_LAM_Y)
    asm.ldr_d_reg_lsl3(0, 5, 4)
    asm.bl("_cd_lasso_cov")
    asm.ldr(4, ST, OFF_TOTAL_CD_ITERS)
    asm.add(4, 4, 0)
    asm.str(4, ST, OFF_TOTAL_CD_ITERS)

    asm.mov(0, 23)
    asm.ldr(1, ST, OFF_BETA_Y_MAIN)
    asm.ldr_d(0, ST, OFF_YBAR_TR)
    asm.bl("_predict_val_sparse")

    asm.ldr(4, ST, OFF_L_HAT_GRID)
    asm.add_imm(5, ST, OFF_FOLD_OFF)
    asm.ldr_reg_lsl3(6, 5, 23)
    asm.ldr(7, ST, OFF_IDX_BUF)
    asm.add(7, 7, 6, shift_lsl=3)
    asm.add_imm(5, ST, OFF_FOLD_CNT)
    asm.ldr_reg_lsl3(8, 5, 23)
    asm.ldr(9, ST, OFF_YHAT_K)
    asm.movz(10, 0)
    asm.label("_p3_sc_y")
    asm.cmp(10, 8)
    asm.b_cond("hs", "_p3_sc_y_done")
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.ldr_reg_lsl3(11, 7, 10)
    asm.str_d_reg_lsl3(0, 4, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_p3_sc_y")
    asm.label("_p3_sc_y_done")

    # Treatment equation warm-started from beta_d_main
    asm.ldr(0, ST, OFF_CD_TR)
    asm.ldr(1, ST, OFF_BETA_D_MAIN)
    asm.ldr(2, ST, OFF_G_D)
    asm.movz(3, 1)
    asm.ldr(4, ST, OFF_MAIN_G)
    asm.ldr(5, ST, OFF_LAM_D)
    asm.ldr_d_reg_lsl3(0, 5, 4)
    asm.bl("_cd_lasso_cov")
    asm.ldr(4, ST, OFF_TOTAL_CD_ITERS)
    asm.add(4, 4, 0)
    asm.str(4, ST, OFF_TOTAL_CD_ITERS)

    asm.mov(0, 23)
    asm.ldr(1, ST, OFF_BETA_D_MAIN)
    asm.ldr_d(0, ST, OFF_DBAR_TR)
    asm.bl("_predict_val_sparse")

    asm.ldr(4, ST, OFF_M_HAT_GRID)
    asm.add_imm(5, ST, OFF_FOLD_OFF)
    asm.ldr_reg_lsl3(6, 5, 23)
    asm.ldr(7, ST, OFF_IDX_BUF)
    asm.add(7, 7, 6, shift_lsl=3)
    asm.add_imm(5, ST, OFF_FOLD_CNT)
    asm.ldr_reg_lsl3(8, 5, 23)
    asm.ldr(9, ST, OFF_YHAT_K)
    asm.movz(10, 0)
    asm.label("_p3_sc_d")
    asm.cmp(10, 8)
    asm.b_cond("hs", "_p3_sc_d_done")
    asm.ldr_d_reg_lsl3(0, 9, 10)
    asm.ldr_reg_lsl3(11, 7, 10)
    asm.str_d_reg_lsl3(0, 4, 11)
    asm.add_imm(10, 10, 1)
    asm.b("_p3_sc_d")
    asm.label("_p3_sc_d_done")

    asm.add_imm(23, 23, 1)
    asm.b("_p3_k_loop")
    asm.label("_p3_k_done")

    asm.ldr(0, ST, OFF_L_HAT_GRID)
    asm.ldr(1, ST, OFF_M_HAT_GRID)
    asm.movz(2, 0)
    asm.bl("_compute_plr_score")
    asm.ldr_d(0, ST, OFF_TMP_THETA)
    asm.ldr(3, ST, OFF_SPLIT_THETAS)
    asm.str_d_reg_lsl3(0, 3, 24)
    asm.ldr_d(0, ST, OFF_TMP_SE)
    asm.ldr(3, ST, OFF_SPLIT_SES)
    asm.str_d_reg_lsl3(0, 3, 24)

    asm.add_imm(24, 24, 1)
    asm.b("_p3_s_loop")
    asm.label("_p3_s_done")

    # 5. Aggregate across S splits: median, mean, min, max, q25, q75, CCDDHNR Def 3.3 Eq(3.14) SE, DoubleML SE
    asm.ldr(20, ST, OFF_S)
    asm.ldr(21, ST, OFF_SPLIT_THETAS)
    asm.ldr(22, ST, OFF_SPLIT_SES)
    asm.ldr(23, ST, OFF_SORT_BUF)

    asm.movi_v16b(8, 0)  # sum_theta
    asm.movz(24, 0)
    asm.label("_agg_cp")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_agg_cp_done")
    asm.ldr_d_reg_lsl3(0, 21, 24)
    asm.str_d_reg_lsl3(0, 23, 24)
    asm.fadd_d(8, 8, 0)
    asm.add_imm(24, 24, 1)
    asm.b("_agg_cp")
    asm.label("_agg_cp_done")

    asm.ucvtf_d_x(0, 20)
    asm.fdiv_d(8, 8, 0)
    asm.str_d(8, ST, OFF_THETA_MEAN)

    asm.mov(0, 23)
    asm.mov(1, 20)
    asm.bl("_heapsort_f64")

    asm.ldr_d(0, 23, 0)
    asm.str_d(0, ST, OFF_THETA_MIN)
    asm.sub_imm(2, 20, 1)
    asm.ldr_d_reg_lsl3(0, 23, 2)
    asm.str_d(0, ST, OFF_THETA_MAX)

    for q_lit, out_off in (("_c_q25", OFF_THETA_Q25), ("_c_q50", OFF_THETA_MED), ("_c_q75", OFF_THETA_Q75)):
        asm.mov(0, 23)
        asm.mov(1, 20)
        asm.ldr_d_lit(0, q_lit)
        asm.bl("_sorted_quantile")
        asm.str_d(0, ST, out_off)

    # CCDDHNR Definition 3.3, Eq. (3.14): sqrt(median(se_s^2 + (theta_s - theta_med)^2))
    asm.ldr_d(8, ST, OFF_THETA_MED)
    asm.movz(24, 0)
    asm.label("_agg_cc")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_agg_cc_done")
    asm.ldr_d_reg_lsl3(0, 21, 24)
    asm.fsub_d(0, 0, 8)
    asm.fmul_d(0, 0, 0)
    asm.ldr_d_reg_lsl3(1, 22, 24)
    asm.fmadd_d(0, 1, 1, 0)
    asm.str_d_reg_lsl3(0, 23, 24)
    asm.add_imm(24, 24, 1)
    asm.b("_agg_cc")
    asm.label("_agg_cc_done")
    asm.mov(0, 23)
    asm.mov(1, 20)
    asm.bl("_heapsort_f64")
    asm.mov(0, 23)
    asm.mov(1, 20)
    asm.ldr_d_lit(0, "_c_q50")
    asm.bl("_sorted_quantile")
    asm.fsqrt_d(0, 0)
    asm.str_d(0, ST, OFF_SE_MED_CC)

    # DoubleML _aggregate_coefs_and_ses: (median(theta_s + 1.96 * se_s) - theta_med) / 1.96
    asm.ldr_d_lit(9, "_c_1p96")
    asm.movz(24, 0)
    asm.label("_agg_dml")
    asm.cmp(24, 20)
    asm.b_cond("hs", "_agg_dml_done")
    asm.ldr_d_reg_lsl3(0, 21, 24)
    asm.ldr_d_reg_lsl3(1, 22, 24)
    asm.fmadd_d(0, 9, 1, 0)
    asm.str_d_reg_lsl3(0, 23, 24)
    asm.add_imm(24, 24, 1)
    asm.b("_agg_dml")
    asm.label("_agg_dml_done")
    asm.mov(0, 23)
    asm.mov(1, 20)
    asm.bl("_heapsort_f64")
    asm.mov(0, 23)
    asm.mov(1, 20)
    asm.ldr_d_lit(0, "_c_q50")
    asm.bl("_sorted_quantile")
    asm.fsub_d(0, 0, 8)
    asm.fdiv_d(0, 0, 9)
    asm.str_d(0, ST, OFF_SE_MED_DML)

    # ==================== STOP HARDWARE COMPUTE TIMER ====================
    asm.mrs_cntvct(0)
    asm.str(0, ST, OFF_T1_TICKS)
    asm.ldr(1, ST, OFF_T0_TICKS)
    asm.sub(0, 0, 1)
    asm.ucvtf_d_x(0, 0)
    asm.ldr_d_lit(1, "_c_1000")
    asm.fmul_d(0, 0, 1)
    asm.mrs_cntfrq(2)
    asm.ucvtf_d_x(2, 2)
    asm.fdiv_d(0, 0, 2)
    asm.str_d(0, ST, OFF_COMPUTE_MS)

    # Optional argv[2]: write [split_thetas[S], split_ses[S]] contiguous binary file
    asm.ldr(2, ST, OFF_ARGC)
    asm.cmp_imm(2, 3)
    asm.b_cond("lo", "_skip_write_splits")
    asm.ldr(3, ST, OFF_ARGV)
    asm.ldr(0, 3, 16)  # argv[2]
    asm.ldr(1, ST, OFF_SPLIT_THETAS)
    asm.ldr(2, ST, OFF_S)
    asm.lsl_imm(2, 2, 4)  # 2 * S * 8 bytes
    asm.bl("_write_file")
    asm.label("_skip_write_splits")

    # ---------------- Print Structured Key=Value Output to stdout ----------------
    def emit_kv_u64(key: str, st_off: int) -> None:
        emit_write_literal(asm, f"_k_{key}", f"{key}=".encode("ascii"))
        asm.ldr(0, ST, st_off)
        asm.bl("_print_u64")
        emit_write_literal(asm, f"_nl_{key}", b"\n")

    def emit_kv_f64(key: str, st_off: int) -> None:
        emit_write_literal(asm, f"_k_{key}", f"{key}=".encode("ascii"))
        asm.ldr_d(0, ST, st_off)
        asm.bl("_print_f64_17")
        emit_write_literal(asm, f"_nl_{key}", b"\n")

    emit_kv_u64("n", OFF_N)
    emit_kv_u64("p", OFF_P)
    emit_kv_u64("k", OFF_K)
    emit_kv_u64("g", OFF_G)
    emit_kv_u64("s", OFF_S)
    emit_kv_u64("b", OFF_B)
    emit_kv_u64("main_g", OFF_MAIN_G)
    emit_kv_u64("cv_best_y", OFF_CV_BEST_Y)
    emit_kv_u64("cv_best_d", OFF_CV_BEST_D)

    # Grid outputs g = 0..G-1
    asm.add_rodata("_k_gth", b"grid_theta_", align=4)
    asm.add_rodata("_k_gse", b"grid_se_", align=4)
    asm.add_rodata("_k_gry", b"grid_rmse_y_", align=4)
    asm.add_rodata("_k_grd", b"grid_rmse_d_", align=4)

    asm.movz(24, 0)
    asm.label("_pr_g_loop")
    asm.ldr(20, ST, OFF_G)
    asm.cmp(24, 20)
    asm.b_cond("hs", "_pr_g_done")

    for lbl, length, arr_off in (
        ("_k_gth", 11, OFF_GRID_THETA),
        ("_k_gse", 8, OFF_GRID_SE),
        ("_k_gry", 12, OFF_GRID_RMSE_Y),
        ("_k_grd", 12, OFF_GRID_RMSE_D),
    ):
        asm.movz(0, 1)
        asm.adr(1, lbl)
        asm.movz(2, length)
        asm.movz(16, SYS_WRITE)
        asm.svc(0x80)
        asm.mov(0, 24)
        asm.bl("_print_u64")
        asm.movz(0, 1)
        asm.adr(1, "_str_eq")
        asm.movz(2, 1)
        asm.movz(16, SYS_WRITE)
        asm.svc(0x80)
        asm.ldr(3, ST, arr_off)
        asm.ldr_d_reg_lsl3(0, 3, 24)
        asm.bl("_print_f64_17")
        asm.movz(0, 1)
        asm.adr(1, "_str_nl")
        asm.movz(2, 1)
        asm.movz(16, SYS_WRITE)
        asm.svc(0x80)

    asm.add_imm(24, 24, 1)
    asm.b("_pr_g_loop")
    asm.label("_pr_g_done")

    # split0_theta, split0_se
    emit_write_literal(asm, "_k_s0t", b"split0_theta=")
    asm.ldr(2, ST, OFF_MAIN_G)
    asm.ldr(3, ST, OFF_GRID_THETA)
    asm.ldr_d_reg_lsl3(0, 3, 2)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_nl_s0t", b"\n")

    emit_write_literal(asm, "_k_s0s", b"split0_se=")
    asm.ldr(2, ST, OFF_MAIN_G)
    asm.ldr(3, ST, OFF_GRID_SE)
    asm.ldr_d_reg_lsl3(0, 3, 2)
    asm.bl("_print_f64_17")
    emit_write_literal(asm, "_nl_s0s", b"\n")

    emit_kv_f64("boot_crit_90", OFF_BOOT_CRIT_90)
    emit_kv_f64("boot_crit_95", OFF_BOOT_CRIT_95)
    emit_kv_f64("boot_crit_99", OFF_BOOT_CRIT_99)
    emit_kv_f64("theta_med", OFF_THETA_MED)
    emit_kv_f64("se_med_ccddhnr", OFF_SE_MED_CC)
    emit_kv_f64("se_med_dml", OFF_SE_MED_DML)
    emit_kv_f64("theta_mean", OFF_THETA_MEAN)
    emit_kv_f64("theta_min", OFF_THETA_MIN)
    emit_kv_f64("theta_max", OFF_THETA_MAX)
    emit_kv_f64("theta_q25", OFF_THETA_Q25)
    emit_kv_f64("theta_q75", OFF_THETA_Q75)
    emit_kv_u64("total_cd_iters", OFF_TOTAL_CD_ITERS)
    emit_kv_f64("compute_ms", OFF_COMPUTE_MS)

    asm.movz(0, 0)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)

    # ---------------- Emit All Subroutines ----------------
    emit_zero_bytes_subroutine(asm)
    emit_copy_f64_subroutine(asm)
    emit_axpy_neon_4_subroutine(asm)
    emit_syrk_neon_2x4_subroutine(asm)
    emit_build_split_fold_stats_subroutine(asm)
    emit_form_train_gram_and_rhs_subroutine(asm)
    emit_cd_lasso_cov_subroutine(asm)
    emit_predict_val_sparse_subroutine(asm)
    emit_compute_plr_score_subroutine(asm)
    emit_heapsort_f64_subroutine(asm)
    emit_sorted_quantile_subroutine(asm)
    emit_boot_gemm_tile_subroutine(asm)
    emit_check_finite_array_subroutine(asm)
    emit_open_lseek_mmap_ro_subroutine(asm)
    emit_write_file_subroutine(asm)
    emit_print_f64_17_subroutine(asm)
    emit_print_u64_subroutine(asm)

    machine_bytes, code_len = asm.assemble()
    return emit_macho_arm64(machine_bytes, code_len, out_path, identifier="dml_arm64")


def main() -> None:
    out_path = ROOT / "dist" / "dml_arm64"
    meta = build_dml_arm64(out_path)
    print(
        f"Emitted {meta['binary']}: {meta['total_bytes']:,} bytes "
        f"({meta['instruction_count']:,} raw ARM64+NEON insns, {meta['rodata_bytes']:,} B rodata, "
        f"sha256={meta['sha256'][:16]}...)"
    )


if __name__ == "__main__":
    main()
