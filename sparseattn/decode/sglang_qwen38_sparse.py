"""SGLang Native Full-CUDA-Graph + EAGLE MTP (`q=4`) Sparse Attention Plugin for Qwen3.8-27B.

Module: `sparseattn.decode.sglang_qwen38_sparse`

Hooks the 16 Full-Attention layers (`layer_id in {3, 7, ..., 63}`, `is_nextn == False`) of `Qwen/Qwen3.8-27B`
in SGLang (`TP in {1, 2, 4}`) while preserving:
  - Frozen main weights (BF16 or block FP8) and BF16 KV cache (`--dtype bfloat16 --kv-cache-dtype bf16`),
  - 100% Untouched Dense Hopper FA3 on `EXTEND` / `DRAFT_EXTEND` (prefill dense + decode/verify sparse),
  - 100% Full CUDA Graph compatibility on BOTH `DECODE` (`q=1`) and EAGLE MTP `TARGET_VERIFY` (`q=4`, `topk=1`),
  - Zero host-device synchronization (`0` `.item()`, `0` CPU branches on sequence lengths, static buffers).

Key Hopper SM90 Optimizations over `vllm_qwen38_sparse.py`:
  1. **2-Kernel Fused Indexer Projection + Scatter**:
     Packs `[wq_slice; wk_full; ww_slice; wr_slice]` into ONE `[1176, 5120]` BF16 Tensor-Core GEMM (`TP=4`),
     followed by ONE fused Triton kernel `_sgl_indexer_norm_split_scatter_kernel` that performs `RMSNorm(iq)`,
     `LayerNorm(ik) + direct scatter into ik_pool[out_cache_loc]`, and `(iw, ir)` split (13 kernels -> 2!).
  2. **MTP `q=4` Shared-KV Causal `[24 x 256]` Tensor-Core Sparse GQA**:
     Pools the 4 verify tokens' Indexer scores in registers on a single `ik_pool` tile read, runs Hopper
     `FastPagedSelector` (`sr3` cluster Top-K) ONCE per `(req, kv_group)`, packs `(flat_slot << 20) | pos`,
     and executes `[BLOCK_M=32 (4 queries x 6 heads = 24 rows), BLOCK_N=64]` Split-KV Sparse GQA with exact
     per-row causal masking (`key_pos <= total_len - Q_PER_REQ + q_off`), sharing 1 KV HBM read across all
     4 MTP verify tokens (`24x` Tensor Core reuse!).
  3. **Unified Short + Long Sequence Handling Inside One Captured CUDA Graph**:
     Uses static `MAX_CTX_STRIDE` (`262144`); CTAs early-exit in `<0.2 us` past `total_len` or when
     `total_len <= K_BUDGET`, and `_sgl_sparse_gqa_d256_splitk_kernel` bounds loop iterations by
     `min(K_BUDGET, total_len)` so short requests compute exact dense attention without wasted iterations!

Activated via environment variables:
  - `SGLANG_QWEN38_SPARSE_CKPT`: path to `best_27b_indexer.pt`
  - `SGLANG_QWEN38_SPARSE_K`: integer Top-K budget (default `4096`)
  - `SGLANG_QWEN38_SPARSE_STATS_DIR`: optional directory for per-rank JSON telemetry
"""

from __future__ import annotations

import atexit
import ctypes
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.functional as F
import triton
import triton.language as tl


def _import_sibling_module(mod_name: str):
    """Import a sibling runtime module, reloading if `torch`/`triton` were swapped (e.g. CPU shim tests)."""
    mod = sys.modules.get(mod_name)
    if mod is None:
        return importlib.import_module(mod_name)
    if getattr(mod, "torch", None) is not torch or getattr(mod, "triton", None) is not triton:
        return importlib.reload(mod)
    return mod


def _reexport_kernel(kernel):
    """Bind a canonical Triton kernel from a sibling module onto its re-export symbol."""
    def _bind(_stub):
        return kernel

    return _bind


_native_fa3_gqa = _import_sibling_module("sparseattn.decode._native_fa3_gqa")
_induction_cursor_runtime = _import_sibling_module("sparseattn.decode._induction_cursor_runtime")


# ==============================================================================
# 1. Fused Triton Kernels (Indexer Norm+Scatter, q=1/q=4 Inkling Score, q=1/q=4 Causal Sparse GQA)
# ==============================================================================


_ACT_TO_ID = {
    "relu": 0,
    "mix_lse": 1,
    "identity": 2,
    "silu": 3,
    "lse": 4,
    "max": 5,
    "reglu": 6,
    "sqrelu": 7,
}


def _sgl_act_mode_to_wgmma_fp8_act(act_mode: int) -> int:
    """Map SGLang `_ACT_TO_ID` integer to `wgmma_p64_cuda` FP8 `act_mode` (`0=relu, 1=reglu, 2=sqrelu`)."""
    am = int(act_mode)
    if am == 6:
        return 1
    if am == 7:
        return 2
    return 0


def _build_rope_inv_freq(
    mode: str,
    rope_dim: int,
    theta: float = 5_000_000.0,
    max_wavelength: float = 2048.0,
    min_wavelength: float = 2.0 * 3.141592653589793,
) -> Tensor:
    if mode in ("none", "log_distance", "inkling") or rope_dim <= 0:
        return torch.empty(0, dtype=torch.float32)
    pairs = rope_dim // 2
    if mode in ("legacy", "pose_full"):
        return theta ** (-torch.arange(0, rope_dim, 2, dtype=torch.float32) / float(rope_dim))
    if mode == "high_freq":
        if pairs == 1:
            return torch.tensor([2.0 * 3.141592653589793 / max_wavelength], dtype=torch.float32)
        idx = torch.arange(pairs, dtype=torch.float32) / float(pairs - 1)
        wavelengths = min_wavelength * ((max_wavelength / min_wavelength) ** idx)
        return (2.0 * 3.141592653589793) / wavelengths
    raise ValueError(f"Unsupported Indexer rope_mode={mode!r}")


@triton.jit
def _compute_step_active_pos_kernel(
    RAW_SEQ_LENS,   # [BS] int32/int64
    TOTAL_LENS,     # [BS] int32/int64
    OUT_ACTIVE_POS, # [BS] int64
    OUT_TILE_PREFIX,# [BS + 1] int32 (used when WRITE_TILE_PREFIX == True)
    OUT_PAGE_PREFIX,# [BS + 1] int32 (used when WRITE_PAGE_PREFIX == True, 64-tok pages)
    BS,
    K_BUDGET,
    BLOCK_B: tl.constexpr,
    BLOCK_S: tl.constexpr = 128,
    WRITE_TILE_PREFIX: tl.constexpr = False,
    WRITE_PAGE_PREFIX: tl.constexpr = False,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
):
    offs = tl.arange(0, BLOCK_B)
    m = offs < BS
    raw_len = tl.load(RAW_SEQ_LENS + offs, mask=m, other=0)
    tot_len = tl.load(TOTAL_LENS + offs, mask=m, other=0).to(tl.int64)
    active = m & (raw_len > 0) & (tot_len > K_BUDGET)
    if DENSE_ABOVE_LEN > 0:
        active = active & (tot_len < DENSE_ABOVE_LEN)
    out = tl.where(active, tot_len - 1, -1)
    tl.store(OUT_ACTIVE_POS + offs, out, mask=m)
    if WRITE_TILE_PREFIX:
        n_tiles = tl.where(active, (tot_len + BLOCK_S - 1) // BLOCK_S, 0).to(tl.int32)
        pref = tl.cumsum(n_tiles, axis=0)
        tl.store(OUT_TILE_PREFIX + offs, tl.zeros((BLOCK_B,), dtype=tl.int32), mask=(offs == 0))
        tl.store(OUT_TILE_PREFIX + offs + 1, pref, mask=m)
    if WRITE_PAGE_PREFIX:
        n_pages = tl.where(active, (tot_len + 63) // 64, 0).to(tl.int32)
        page_pref = tl.cumsum(n_pages, axis=0)
        tl.store(OUT_PAGE_PREFIX + offs, tl.zeros((BLOCK_B,), dtype=tl.int32), mask=(offs == 0))
        tl.store(OUT_PAGE_PREFIX + offs + 1, page_pref, mask=m)


@triton.jit
def _sgl_prep_d16_qw_fp16_kernel(
    IQ_PTR,     # [N_TOK, 1, R_ACT, 16] bf16 contiguous
    IW_PTR,     # [N_TOK, 1, R_ACT] fp32 contiguous
    Q_H_PTR,    # [N_TOK, R_PAD, 16] fp16 contiguous
    W_H_PTR,    # [N_TOK, R_PAD] fp16 contiguous
    Q_MUL,      # fp32 scalar
    R_ACT: tl.constexpr,
    R_PAD: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    r_offs = tl.arange(0, R_PAD)
    d_offs = tl.arange(0, 16)
    r_mask = r_offs < R_ACT
    q_in_offs = (tok * R_ACT + r_offs[:, None]) * 16 + d_offs[None, :]
    q_out_offs = (tok * R_PAD + r_offs[:, None]) * 16 + d_offs[None, :]
    q_raw = tl.load(IQ_PTR + q_in_offs, mask=r_mask[:, None], other=0.0).to(tl.float32)
    q_val = tl.where(r_mask[:, None], q_raw * Q_MUL, 0.0)
    tl.store(Q_H_PTR + q_out_offs, q_val.to(tl.float16))
    w_val = tl.load(IW_PTR + tok * R_ACT + r_offs, mask=r_mask, other=0.0).to(tl.float32)
    tl.store(W_H_PTR + tok * R_PAD + r_offs, w_val.to(tl.float16))


@triton.jit
def _sgl_indexer_norm_split_scatter_kernel(
    IDX_ALL,        # [N_TOK, ROW_DIM] bf16 contiguous: [wq(G*R*D) | (wk(K_GROUPS*D)) | ww(G*R) | wr(G*RANK) | pad]
    Q_NORM_W,       # [D] fp32
    K_NORM_W,       # [D] fp32
    K_NORM_B,       # [D] fp32
    W_BIAS,         # [G_LOCAL * R_HEADS] fp32
    POSITIONS,      # [N_TOK] int32/int64
    ROPE_COS,       # [MAX_ROPE_POS, ROPE_HALF] fp32 (or dummy when ROPE_HALF == 0)
    ROPE_SIN,       # [MAX_ROPE_POS, ROPE_HALF] fp32 (or dummy when ROPE_HALF == 0)
    OUT_CACHE_LOC,  # [N_TOK] int64/int32
    IK_POOL,        # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,  # [POOL_SLOTS, K_GROUPS] fp32 (used when IK_FP8 == True)
    IQ_OUT,         # [N_TOK, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW_OUT,         # [N_TOK, G_LOCAL, R_HEADS] fp32 contiguous
    IR_OUT,         # [N_TOK, G_LOCAL, REL_RANK] fp32 or bf16 contiguous
    MAX_ROPE_POS,
    POOL_SLOTS,
    LOC_LEN,
    SAVE_IK: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    IR_BF16: tl.constexpr,
    Q_RMS_NORM: tl.constexpr,
    K_RMS_NORM: tl.constexpr,
    HAS_W_BIAS: tl.constexpr,
    IK_FP8: tl.constexpr,
    G_LOCAL: tl.constexpr,
    K_GROUPS: tl.constexpr,
    R_HEADS: tl.constexpr,
    D: tl.constexpr,
    ROPE_HALF: tl.constexpr,
    REL_RANK: tl.constexpr,
    ROW_DIM: tl.constexpr,
    HAS_K_IN_WALL: tl.constexpr = True,
    DG_PACKED: tl.constexpr = False,
    STATIC_K_SCALE: tl.constexpr = 0.0,
    CONTIG_K_OUT: tl.constexpr = False,
):
    tok = tl.program_id(0).to(tl.int64)
    in_base = IDX_ALL + tok * ROW_DIM
    offs_d = tl.arange(0, D)

    if ROPE_HALF > 0:
        pos_raw = tl.load(POSITIONS + tok).to(tl.int64)
        pos_safe = tl.minimum(tl.maximum(pos_raw, 0), MAX_ROPE_POS - 1)
        offs_rh = tl.arange(0, ROPE_HALF)
        cos_v = tl.load(ROPE_COS + pos_safe * ROPE_HALF + offs_rh).to(tl.float32)
        sin_v = tl.load(ROPE_SIN + pos_safe * ROPE_HALF + offs_rh).to(tl.float32)

    q_nw = tl.load(Q_NORM_W + offs_d).to(tl.float32)
    GR: tl.constexpr = G_LOCAL * R_HEADS
    for gr in tl.static_range(0, GR):
        q_raw = tl.load(in_base + gr * D + offs_d).to(tl.float32)
        if Q_RMS_NORM:
            q_rms = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) / D + 1e-6)
            q_bf16 = (q_raw * q_rms * q_nw).to(tl.bfloat16)
        else:
            q_bf16 = q_raw.to(tl.bfloat16)
        q_out_ptr = IQ_OUT + (tok * GR + gr) * D
        if ROPE_HALF > 0:
            tl.store(q_out_ptr + offs_d, q_bf16, mask=offs_d >= (2 * ROPE_HALF))
            if Q_RMS_NORM:
                qa_raw = tl.load(in_base + gr * D + offs_rh).to(tl.float32)
                qb_raw = tl.load(in_base + gr * D + (ROPE_HALF + offs_rh)).to(tl.float32)
                qnw_a = tl.load(Q_NORM_W + offs_rh).to(tl.float32)
                qnw_b = tl.load(Q_NORM_W + (ROPE_HALF + offs_rh)).to(tl.float32)
                qa = (qa_raw * q_rms * qnw_a).to(tl.bfloat16).to(tl.float32)
                qb = (qb_raw * q_rms * qnw_b).to(tl.bfloat16).to(tl.float32)
            else:
                qa = tl.load(in_base + gr * D + offs_rh).to(tl.bfloat16).to(tl.float32)
                qb = tl.load(in_base + gr * D + (ROPE_HALF + offs_rh)).to(tl.bfloat16).to(tl.float32)
            qa_rot = (qa * cos_v - qb * sin_v).to(tl.bfloat16)
            qb_rot = (qb * cos_v + qa * sin_v).to(tl.bfloat16)
            tl.store(q_out_ptr + offs_rh, qa_rot)
            tl.store(q_out_ptr + (ROPE_HALF + offs_rh), qb_rot)
        else:
            tl.store(q_out_ptr + offs_d, q_bf16)

    if SAVE_IK:
        if CONTIG_K_OUT:
            slot = tok
            valid_slot = tok < LOC_LEN
        else:
            slot = tl.load(OUT_CACHE_LOC + tok, mask=tok < LOC_LEN, other=-1).to(tl.int64)
            valid_slot = (slot > 0) and (slot < POOL_SLOTS)
        if valid_slot:
            kw = tl.load(K_NORM_W + offs_d).to(tl.float32)
            if not K_RMS_NORM:
                kb = tl.load(K_NORM_B + offs_d).to(tl.float32)
            if ROPE_HALF > 0:
                kw_a = tl.load(K_NORM_W + offs_rh).to(tl.float32)
                kw_b = tl.load(K_NORM_W + (ROPE_HALF + offs_rh)).to(tl.float32)
                if not K_RMS_NORM:
                    kb_a = tl.load(K_NORM_B + offs_rh).to(tl.float32)
                    kb_b = tl.load(K_NORM_B + (ROPE_HALF + offs_rh)).to(tl.float32)
            for kg in tl.static_range(0, K_GROUPS):
                k_off = (GR + kg) * D
                k_raw = tl.load(in_base + k_off + offs_d).to(tl.float32)
                if K_RMS_NORM:
                    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / D + 1e-6)
                    k_norm_bf16 = (k_raw * k_inv * kw).to(tl.bfloat16)
                else:
                    k_mean = tl.sum(k_raw, axis=0) / D
                    k_centered = k_raw - k_mean
                    k_inv = tl.rsqrt(tl.sum(k_centered * k_centered, axis=0) / D + 1e-6)
                    k_norm_bf16 = (k_centered * k_inv * kw + kb).to(tl.bfloat16)

                if DG_PACKED:
                    pg = slot >> 6
                    off_pg = slot & 63
                    ik_dst = IK_POOL + pg * (64 * (D + 4)) + off_pg * D
                    sc_dst = IK_SCALE_POOL + pg * (16 * (D + 4)) + off_pg
                else:
                    ik_row_idx = slot * K_GROUPS + kg
                    ik_dst = IK_POOL + ik_row_idx * D
                    sc_dst = IK_SCALE_POOL + ik_row_idx
                if ROPE_HALF > 0:
                    ka_raw = tl.load(in_base + k_off + offs_rh).to(tl.float32)
                    kb_raw = tl.load(in_base + k_off + (ROPE_HALF + offs_rh)).to(tl.float32)
                    if K_RMS_NORM:
                        ka = (ka_raw * k_inv * kw_a).to(tl.bfloat16).to(tl.float32)
                        kb_v = (kb_raw * k_inv * kw_b).to(tl.bfloat16).to(tl.float32)
                    else:
                        ka = ((ka_raw - k_mean) * k_inv * kw_a + kb_a).to(tl.bfloat16).to(tl.float32)
                        kb_v = ((kb_raw - k_mean) * k_inv * kw_b + kb_b).to(tl.bfloat16).to(tl.float32)
                    ka_rot = (ka * cos_v - kb_v * sin_v).to(tl.bfloat16).to(tl.float32)
                    kb_rot = (kb_v * cos_v + ka * sin_v).to(tl.bfloat16).to(tl.float32)
                    if IK_FP8:
                        k_f32 = k_norm_bf16.to(tl.float32)
                        if STATIC_K_SCALE > 0.0:
                            sc = STATIC_K_SCALE
                        else:
                            amax_tail = tl.max(tl.where(offs_d >= (2 * ROPE_HALF), tl.abs(k_f32), 0.0), axis=0)
                            amax_rot = tl.maximum(tl.max(tl.abs(ka_rot), axis=0), tl.max(tl.abs(kb_rot), axis=0))
                            sc = tl.maximum(tl.maximum(amax_tail, amax_rot) / 448.0, 1e-12)
                        inv_sc = 1.0 / sc
                        tl.store(ik_dst + offs_d, (k_f32 * inv_sc).to(tl.float8e4nv), mask=offs_d >= (2 * ROPE_HALF))
                        tl.store(ik_dst + offs_rh, (ka_rot * inv_sc).to(tl.float8e4nv))
                        tl.store(ik_dst + (ROPE_HALF + offs_rh), (kb_rot * inv_sc).to(tl.float8e4nv))
                        tl.store(sc_dst, sc)
                    else:
                        tl.store(ik_dst + offs_d, k_norm_bf16, mask=offs_d >= (2 * ROPE_HALF))
                        tl.store(ik_dst + offs_rh, ka_rot.to(tl.bfloat16))
                        tl.store(ik_dst + (ROPE_HALF + offs_rh), kb_rot.to(tl.bfloat16))
                else:
                    if IK_FP8:
                        k_f32 = k_norm_bf16.to(tl.float32)
                        if STATIC_K_SCALE > 0.0:
                            sc = STATIC_K_SCALE
                        else:
                            sc = tl.maximum(tl.max(tl.abs(k_f32), axis=0) / 448.0, 1e-12)
                        tl.store(ik_dst + offs_d, (k_f32 / sc).to(tl.float8e4nv))
                        tl.store(sc_dst, sc)
                    else:
                        tl.store(ik_dst + offs_d, k_norm_bf16)

    w_off: tl.constexpr = (GR + (K_GROUPS if HAS_K_IN_WALL else 0)) * D
    offs_gr = tl.arange(0, GR)
    w_vals = tl.load(in_base + w_off + offs_gr).to(tl.float32)
    if HAS_W_BIAS:
        w_vals = w_vals + tl.load(W_BIAS + offs_gr).to(tl.float32)
    tl.store(IW_OUT + tok * GR + offs_gr, w_vals)

    if HAS_INKLING:
        r_off: tl.constexpr = w_off + GR
        GRK: tl.constexpr = G_LOCAL * REL_RANK
        offs_grk = tl.arange(0, GRK)
        r_vals = tl.load(in_base + r_off + offs_grk)
        if IR_BF16:
            tl.store(IR_OUT + tok * GRK + offs_grk, r_vals.to(tl.bfloat16))
        else:
            tl.store(IR_OUT + tok * GRK + offs_grk, r_vals.to(tl.float32))


@triton.jit
def _w5_inkling_score_tc_bf16_multitile_kernel(
    IQ,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS] fp32 contiguous
    INK_BIAS,           # [BS * Q_PER_REQ, G_LOCAL, EXTENT] bf16/fp32 contiguous
    IK_POOL,            # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,      # [POOL_SLOTS, K_GROUPS] fp32 (used when IK_FP8 == True)
    REQ_POOL_INDICES,   # [BS] int32/int64
    RAW_SEQ_LENS,       # [BS] int32/int64 (> 0 for real requests, <= 0 for padded CG requests)
    TOTAL_LENS,         # [BS] int32 (`cache_seqlens_int32`: causal length including Q_PER_REQ tokens)
    REQ_TO_TOKEN,       # [MAX_REQS, REQ_TO_TOKEN_STRIDE] int32
    SCORES_BF16_OUT,    # [BS, G_LOCAL, SCORE_STRIDE] bf16 contiguous
    SAMPLE_F32_OUT,     # [BS, G_LOCAL, SAMPLE_STRIDE] fp32 contiguous (`(SCORE_STRIDE // 128) * 8`)
    RTT_STRIDE_B,
    SCORE_STRIDE,
    SAMPLE_STRIDE,
    K_BUDGET,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    ACT_MODE: tl.constexpr,
    PER_GROUP_K: tl.constexpr,
    K_GROUPS: tl.constexpr,
    IK_FP8: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    G_LOCAL: tl.constexpr,
    R_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    BLOCK_QR: tl.constexpr,
):
    pid_grp = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G_LOCAL
    g = pid_bg % G_LOCAL

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b)
    base_s = pid_grp * (BLOCK_S * TILES_PER_CTA)
    if raw_len <= 0 or total_len <= K_BUDGET or base_s >= total_len:
        return

    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    rtt_row = REQ_TO_TOKEN + req_slot * RTT_STRIDE_B
    offs_d = tl.arange(0, D)

    M_QR: tl.constexpr = Q_PER_REQ * R_HEADS
    offs_qr = tl.arange(0, BLOCK_QR)
    mask_qr = offs_qr < M_QR
    safe_qr = tl.minimum(offs_qr, M_QR - 1)
    qr_q = safe_qr // R_HEADS
    qr_r = safe_qr % R_HEADS
    qr_idx = ((b.to(tl.int64) * Q_PER_REQ + qr_q) * G_LOCAL + g) * R_HEADS + qr_r

    q_mat_t = tl.trans(
        tl.load(IQ + qr_idx[:, None] * D + offs_d[None, :], mask=mask_qr[:, None], other=0.0).to(tl.bfloat16)
    )
    w_vec = tl.load(IW + qr_idx, mask=mask_qr, other=0.0).to(tl.float32)

    N_Q_PAD: tl.constexpr = BLOCK_QR // R_HEADS
    q_offs = tl.arange(0, N_Q_PAD)
    valid_q = q_offs < Q_PER_REQ
    safe_q = tl.minimum(q_offs, Q_PER_REQ - 1)
    q_pos_v = (total_len - Q_PER_REQ) + safe_q
    ink_rows = ((b.to(tl.int64) * Q_PER_REQ + safe_q) * G_LOCAL + g) * EXTENT
    first_q_pos = total_len - Q_PER_REQ

    ik_g = g.to(tl.int64) if PER_GROUP_K else tl.full((), 0, dtype=tl.int64)

    sc_row_base = SCORES_BF16_OUT + pid_bg.to(tl.int64) * SCORE_STRIDE
    sm_row_base = SAMPLE_F32_OUT + pid_bg.to(tl.int64) * SAMPLE_STRIDE
    offs_local = tl.arange(0, BLOCK_S)

    for ti in tl.static_range(0, TILES_PER_CTA):
        tile_id = pid_grp * TILES_PER_CTA + ti
        tile_start = tile_id * BLOCK_S
        if tile_start < total_len:
            offs_s = tile_start + offs_local
            valid_s = offs_s < total_len
            flat_kv_slot = tl.load(rtt_row + offs_s, mask=valid_s, other=0).to(tl.int64)
            ik_row = flat_kv_slot * K_GROUPS + ik_g
            k_tile = tl.load(
                IK_POOL + ik_row[:, None] * D + offs_d[None, :],
                mask=valid_s[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)

            dots = tl.dot(k_tile, q_mat_t, out_dtype=tl.float32)
            if IK_FP8:
                k_sc = tl.load(
                    IK_SCALE_POOL + ik_row,
                    mask=valid_s,
                    other=1.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dots = dots * k_sc[:, None]

            if ACT_MODE == 0:
                weighted = tl.where(mask_qr[None, :], tl.maximum(dots, 0.0) * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 1:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                u_mean = tl.sum(u, axis=2) * (1.0 / R_HEADS)
                u_max = tl.max(u, axis=2)
                u_lse = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
                acc_q = 0.5 * u_mean + 0.5 * u_lse
            elif ACT_MODE == 2:
                weighted = tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 3:
                weighted = tl.where(mask_qr[None, :], (dots * tl.sigmoid(dots)) * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 4:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                u_max = tl.max(u, axis=2)
                acc_q = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
            else:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                acc_q = tl.max(u, axis=2)

            causal_q = valid_s[:, None] & valid_q[None, :] & (offs_s[:, None] <= q_pos_v[None, :])
            if HAS_INKLING:
                if (tile_start + (BLOCK_S - 1)) > (first_q_pos - EXTENT):
                    delta_q = q_pos_v[None, :] - offs_s[:, None]
                    in_band_q = causal_q & (delta_q >= 0) & (delta_q < EXTENT)
                    safe_d_q = tl.where(in_band_q, delta_q, 0)
                    b_ink_q = tl.load(
                        INK_BIAS + ink_rows[None, :] + safe_d_q,
                        mask=in_band_q,
                        other=0.0,
                    ).to(tl.float32)
                    acc_q += b_ink_q

            acc_q = tl.where(causal_q, acc_q, -float("inf"))
            best_acc = tl.max(acc_q, axis=1)
            is_floor = valid_s & ((offs_s < SINK_TOKENS) | (offs_s > (first_q_pos - LOCAL_WINDOW)))
            best_acc = tl.where(is_floor, 1.0e30, best_acc)
            best_acc = tl.where(valid_s, best_acc, -float("inf"))
            best_bf16 = best_acc.to(tl.bfloat16)

            in_max = offs_s < SCORE_STRIDE
            tl.store(sc_row_base + offs_s, best_bf16, mask=in_max)
            is_samp = in_max & (offs_local < 8)
            tl.store(sm_row_base + tile_id * 8 + offs_local, best_bf16.to(tl.float32), mask=is_samp)


@triton.jit
def _w6_inkling_score_persistent_fp8_kernel(
    IQ,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS] fp32 contiguous
    INK_BIAS,           # [BS * Q_PER_REQ, G_LOCAL, EXTENT] bf16/fp32 contiguous
    IK_POOL,            # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,      # [POOL_SLOTS, K_GROUPS] fp32 (used when IK_FP8 == True)
    REQ_POOL_INDICES,   # [BS] int32/int64
    RAW_SEQ_LENS,       # [BS] int32/int64 (> 0 for real requests, <= 0 for padded CG requests)
    TOTAL_LENS,         # [BS] int32 (`cache_seqlens_int32`: causal length including Q_PER_REQ tokens)
    REQ_TO_TOKEN,       # [MAX_REQS, REQ_TO_TOKEN_STRIDE] int32
    SCORES_BF16_OUT,    # [BS, G_LOCAL, SCORE_STRIDE] bf16 contiguous
    SAMPLE_F32_OUT,     # [BS, G_LOCAL, SAMPLE_STRIDE] fp32 contiguous (`(SCORE_STRIDE // BLOCK_S) * 8`)
    RTT_STRIDE_B,
    SCORE_STRIDE,
    SAMPLE_STRIDE,
    K_BUDGET,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    ACT_MODE: tl.constexpr,
    PER_GROUP_K: tl.constexpr,
    K_GROUPS: tl.constexpr,
    IK_FP8: tl.constexpr,
    USE_FP8_TC: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    G_LOCAL: tl.constexpr,
    R_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    N_SPLIT: tl.constexpr,
    BLOCK_QR: tl.constexpr,
):
    """Persistent fixed-grid CUDA-graph-safe Indexer with optional native Hopper FP8 Tensor Cores.

    Launches a small fixed grid `(N_SPLIT, BS * G_LOCAL)` (~264 CTAs on H200) instead of
    `cdiv(262144, 128) * BS` (up to 98,304 mostly-empty CTAs!):
      - Zero wasted empty CTAs at 16K / 32K / 64K / 128K.
      - Loads & quantizes Q ONCE per CTA (amortized over 32-256 KV tiles).
      - Uses native Hopper `tl.dot(fp8, fp8)` when `IK_FP8 and USE_FP8_TC` (no FP8->BF16 upcast!).
    """
    pid_split = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G_LOCAL
    g = pid_bg % G_LOCAL

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b)
    if raw_len <= 0 or total_len <= K_BUDGET:
        return
    n_tiles = (total_len + BLOCK_S - 1) // BLOCK_S
    if pid_split >= n_tiles:
        return

    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    rtt_row = REQ_TO_TOKEN + req_slot * RTT_STRIDE_B
    offs_d = tl.arange(0, D)

    M_QR: tl.constexpr = Q_PER_REQ * R_HEADS
    offs_qr = tl.arange(0, BLOCK_QR)
    mask_qr = offs_qr < M_QR
    safe_qr = tl.minimum(offs_qr, M_QR - 1)
    qr_q = safe_qr // R_HEADS
    qr_r = safe_qr % R_HEADS
    qr_idx = ((b.to(tl.int64) * Q_PER_REQ + qr_q) * G_LOCAL + g) * R_HEADS + qr_r

    q_mat_bf16 = tl.load(IQ + qr_idx[:, None] * D + offs_d[None, :], mask=mask_qr[:, None], other=0.0).to(tl.bfloat16)
    q_mat_t = tl.trans(q_mat_bf16)
    if IK_FP8 and USE_FP8_TC:
        q_f32 = q_mat_bf16.to(tl.float32)
        q_amax = tl.max(tl.abs(q_f32), axis=1)
        q_scale = tl.maximum(q_amax, 1.0e-6) * (1.0 / 448.0)
        q_fp8_t = tl.trans((q_f32 * (1.0 / q_scale[:, None])).to(tl.float8e4nv))
    else:
        q_scale = tl.full((BLOCK_QR,), 1.0, dtype=tl.float32)
        q_fp8_t = q_mat_t

    w_vec = tl.load(IW + qr_idx, mask=mask_qr, other=0.0).to(tl.float32)

    N_Q_PAD: tl.constexpr = BLOCK_QR // R_HEADS
    q_offs = tl.arange(0, N_Q_PAD)
    valid_q = q_offs < Q_PER_REQ
    safe_q = tl.minimum(q_offs, Q_PER_REQ - 1)
    q_pos_v = (total_len - Q_PER_REQ) + safe_q
    ink_rows = ((b.to(tl.int64) * Q_PER_REQ + safe_q) * G_LOCAL + g) * EXTENT
    first_q_pos = total_len - Q_PER_REQ

    ik_g = g.to(tl.int64) if PER_GROUP_K else tl.full((), 0, dtype=tl.int64)
    sc_row_base = SCORES_BF16_OUT + pid_bg.to(tl.int64) * SCORE_STRIDE
    sm_row_base = SAMPLE_F32_OUT + pid_bg.to(tl.int64) * SAMPLE_STRIDE
    offs_local = tl.arange(0, BLOCK_S)

    for tile_id in range(pid_split, n_tiles, N_SPLIT):
        tile_start = tile_id * BLOCK_S
        offs_s = tile_start + offs_local
        valid_s = offs_s < total_len
        flat_kv_slot = tl.load(rtt_row + offs_s, mask=valid_s, other=0).to(tl.int64)
        ik_row = flat_kv_slot * K_GROUPS + ik_g

        if IK_FP8 and USE_FP8_TC:
            k_tile = tl.load(
                IK_POOL + ik_row[:, None] * D + offs_d[None, :],
                mask=valid_s[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            dots = tl.dot(k_tile, q_fp8_t, out_dtype=tl.float32)
            k_sc = tl.load(
                IK_SCALE_POOL + ik_row,
                mask=valid_s,
                other=1.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            dots = dots * (k_sc[:, None] * q_scale[None, :])
        else:
            k_tile = tl.load(
                IK_POOL + ik_row[:, None] * D + offs_d[None, :],
                mask=valid_s[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)
            dots = tl.dot(k_tile, q_mat_t, out_dtype=tl.float32)
            if IK_FP8:
                k_sc = tl.load(
                    IK_SCALE_POOL + ik_row,
                    mask=valid_s,
                    other=1.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dots = dots * k_sc[:, None]

        if ACT_MODE == 0:
            weighted = tl.where(mask_qr[None, :], tl.maximum(dots, 0.0) * w_vec[None, :], 0.0)
            acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
        elif ACT_MODE == 1:
            u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
            u_mean = tl.sum(u, axis=2) * (1.0 / R_HEADS)
            u_max = tl.max(u, axis=2)
            u_lse = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
            acc_q = 0.5 * u_mean + 0.5 * u_lse
        elif ACT_MODE == 2:
            weighted = tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0)
            acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
        elif ACT_MODE == 3:
            weighted = tl.where(mask_qr[None, :], (dots * tl.sigmoid(dots)) * w_vec[None, :], 0.0)
            acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
        elif ACT_MODE == 4:
            u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
            u_max = tl.max(u, axis=2)
            acc_q = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
        else:
            u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
            acc_q = tl.max(u, axis=2)

        causal_q = valid_s[:, None] & valid_q[None, :] & (offs_s[:, None] <= q_pos_v[None, :])
        if HAS_INKLING:
            if (tile_start + (BLOCK_S - 1)) > (first_q_pos - EXTENT):
                delta_q = q_pos_v[None, :] - offs_s[:, None]
                in_band_q = causal_q & (delta_q >= 0) & (delta_q < EXTENT)
                safe_d_q = tl.where(in_band_q, delta_q, 0)
                b_ink_q = tl.load(
                    INK_BIAS + ink_rows[None, :] + safe_d_q,
                    mask=in_band_q,
                    other=0.0,
                ).to(tl.float32)
                acc_q += b_ink_q

        acc_q = tl.where(causal_q, acc_q, -float("inf"))
        best_acc = tl.max(acc_q, axis=1)
        is_floor = valid_s & ((offs_s < SINK_TOKENS) | (offs_s > (first_q_pos - LOCAL_WINDOW)))
        best_acc = tl.where(is_floor, 1.0e30, best_acc)
        best_acc = tl.where(valid_s, best_acc, -float("inf"))
        best_bf16 = best_acc.to(tl.bfloat16)

        in_max = offs_s < SCORE_STRIDE
        tl.store(sc_row_base + offs_s, best_bf16, mask=in_max)
        is_samp = in_max & (offs_local < 8)
        tl.store(sm_row_base + tile_id * 8 + offs_local, best_bf16.to(tl.float32), mask=is_samp)


@triton.jit
def _w7_inkling_score_balanced_fp8_kernel(
    IQ,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS] fp32 contiguous
    INK_BIAS,           # [BS * Q_PER_REQ, G_LOCAL, EXTENT] bf16/fp32 contiguous
    IK_POOL,            # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,      # [POOL_SLOTS, K_GROUPS] fp32 (used when IK_FP8 == True)
    REQ_POOL_INDICES,   # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32 (`cache_seqlens_int32`: causal length including Q_PER_REQ tokens)
    TILE_PREFIX,        # [BS + 1] int32 cumulative active tile counts (0 for inactive/short reqs)
    REQ_TO_TOKEN,       # [MAX_REQS, REQ_TO_TOKEN_STRIDE] int32
    SCORES_BF16_OUT,    # [BS, G_LOCAL, SCORE_STRIDE] bf16 contiguous
    SAMPLE_F32_OUT,     # [BS, G_LOCAL, SAMPLE_STRIDE] fp32 contiguous (`(SCORE_STRIDE // BLOCK_S) * 8`)
    RTT_STRIDE_B,
    SCORE_STRIDE,
    SAMPLE_STRIDE,
    BS,
    SLICE_ID,
    NUM_SLICES,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    ACT_MODE: tl.constexpr,
    PER_GROUP_K: tl.constexpr,
    K_GROUPS: tl.constexpr,
    IK_FP8: tl.constexpr,
    USE_FP8_TC: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    G_LOCAL: tl.constexpr,
    R_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    BLOCK_QR: tl.constexpr,
    CHUNK_MAX_OUT=None,
    COMPACT_PT=None,
    CHUNK_STRIDE=0,
    PT_STRIDE=0,
    HAS_CHUNK_MAX: tl.constexpr = False,
    CHUNK_G: tl.constexpr = 16,
    USE_COMPACT_PT: tl.constexpr = False,
):
    """W7 Zero-Atomic Contiguous Prefix-Sum Balanced Persistent FP8 Indexer.

    Replaces W6's static `(N_SPLIT, BS * G_LOCAL)` grid (which suffers severe max(L) straggler
    tail when batch sequence lengths are skewed, leaving >70% of H200 SMs idle) with a flat
    `NUM_CTAS` balanced partition across `TILE_PREFIX[BS]` total active tiles:
      - Zero atomics, 100% CUDA-Graph safe, 100% SM utilization on arbitrary skewed lengths.
      - Supports runtime `(SLICE_ID, NUM_SLICES)` partitioning (single compiled binary) for
        `P4_0` sync-only sliced execution across TP AllReduce windows.
      - Contiguous tile slice per CTA: Q is loaded & quantized ONCE per request visited
        (typically 1 request per CTA).
      - Bitwise-identical FP8 TC dot + ACT_MODE + inkling + sink/local floor epilogue to W6.
      - Optional `HAS_CHUNK_MAX` (0 overhead when False): emits G=16/64 `chunk_max_f32` directly
        from final `best_bf16` scores for lossless C2F TopK.
      - Optional `USE_COMPACT_PT` (0 overhead when False): loads 2 scalar L2-resident page-64
        bases per 128-token tile instead of gathering from 32MB `req_to_token`.
    """
    pid = tl.program_id(0)
    g = tl.program_id(1)

    total_tiles = tl.load(TILE_PREFIX + BS)
    if total_tiles <= 0:
        return

    s_base = total_tiles // NUM_SLICES
    s_rem = total_tiles - s_base * NUM_SLICES
    slice_t0 = SLICE_ID * s_base + tl.where(SLICE_ID < s_rem, SLICE_ID, s_rem)
    slice_n = s_base + tl.where(SLICE_ID < s_rem, 1, 0)
    if slice_n <= 0:
        return

    base = slice_n // NUM_CTAS
    rem = slice_n - base * NUM_CTAS
    t_start = slice_t0 + pid * base + tl.minimum(pid, rem)
    t_count = base + tl.where(pid < rem, 1, 0)
    if t_count <= 0:
        return
    t_end = t_start + t_count

    offs_d = tl.arange(0, D)
    M_QR: tl.constexpr = Q_PER_REQ * R_HEADS
    offs_qr = tl.arange(0, BLOCK_QR)
    mask_qr = offs_qr < M_QR
    safe_qr = tl.minimum(offs_qr, M_QR - 1)
    qr_q = safe_qr // R_HEADS
    qr_r = safe_qr % R_HEADS

    N_Q_PAD: tl.constexpr = BLOCK_QR // R_HEADS
    q_offs = tl.arange(0, N_Q_PAD)
    valid_q = q_offs < Q_PER_REQ
    safe_q = tl.minimum(q_offs, Q_PER_REQ - 1)

    ik_g = g.to(tl.int64) if PER_GROUP_K else tl.full((), 0, dtype=tl.int64)
    offs_local = tl.arange(0, BLOCK_S)

    t = t_start
    while t < t_end:
        # Binary search unique active request b with TILE_PREFIX[b] <= t < TILE_PREFIX[b + 1]
        lo = 0
        hi = BS
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(TILE_PREFIX + mid) <= t:
                lo = mid
            else:
                hi = mid
        b = lo
        b_t0 = tl.load(TILE_PREFIX + b)
        b_t1 = tl.load(TILE_PREFIX + b + 1)
        seg_end = tl.minimum(t_end, b_t1)

        total_len = tl.load(TOTAL_LENS + b)
        req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
        rtt_row = REQ_TO_TOKEN + req_slot * RTT_STRIDE_B
        if USE_COMPACT_PT:
            pt_row = COMPACT_PT + b.to(tl.int64) * PT_STRIDE

        qr_idx = ((b.to(tl.int64) * Q_PER_REQ + qr_q) * G_LOCAL + g) * R_HEADS + qr_r
        q_mat_bf16 = tl.load(
            IQ + qr_idx[:, None] * D + offs_d[None, :],
            mask=mask_qr[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        q_mat_t = tl.trans(q_mat_bf16)
        if IK_FP8 and USE_FP8_TC:
            q_f32 = q_mat_bf16.to(tl.float32)
            q_amax = tl.max(tl.abs(q_f32), axis=1)
            q_scale = tl.maximum(q_amax, 1.0e-6) * (1.0 / 448.0)
            q_fp8_t = tl.trans((q_f32 * (1.0 / q_scale[:, None])).to(tl.float8e4nv))
        else:
            q_scale = tl.full((BLOCK_QR,), 1.0, dtype=tl.float32)
            q_fp8_t = q_mat_t

        w_vec = tl.load(IW + qr_idx, mask=mask_qr, other=0.0).to(tl.float32)
        q_pos_v = (total_len - Q_PER_REQ) + safe_q
        ink_rows = ((b.to(tl.int64) * Q_PER_REQ + safe_q) * G_LOCAL + g) * EXTENT
        first_q_pos = total_len - Q_PER_REQ
        pid_bg = b.to(tl.int64) * G_LOCAL + g
        sc_row_base = SCORES_BF16_OUT + pid_bg * SCORE_STRIDE
        if HAS_CHUNK_MAX:
            cm_row_base = CHUNK_MAX_OUT + pid_bg * CHUNK_STRIDE
        else:
            sm_row_base = SAMPLE_F32_OUT + pid_bg * SAMPLE_STRIDE

        for g_tile in range(t, seg_end):
            tile_id = g_tile - b_t0
            tile_start = tile_id * BLOCK_S
            offs_s = tile_start + offs_local
            valid_s = offs_s < total_len
            if USE_COMPACT_PT:
                if BLOCK_S == 128:
                    p0 = tile_start >> 6
                    pg0_valid = (tile_start < total_len) & (p0 < PT_STRIDE)
                    pg1_valid = ((tile_start + 64) < total_len) & ((p0 + 1) < PT_STRIDE)
                    base0 = tl.load(pt_row + p0, mask=pg0_valid, other=0).to(tl.int64)
                    base1 = tl.load(pt_row + p0 + 1, mask=pg1_valid, other=0).to(tl.int64)
                    pg_base = tl.where(offs_local < 64, base0, base1)
                    flat_kv_slot = tl.where(valid_s, pg_base + (offs_local & 63), 0)
                else:
                    pg_id = offs_s >> 6
                    pg_valid = valid_s & (pg_id < PT_STRIDE)
                    pg_base = tl.load(pt_row + pg_id, mask=pg_valid, other=0).to(tl.int64)
                    flat_kv_slot = tl.where(valid_s, pg_base + (offs_s & 63), 0)
            else:
                flat_kv_slot = tl.load(
                    rtt_row + offs_s,
                    mask=valid_s,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int64)
            ik_row = flat_kv_slot * K_GROUPS + ik_g

            if IK_FP8 and USE_FP8_TC:
                k_tile = tl.load(
                    IK_POOL + ik_row[:, None] * D + offs_d[None, :],
                    mask=valid_s[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                dots = tl.dot(k_tile, q_fp8_t, out_dtype=tl.float32)
                k_sc = tl.load(
                    IK_SCALE_POOL + ik_row,
                    mask=valid_s,
                    other=1.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dots = dots * (k_sc[:, None] * q_scale[None, :])
            else:
                k_tile = tl.load(
                    IK_POOL + ik_row[:, None] * D + offs_d[None, :],
                    mask=valid_s[:, None],
                    other=0.0,
                    eviction_policy="evict_first",
                ).to(tl.bfloat16)
                dots = tl.dot(k_tile, q_mat_t, out_dtype=tl.float32)
                if IK_FP8:
                    k_sc = tl.load(
                        IK_SCALE_POOL + ik_row,
                        mask=valid_s,
                        other=1.0,
                        eviction_policy="evict_first",
                    ).to(tl.float32)
                    dots = dots * k_sc[:, None]

            if ACT_MODE == 0:
                weighted = tl.where(mask_qr[None, :], tl.maximum(dots, 0.0) * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 1:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                u_mean = tl.sum(u, axis=2) * (1.0 / R_HEADS)
                u_max = tl.max(u, axis=2)
                u_lse = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
                acc_q = 0.5 * u_mean + 0.5 * u_lse
            elif ACT_MODE == 2:
                weighted = tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 3:
                weighted = tl.where(mask_qr[None, :], (dots * tl.sigmoid(dots)) * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 4:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                u_max = tl.max(u, axis=2)
                acc_q = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
            else:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                acc_q = tl.max(u, axis=2)

            causal_q = valid_s[:, None] & valid_q[None, :] & (offs_s[:, None] <= q_pos_v[None, :])
            if HAS_INKLING:
                if (tile_start + (BLOCK_S - 1)) > (first_q_pos - EXTENT):
                    delta_q = q_pos_v[None, :] - offs_s[:, None]
                    in_band_q = causal_q & (delta_q >= 0) & (delta_q < EXTENT)
                    safe_d_q = tl.where(in_band_q, delta_q, 0)
                    b_ink_q = tl.load(
                        INK_BIAS + ink_rows[None, :] + safe_d_q,
                        mask=in_band_q,
                        other=0.0,
                    ).to(tl.float32)
                    acc_q += b_ink_q

            acc_q = tl.where(causal_q, acc_q, -float("inf"))
            best_acc = tl.max(acc_q, axis=1)
            is_floor = valid_s & ((offs_s < SINK_TOKENS) | (offs_s > (first_q_pos - LOCAL_WINDOW)))
            best_acc = tl.where(is_floor, 1.0e30, best_acc)
            best_acc = tl.where(valid_s, best_acc, -float("inf"))
            best_bf16 = best_acc.to(tl.bfloat16)

            in_max = offs_s < SCORE_STRIDE
            tl.store(
                sc_row_base + offs_s,
                best_bf16,
                mask=in_max,
                eviction_policy="evict_first",
            )
            if HAS_CHUNK_MAX:
                N_CHUNKS_TILE: tl.constexpr = BLOCK_S // CHUNK_G
                c_vals = tl.reshape(best_bf16.to(tl.float32), (N_CHUNKS_TILE, CHUNK_G))
                c_max = tl.max(c_vals, axis=1)
                c_offs = tile_id * N_CHUNKS_TILE + tl.arange(0, N_CHUNKS_TILE)
                tl.store(cm_row_base + c_offs, c_max, mask=c_offs < CHUNK_STRIDE)
            else:
                sub_tile = offs_local // 128
                in_sub = offs_local % 128
                is_samp = in_max & (in_sub < 8)
                samp_off = tile_id * (BLOCK_S // 16) + sub_tile * 8 + in_sub
                tl.store(sm_row_base + samp_off, best_bf16.to(tl.float32), mask=is_samp)

        t = seg_end


@triton.jit
def _w7_prequant_q_fp8_kernel(
    IQ,                 # [N_TOK, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW,                 # [N_TOK, G_LOCAL, R_HEADS] fp32 contiguous
    OUT_Q_FP8_T,        # [N_TOK, G_LOCAL, D, R_PAD] fp8e4m3 contiguous
    OUT_SCW,            # [N_TOK, G_LOCAL, R_PAD] fp32 contiguous
    R_HEADS: tl.constexpr,
    R_PAD: tl.constexpr,
    D: tl.constexpr,
    FOLD_LOG2E: tl.constexpr,
):
    """Fused 1-launch Q-to-FP8 transpose + scale*w folding for W7 qloop (<2.5us)."""
    ng = tl.program_id(0).to(tl.int64)
    offs_r = tl.arange(0, R_PAD)
    offs_d = tl.arange(0, D)
    mask_r = offs_r < R_HEADS

    q_in = tl.load(
        IQ + ng * (R_HEADS * D) + offs_r[:, None] * D + offs_d[None, :],
        mask=mask_r[:, None],
        other=0.0,
    ).to(tl.float32)
    q_amax = tl.max(tl.abs(q_in), axis=1)
    q_scale = tl.maximum(q_amax, 1.0e-6) * (1.0 / 448.0)
    q_fp8 = tl.where(mask_r[:, None], (q_in * (1.0 / q_scale[:, None])).to(tl.float8e4nv), 0.0).to(tl.float8e4nv)
    tl.store(
        OUT_Q_FP8_T + ng * (D * R_PAD) + offs_d[:, None] * R_PAD + offs_r[None, :],
        tl.trans(q_fp8),
    )

    w_vec = tl.load(IW + ng * R_HEADS + offs_r, mask=mask_r, other=0.0).to(tl.float32)
    scw = tl.where(mask_r, q_scale * w_vec, 0.0)
    if FOLD_LOG2E:
        scw = scw * 1.4426950408889634
    tl.store(OUT_SCW + ng * R_PAD + offs_r, scw)


@triton.jit
def _w7_inkling_score_qloop_fp8_kernel(
    IQ_FP8_T,           # [BS * Q_PER_REQ, G_LOCAL, D, R_PAD] fp8e4m3 contiguous
    IQ_SCW,             # [BS * Q_PER_REQ, G_LOCAL, R_PAD] fp32 contiguous (q_scale*w [* LOG2E if LSE])
    INK_BIAS,           # [BS * Q_PER_REQ, G_LOCAL, EXTENT] bf16/fp32 contiguous
    IK_POOL,            # [POOL_SLOTS, K_GROUPS, D] fp8e4m3 contiguous
    IK_SCALE_POOL,      # [POOL_SLOTS, K_GROUPS] fp32
    REQ_POOL_INDICES,   # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32
    TILE_PREFIX,        # [BS + 1] int32
    REQ_TO_TOKEN,       # [MAX_REQS, REQ_TO_TOKEN_STRIDE] int32
    SCORES_BF16_OUT,    # [BS, G_LOCAL, SCORE_STRIDE] bf16 contiguous
    SAMPLE_F32_OUT,     # [BS, G_LOCAL, SAMPLE_STRIDE] fp32 contiguous
    RTT_STRIDE_B,
    SCORE_STRIDE,
    SAMPLE_STRIDE,
    BS,
    SLICE_ID,
    NUM_SLICES,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    ACT_MODE: tl.constexpr,     # 0=relu, 4=lse(exp2), 5=max
    PER_GROUP_K: tl.constexpr,
    K_GROUPS: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    G_LOCAL: tl.constexpr,
    R_HEADS: tl.constexpr,
    R_PAD: tl.constexpr,        # max(16, next_pow2(R_HEADS))
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    CHUNK_MAX_OUT=None,
    COMPACT_PT=None,
    CHUNK_STRIDE=0,
    PT_STRIDE=0,
    HAS_CHUNK_MAX: tl.constexpr = False,
    CHUNK_G: tl.constexpr = 16,
    USE_COMPACT_PT: tl.constexpr = False,
):
    """W7 Q-looped Persistent FP8 Indexer: 4x smaller FP32 accumulator (zero spill at R>=16)
    + log2(e)-folded exp2/log2 for LSE. Supports full P4_5 slicing, Inkling bias,
    optional C2F chunk_max emission, and optional L2-resident compact_pt page-64 loads."""
    pid = tl.program_id(0)
    g = tl.program_id(1)

    total_tiles = tl.load(TILE_PREFIX + BS)
    if total_tiles <= 0:
        return

    s_base = total_tiles // NUM_SLICES
    s_rem = total_tiles - s_base * NUM_SLICES
    slice_t0 = SLICE_ID * s_base + tl.where(SLICE_ID < s_rem, SLICE_ID, s_rem)
    slice_n = s_base + tl.where(SLICE_ID < s_rem, 1, 0)
    if slice_n <= 0:
        return

    base = slice_n // NUM_CTAS
    rem = slice_n - base * NUM_CTAS
    t_start = slice_t0 + pid * base + tl.minimum(pid, rem)
    t_count = base + tl.where(pid < rem, 1, 0)
    if t_count <= 0:
        return
    t_end = t_start + t_count

    offs_d = tl.arange(0, D)
    offs_r = tl.arange(0, R_PAD)
    mask_r = offs_r < R_HEADS
    offs_local = tl.arange(0, BLOCK_S)
    ik_g = g.to(tl.int64) if PER_GROUP_K else tl.full((), 0, dtype=tl.int64)
    LN2: tl.constexpr = 0.6931471805599453

    t = t_start
    while t < t_end:
        lo = 0
        hi = BS
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if tl.load(TILE_PREFIX + mid) <= t:
                lo = mid
            else:
                hi = mid
        b = lo
        b_t0 = tl.load(TILE_PREFIX + b)
        b_t1 = tl.load(TILE_PREFIX + b + 1)
        seg_end = tl.minimum(t_end, b_t1)

        total_len = tl.load(TOTAL_LENS + b)
        req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
        rtt_row = REQ_TO_TOKEN + req_slot * RTT_STRIDE_B
        if USE_COMPACT_PT:
            pt_row = COMPACT_PT + b.to(tl.int64) * PT_STRIDE
        first_q_pos = total_len - Q_PER_REQ
        pid_bg = b.to(tl.int64) * G_LOCAL + g
        sc_row_base = SCORES_BF16_OUT + pid_bg * SCORE_STRIDE
        if HAS_CHUNK_MAX:
            cm_row_base = CHUNK_MAX_OUT + pid_bg * CHUNK_STRIDE
        else:
            sm_row_base = SAMPLE_F32_OUT + pid_bg * SAMPLE_STRIDE

        for g_tile in range(t, seg_end):
            tile_id = g_tile - b_t0
            tile_start = tile_id * BLOCK_S
            offs_s = tile_start + offs_local
            valid_s = offs_s < total_len
            if USE_COMPACT_PT:
                if BLOCK_S == 128:
                    p0 = tile_start >> 6
                    pg0_valid = (tile_start < total_len) & (p0 < PT_STRIDE)
                    pg1_valid = ((tile_start + 64) < total_len) & ((p0 + 1) < PT_STRIDE)
                    base0 = tl.load(pt_row + p0, mask=pg0_valid, other=0).to(tl.int64)
                    base1 = tl.load(pt_row + p0 + 1, mask=pg1_valid, other=0).to(tl.int64)
                    pg_base = tl.where(offs_local < 64, base0, base1)
                    flat_kv_slot = tl.where(valid_s, pg_base + (offs_local & 63), 0)
                else:
                    pg_id = offs_s >> 6
                    pg_valid = valid_s & (pg_id < PT_STRIDE)
                    pg_base = tl.load(pt_row + pg_id, mask=pg_valid, other=0).to(tl.int64)
                    flat_kv_slot = tl.where(valid_s, pg_base + (offs_s & 63), 0)
            else:
                flat_kv_slot = tl.load(
                    rtt_row + offs_s,
                    mask=valid_s,
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.int64)
            ik_row = flat_kv_slot * K_GROUPS + ik_g

            k_tile = tl.load(
                IK_POOL + ik_row[:, None] * D + offs_d[None, :],
                mask=valid_s[:, None],
                other=0.0,
                eviction_policy="evict_first",
            )
            k_sc = tl.load(
                IK_SCALE_POOL + ik_row,
                mask=valid_s,
                other=1.0,
                eviction_policy="evict_first",
            ).to(tl.float32)

            best_acc = tl.full((BLOCK_S,), -float("inf"), dtype=tl.float32)
            for q_i in tl.static_range(0, Q_PER_REQ):
                qg_idx = (b.to(tl.int64) * Q_PER_REQ + q_i) * G_LOCAL + g
                q_fp8_t = tl.load(
                    IQ_FP8_T + qg_idx * (D * R_PAD) + offs_d[:, None] * R_PAD + offs_r[None, :]
                )
                scw = tl.load(IQ_SCW + qg_idx * R_PAD + offs_r)

                dots = tl.dot(k_tile, q_fp8_t, out_dtype=tl.float32)
                if ACT_MODE == 0:
                    u = tl.maximum(dots, 0.0) * scw[None, :]
                    acc = tl.sum(tl.where(mask_r[None, :], u, 0.0), axis=1) * k_sc
                elif ACT_MODE == 4:
                    u = dots * (k_sc[:, None] * scw[None, :])
                    u = tl.where(mask_r[None, :], u, -float("inf"))
                    u_max = tl.max(u, axis=1)
                    acc = (u_max + tl.math.log2(tl.sum(tl.math.exp2(u - u_max[:, None]), axis=1))) * LN2
                else:
                    u = dots * (k_sc[:, None] * scw[None, :])
                    u = tl.where(mask_r[None, :], u, -float("inf"))
                    acc = tl.max(u, axis=1)

                q_pos = first_q_pos + q_i
                causal = valid_s & (offs_s <= q_pos)
                if HAS_INKLING:
                    if (tile_start + (BLOCK_S - 1)) > (first_q_pos - EXTENT):
                        delta = q_pos - offs_s
                        in_band = causal & (delta >= 0) & (delta < EXTENT)
                        safe_d = tl.where(in_band, delta, 0)
                        b_ink = tl.load(
                            INK_BIAS + qg_idx * EXTENT + safe_d,
                            mask=in_band,
                            other=0.0,
                        ).to(tl.float32)
                        acc = acc + b_ink

                acc = tl.where(causal, acc, -float("inf"))
                best_acc = tl.maximum(best_acc, acc)

            is_floor = valid_s & ((offs_s < SINK_TOKENS) | (offs_s > (first_q_pos - LOCAL_WINDOW)))
            best_acc = tl.where(is_floor, 1.0e30, best_acc)
            best_acc = tl.where(valid_s, best_acc, -float("inf"))
            best_bf16 = best_acc.to(tl.bfloat16)

            in_max = offs_s < SCORE_STRIDE
            tl.store(
                sc_row_base + offs_s,
                best_bf16,
                mask=in_max,
                eviction_policy="evict_first",
            )
            if HAS_CHUNK_MAX:
                N_CHUNKS_TILE: tl.constexpr = BLOCK_S // CHUNK_G
                c_vals = tl.reshape(best_bf16.to(tl.float32), (N_CHUNKS_TILE, CHUNK_G))
                c_max = tl.max(c_vals, axis=1)
                c_offs = tile_id * N_CHUNKS_TILE + tl.arange(0, N_CHUNKS_TILE)
                tl.store(cm_row_base + c_offs, c_max, mask=c_offs < CHUNK_STRIDE)
            else:
                sub_tile = offs_local // 128
                in_sub = offs_local % 128
                is_samp = in_max & (in_sub < 8)
                samp_off = tile_id * (BLOCK_S // 16) + sub_tile * 8 + in_sub
                tl.store(sm_row_base + samp_off, best_bf16.to(tl.float32), mask=is_samp)

        t = seg_end


@triton.jit
def _sgl_indexer_k_only_scatter_kernel(
    IK_RAW,         # [N_TOK, K_GROUPS * D] bf16 contiguous (`F.linear(hs, wk_slice)`)
    K_NORM_W,       # [D] fp32
    K_NORM_B,       # [D] fp32
    POSITIONS,      # [N_TOK] int32/int64
    ROPE_COS,       # [MAX_ROPE_POS, ROPE_HALF] fp32
    ROPE_SIN,       # [MAX_ROPE_POS, ROPE_HALF] fp32
    OUT_CACHE_LOC,  # [N_TOK] int64/int32
    IK_POOL,        # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,  # [POOL_SLOTS, K_GROUPS] fp32
    MAX_ROPE_POS,
    POOL_SLOTS,
    K_RMS_NORM: tl.constexpr,
    IK_FP8: tl.constexpr,
    K_GROUPS: tl.constexpr,
    D: tl.constexpr,
    ROPE_HALF: tl.constexpr,
    DG_PACKED: tl.constexpr = False,
    STATIC_K_SCALE: tl.constexpr = 0.0,
    IK_RAW_STRIDE: tl.constexpr = 0,
    CONTIG_K_OUT: tl.constexpr = False,
):
    tok = tl.program_id(0).to(tl.int64)
    if CONTIG_K_OUT:
        slot = tok
    else:
        slot = tl.load(OUT_CACHE_LOC + tok).to(tl.int64)
        if (slot <= 0) or (slot >= POOL_SLOTS):
            return
    offs_d = tl.arange(0, D)
    kw = tl.load(K_NORM_W + offs_d).to(tl.float32)
    if not K_RMS_NORM:
        kb = tl.load(K_NORM_B + offs_d).to(tl.float32)
    if ROPE_HALF > 0:
        pos_raw = tl.load(POSITIONS + tok).to(tl.int64)
        pos_safe = tl.minimum(tl.maximum(pos_raw, 0), MAX_ROPE_POS - 1)
        offs_rh = tl.arange(0, ROPE_HALF)
        cos_v = tl.load(ROPE_COS + pos_safe * ROPE_HALF + offs_rh).to(tl.float32)
        sin_v = tl.load(ROPE_SIN + pos_safe * ROPE_HALF + offs_rh).to(tl.float32)
        kw_a = tl.load(K_NORM_W + offs_rh).to(tl.float32)
        kw_b = tl.load(K_NORM_W + (ROPE_HALF + offs_rh)).to(tl.float32)
        if not K_RMS_NORM:
            kb_a = tl.load(K_NORM_B + offs_rh).to(tl.float32)
            kb_b = tl.load(K_NORM_B + (ROPE_HALF + offs_rh)).to(tl.float32)

    row_stride = IK_RAW_STRIDE if IK_RAW_STRIDE > 0 else (K_GROUPS * D)
    for kg in tl.static_range(0, K_GROUPS):
        in_row = IK_RAW + tok * row_stride + kg * D
        k_raw = tl.load(in_row + offs_d).to(tl.float32)
        if K_RMS_NORM:
            k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) / D + 1e-6)
            k_norm_bf16 = (k_raw * k_inv * kw).to(tl.bfloat16)
        else:
            k_mean = tl.sum(k_raw, axis=0) / D
            k_centered = k_raw - k_mean
            k_inv = tl.rsqrt(tl.sum(k_centered * k_centered, axis=0) / D + 1e-6)
            k_norm_bf16 = (k_centered * k_inv * kw + kb).to(tl.bfloat16)

        if DG_PACKED:
            pg = slot >> 6
            off_pg = slot & 63
            ik_dst = IK_POOL + pg * (64 * (D + 4)) + off_pg * D
            sc_dst = IK_SCALE_POOL + pg * (16 * (D + 4)) + off_pg
        else:
            ik_row_idx = slot * K_GROUPS + kg
            ik_dst = IK_POOL + ik_row_idx * D
            sc_dst = IK_SCALE_POOL + ik_row_idx
        if ROPE_HALF > 0:
            ka_raw = tl.load(in_row + offs_rh).to(tl.float32)
            kb_raw = tl.load(in_row + (ROPE_HALF + offs_rh)).to(tl.float32)
            if K_RMS_NORM:
                ka = (ka_raw * k_inv * kw_a).to(tl.bfloat16).to(tl.float32)
                kb_v = (kb_raw * k_inv * kw_b).to(tl.bfloat16).to(tl.float32)
            else:
                ka = ((ka_raw - k_mean) * k_inv * kw_a + kb_a).to(tl.bfloat16).to(tl.float32)
                kb_v = ((kb_raw - k_mean) * k_inv * kw_b + kb_b).to(tl.bfloat16).to(tl.float32)
            ka_rot = (ka * cos_v - kb_v * sin_v).to(tl.bfloat16).to(tl.float32)
            kb_rot = (kb_v * cos_v + ka * sin_v).to(tl.bfloat16).to(tl.float32)
            if IK_FP8:
                k_f32 = k_norm_bf16.to(tl.float32)
                if STATIC_K_SCALE > 0.0:
                    sc = STATIC_K_SCALE
                else:
                    amax_tail = tl.max(tl.where(offs_d >= (2 * ROPE_HALF), tl.abs(k_f32), 0.0), axis=0)
                    amax_rot = tl.maximum(tl.max(tl.abs(ka_rot), axis=0), tl.max(tl.abs(kb_rot), axis=0))
                    sc = tl.maximum(tl.maximum(amax_tail, amax_rot) / 448.0, 1e-12)
                inv_sc = 1.0 / sc
                tl.store(ik_dst + offs_d, (k_f32 * inv_sc).to(tl.float8e4nv), mask=offs_d >= (2 * ROPE_HALF))
                tl.store(ik_dst + offs_rh, (ka_rot * inv_sc).to(tl.float8e4nv))
                tl.store(ik_dst + (ROPE_HALF + offs_rh), (kb_rot * inv_sc).to(tl.float8e4nv))
                tl.store(sc_dst, sc)
            else:
                tl.store(ik_dst + offs_d, k_norm_bf16, mask=offs_d >= (2 * ROPE_HALF))
                tl.store(ik_dst + offs_rh, ka_rot.to(tl.bfloat16))
                tl.store(ik_dst + (ROPE_HALF + offs_rh), kb_rot.to(tl.bfloat16))
        else:
            if IK_FP8:
                k_f32 = k_norm_bf16.to(tl.float32)
                if STATIC_K_SCALE > 0.0:
                    sc = STATIC_K_SCALE
                else:
                    sc = tl.maximum(tl.max(tl.abs(k_f32), axis=0) / 448.0, 1e-12)
                tl.store(ik_dst + offs_d, (k_f32 / sc).to(tl.float8e4nv))
                tl.store(sc_dst, sc)
            else:
                tl.store(ik_dst + offs_d, k_norm_bf16)


@triton.jit
def _sgl_inkling_score_tc_multi_q_kernel(
    IQ,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS] fp32 contiguous
    INK_BIAS,           # [BS * Q_PER_REQ, G_LOCAL, EXTENT] fp32 contiguous
    IK_POOL,            # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,      # [POOL_SLOTS, K_GROUPS] fp32
    REQ_POOL_INDICES,   # [BS] int32/int64
    RAW_SEQ_LENS,       # [BS] int32/int64 (> 0 for real requests, <= 0 for padded CG requests)
    TOTAL_LENS,         # [BS] int32 (`cache_seqlens_int32`: causal length including Q_PER_REQ tokens)
    REQ_TO_TOKEN,       # [MAX_REQS, REQ_TO_TOKEN_STRIDE] int32
    SCORES_OUT,         # [BS, G_LOCAL, SCORE_STRIDE] fp32 contiguous
    RTT_STRIDE_B,
    SCORE_STRIDE,
    K_BUDGET,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    ACT_MODE: tl.constexpr,
    PER_GROUP_K: tl.constexpr,
    K_GROUPS: tl.constexpr,
    IK_FP8: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    G_LOCAL: tl.constexpr,
    R_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_QR: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G_LOCAL
    g = pid_bg % G_LOCAL

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b)
    if raw_len <= 0 or total_len <= K_BUDGET or (pid_s * BLOCK_S) >= total_len:
        return

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    valid_s = offs_s < total_len
    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    flat_kv_slot = tl.load(
        REQ_TO_TOKEN + req_slot * RTT_STRIDE_B + offs_s,
        mask=valid_s,
        other=0,
    ).to(tl.int64)

    ik_g = g.to(tl.int64) if PER_GROUP_K else tl.full((), 0, dtype=tl.int64)
    ik_row = flat_kv_slot * K_GROUPS + ik_g

    offs_d = tl.arange(0, D)
    k_tile = tl.load(
        IK_POOL + ik_row[:, None] * D + offs_d[None, :],
        mask=valid_s[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    M_QR: tl.constexpr = Q_PER_REQ * R_HEADS
    offs_qr = tl.arange(0, BLOCK_QR)
    mask_qr = offs_qr < M_QR
    safe_qr = tl.minimum(offs_qr, M_QR - 1)
    qr_q = safe_qr // R_HEADS
    qr_r = safe_qr % R_HEADS
    qr_idx = ((b.to(tl.int64) * Q_PER_REQ + qr_q) * G_LOCAL + g) * R_HEADS + qr_r

    q_mat = tl.load(
        IQ + qr_idx[:, None] * D + offs_d[None, :],
        mask=mask_qr[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    w_vec = tl.load(IW + qr_idx, mask=mask_qr, other=0.0).to(tl.float32)

    dots = tl.dot(k_tile, tl.trans(q_mat), out_dtype=tl.float32)
    if IK_FP8:
        k_sc = tl.load(IK_SCALE_POOL + ik_row, mask=valid_s, other=1.0).to(tl.float32)
        dots = dots * k_sc[:, None]

    N_Q_PAD: tl.constexpr = BLOCK_QR // R_HEADS
    if ACT_MODE == 0:
        weighted = tl.where(mask_qr[None, :], tl.maximum(dots, 0.0) * w_vec[None, :], 0.0)
        acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
    elif ACT_MODE == 1:
        u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
        u_mean = tl.sum(u, axis=2) * (1.0 / R_HEADS)
        u_max = tl.max(u, axis=2)
        u_lse = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
        acc_q = 0.5 * u_mean + 0.5 * u_lse
    elif ACT_MODE == 2:
        weighted = tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0)
        acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
    elif ACT_MODE == 3:
        weighted = tl.where(mask_qr[None, :], (dots * tl.sigmoid(dots)) * w_vec[None, :], 0.0)
        acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
    elif ACT_MODE == 4:
        u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
        u_max = tl.max(u, axis=2)
        acc_q = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
    else:
        u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
        acc_q = tl.max(u, axis=2)

    q_offs = tl.arange(0, N_Q_PAD)
    valid_q = q_offs < Q_PER_REQ
    safe_q = tl.minimum(q_offs, Q_PER_REQ - 1)
    q_pos_v = (total_len - Q_PER_REQ) + safe_q
    causal_q = valid_s[:, None] & valid_q[None, :] & (offs_s[:, None] <= q_pos_v[None, :])
    if HAS_INKLING:
        delta_q = q_pos_v[None, :] - offs_s[:, None]
        in_band_q = causal_q & (delta_q >= 0) & (delta_q < EXTENT)
        safe_d_q = tl.where(in_band_q, delta_q, 0)
        ink_rows = ((b.to(tl.int64) * Q_PER_REQ + safe_q) * G_LOCAL + g) * EXTENT
        b_ink_q = tl.load(
            INK_BIAS + ink_rows[None, :] + safe_d_q,
            mask=in_band_q,
            other=0.0,
        )
        acc_q += b_ink_q
    acc_q = tl.where(causal_q, acc_q, -float("inf"))
    best_acc = tl.max(acc_q, axis=1)

    first_q_pos = total_len - Q_PER_REQ
    is_floor = valid_s & ((offs_s < SINK_TOKENS) | (offs_s > (first_q_pos - LOCAL_WINDOW)))
    best_acc = tl.where(is_floor, 1.0e30, best_acc)
    best_acc = tl.where(valid_s, best_acc, -float("inf"))

    in_max = offs_s < SCORE_STRIDE
    tl.store(SCORES_OUT + (b * G_LOCAL + g) * SCORE_STRIDE + offs_s, best_acc, mask=in_max)


@triton.jit
def _sgl_inkling_score_multi_q_kernel(
    IQ,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW,                 # [BS * Q_PER_REQ, G_LOCAL, R_HEADS] fp32 contiguous
    INK_BIAS,           # [BS * Q_PER_REQ, G_LOCAL, EXTENT] fp32 contiguous
    IK_POOL,            # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,      # [POOL_SLOTS, K_GROUPS] fp32
    REQ_POOL_INDICES,   # [BS] int32/int64
    RAW_SEQ_LENS,       # [BS] int32/int64 (> 0 for real requests, <= 0 for padded CG requests)
    TOTAL_LENS,         # [BS] int32 (`cache_seqlens_int32`: causal length including Q_PER_REQ tokens)
    REQ_TO_TOKEN,       # [MAX_REQS, REQ_TO_TOKEN_STRIDE] int32
    SCORES_OUT,         # [BS, G_LOCAL, SCORE_STRIDE] fp32 contiguous
    RTT_STRIDE_B,
    SCORE_STRIDE,
    K_BUDGET,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    ACT_MODE: tl.constexpr,
    PER_GROUP_K: tl.constexpr,
    K_GROUPS: tl.constexpr,
    IK_FP8: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    G_LOCAL: tl.constexpr,
    R_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    pid_s = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G_LOCAL
    g = pid_bg % G_LOCAL

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b)

    if raw_len <= 0 or total_len <= K_BUDGET or (pid_s * BLOCK_S) >= total_len:
        return

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    valid_s = offs_s < total_len
    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    flat_kv_slot = tl.load(
        REQ_TO_TOKEN + req_slot * RTT_STRIDE_B + offs_s,
        mask=valid_s,
        other=0,
    ).to(tl.int64)

    ik_g = g.to(tl.int64) if PER_GROUP_K else tl.full((), 0, dtype=tl.int64)
    ik_row = flat_kv_slot * K_GROUPS + ik_g

    offs_d = tl.arange(0, D)
    k_tile = tl.load(
        IK_POOL + ik_row[:, None] * D + offs_d[None, :],
        mask=valid_s[:, None],
        other=0.0,
    ).to(tl.float32)
    if IK_FP8:
        k_sc = tl.load(IK_SCALE_POOL + ik_row, mask=valid_s, other=1.0).to(tl.float32)
        k_tile = k_tile * k_sc[:, None]

    best_acc = tl.full((BLOCK_S,), -float("inf"), dtype=tl.float32)
    for q_idx in tl.static_range(0, Q_PER_REQ):
        q_row = (b * Q_PER_REQ + q_idx).to(tl.int64)
        q_pos = total_len - Q_PER_REQ + q_idx
        causal_ok = valid_s & (offs_s <= q_pos)
        if ACT_MODE == 0 or ACT_MODE == 2 or ACT_MODE == 3:
            acc_q = tl.zeros((BLOCK_S,), dtype=tl.float32)
            for r in tl.static_range(0, R_HEADS):
                q_vec = tl.load(IQ + ((q_row * G_LOCAL + g) * R_HEADS + r) * D + offs_d).to(tl.float32)
                w_val = tl.load(IW + (q_row * G_LOCAL + g) * R_HEADS + r)
                dots = tl.sum(k_tile * q_vec[None, :], axis=1)
                if ACT_MODE == 0:
                    acc_q += w_val * tl.maximum(dots, 0.0)
                elif ACT_MODE == 2:
                    acc_q += w_val * dots
                else:
                    acc_q += w_val * (dots * tl.sigmoid(dots))
        else:
            u_sum = tl.zeros((BLOCK_S,), dtype=tl.float32)
            u_max = tl.full((BLOCK_S,), -float("inf"), dtype=tl.float32)
            for r in tl.static_range(0, R_HEADS):
                q_vec = tl.load(IQ + ((q_row * G_LOCAL + g) * R_HEADS + r) * D + offs_d).to(tl.float32)
                w_val = tl.load(IW + (q_row * G_LOCAL + g) * R_HEADS + r)
                u_r = w_val * tl.sum(k_tile * q_vec[None, :], axis=1)
                u_sum += u_r
                u_max = tl.maximum(u_max, u_r)
            if ACT_MODE == 5:
                acc_q = u_max
            else:
                exp_sum = tl.zeros((BLOCK_S,), dtype=tl.float32)
                for r in tl.static_range(0, R_HEADS):
                    q_vec = tl.load(IQ + ((q_row * G_LOCAL + g) * R_HEADS + r) * D + offs_d).to(tl.float32)
                    w_val = tl.load(IW + (q_row * G_LOCAL + g) * R_HEADS + r)
                    u_r = w_val * tl.sum(k_tile * q_vec[None, :], axis=1)
                    exp_sum += tl.exp(u_r - u_max)
                u_lse = u_max + tl.log(exp_sum)
                if ACT_MODE == 4:
                    acc_q = u_lse
                else:
                    acc_q = 0.5 * (u_sum * (1.0 / R_HEADS)) + 0.5 * u_lse
        if HAS_INKLING:
            delta = q_pos - offs_s
            in_band = causal_ok & (delta >= 0) & (delta < EXTENT)
            safe_d = tl.where(in_band, delta, 0)
            b_ink = tl.load(
                INK_BIAS + (q_row * G_LOCAL + g) * EXTENT + safe_d,
                mask=in_band,
                other=0.0,
            )
            acc_q += b_ink
        acc_q = tl.where(causal_ok, acc_q, -float("inf"))
        best_acc = tl.maximum(best_acc, acc_q)

    first_q_pos = total_len - Q_PER_REQ
    is_floor = valid_s & ((offs_s < SINK_TOKENS) | (offs_s > (first_q_pos - LOCAL_WINDOW)))
    best_acc = tl.where(is_floor, 1.0e30, best_acc)
    best_acc = tl.where(valid_s, best_acc, -float("inf"))

    in_max = offs_s < SCORE_STRIDE
    tl.store(SCORES_OUT + (b * G_LOCAL + g) * SCORE_STRIDE + offs_s, best_acc, mask=in_max)


@triton.jit
def _sgl_prefill_chunk_score_tc_bf16_kernel(
    IQ,                 # [N_TOK, G_LOCAL, R_HEADS, D] bf16 contiguous
    IW,                 # [N_TOK, G_LOCAL, R_HEADS] fp32 contiguous
    INK_BIAS,           # [N_TOK, G_LOCAL, EXTENT] bf16/fp32 contiguous (or dummy)
    IK_POOL,            # [POOL_SLOTS, K_GROUPS, D] bf16 or fp8e4m3 contiguous
    IK_SCALE_POOL,      # [POOL_SLOTS, K_GROUPS] fp32
    CHUNK_REQ_SLOTS,    # [N_CHUNKS] int32
    CHUNK_Q_STARTS,     # [N_CHUNKS] int32 (token index in IQ/IW)
    CHUNK_Q_CNTS,       # [N_CHUNKS] int32 (<= Q_BLK)
    CHUNK_POS_STARTS,   # [N_CHUNKS] int32 (sequence position of first query in chunk)
    REQ_TO_TOKEN,       # [MAX_REQS, RTT_STRIDE_B] int32
    SCORES_BF16_OUT,    # [N_CHUNKS, G_LOCAL, SCORE_STRIDE] bf16 contiguous
    SAMPLE_F32_OUT,     # [N_CHUNKS, G_LOCAL, SAMPLE_STRIDE] fp32 contiguous
    RTT_STRIDE_B,
    SCORE_STRIDE,
    SAMPLE_STRIDE,
    K_BUDGET,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    EXTENT: tl.constexpr,
    HAS_INKLING: tl.constexpr,
    ACT_MODE: tl.constexpr,
    PER_GROUP_K: tl.constexpr,
    K_GROUPS: tl.constexpr,
    IK_FP8: tl.constexpr,
    Q_BLK: tl.constexpr,
    G_LOCAL: tl.constexpr,
    R_HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_S: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    BLOCK_QR: tl.constexpr,
):
    pid_grp = tl.program_id(0)
    pid_cg = tl.program_id(1)
    c = pid_cg // G_LOCAL
    g = pid_cg % G_LOCAL

    q_start = tl.load(CHUNK_Q_STARTS + c).to(tl.int64)
    q_cnt = tl.load(CHUNK_Q_CNTS + c)
    pos_start = tl.load(CHUNK_POS_STARTS + c)
    total_len = pos_start + q_cnt
    base_s = pid_grp * (BLOCK_S * TILES_PER_CTA)
    if q_cnt <= 0 or total_len <= K_BUDGET or base_s >= total_len:
        return

    req_slot = tl.load(CHUNK_REQ_SLOTS + c).to(tl.int64)
    rtt_row = REQ_TO_TOKEN + req_slot * RTT_STRIDE_B
    offs_d = tl.arange(0, D)

    offs_qr = tl.arange(0, BLOCK_QR)
    qr_q = offs_qr // R_HEADS
    qr_r = offs_qr % R_HEADS
    mask_qr = (qr_q < q_cnt) & (qr_q < Q_BLK)
    safe_q_qr = tl.minimum(qr_q, q_cnt - 1)
    qr_idx = ((q_start + safe_q_qr.to(tl.int64)) * G_LOCAL + g) * R_HEADS + qr_r

    q_mat_t = tl.trans(
        tl.load(IQ + qr_idx[:, None] * D + offs_d[None, :], mask=mask_qr[:, None], other=0.0).to(tl.bfloat16)
    )
    w_vec = tl.load(IW + qr_idx, mask=mask_qr, other=0.0).to(tl.float32)

    N_Q_PAD: tl.constexpr = BLOCK_QR // R_HEADS
    q_offs = tl.arange(0, N_Q_PAD)
    valid_q = q_offs < q_cnt
    safe_q = tl.minimum(q_offs, q_cnt - 1)
    q_pos_v = pos_start + safe_q
    ink_rows = ((q_start + safe_q.to(tl.int64)) * G_LOCAL + g) * EXTENT

    ik_g = g.to(tl.int64) if PER_GROUP_K else tl.full((), 0, dtype=tl.int64)
    sc_row_base = SCORES_BF16_OUT + pid_cg.to(tl.int64) * SCORE_STRIDE
    sm_row_base = SAMPLE_F32_OUT + pid_cg.to(tl.int64) * SAMPLE_STRIDE
    offs_local = tl.arange(0, BLOCK_S)

    for ti in tl.static_range(0, TILES_PER_CTA):
        tile_id = pid_grp * TILES_PER_CTA + ti
        tile_start = tile_id * BLOCK_S
        if tile_start < total_len:
            offs_s = tile_start + offs_local
            valid_s = offs_s < total_len
            flat_kv_slot = tl.load(rtt_row + offs_s, mask=valid_s, other=0).to(tl.int64)
            ik_row = flat_kv_slot * K_GROUPS + ik_g
            k_tile = tl.load(
                IK_POOL + ik_row[:, None] * D + offs_d[None, :],
                mask=valid_s[:, None],
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.bfloat16)

            dots = tl.dot(k_tile, q_mat_t, out_dtype=tl.float32)
            if IK_FP8:
                k_sc = tl.load(
                    IK_SCALE_POOL + ik_row,
                    mask=valid_s,
                    other=1.0,
                    eviction_policy="evict_first",
                ).to(tl.float32)
                dots = dots * k_sc[:, None]

            if ACT_MODE == 0:
                weighted = tl.where(mask_qr[None, :], tl.maximum(dots, 0.0) * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 1:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                u_mean = tl.sum(u, axis=2) * (1.0 / R_HEADS)
                u_max = tl.max(u, axis=2)
                u_lse = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
                acc_q = 0.5 * u_mean + 0.5 * u_lse
            elif ACT_MODE == 2:
                weighted = tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 3:
                weighted = tl.where(mask_qr[None, :], (dots * tl.sigmoid(dots)) * w_vec[None, :], 0.0)
                acc_q = tl.sum(tl.reshape(weighted, (BLOCK_S, N_Q_PAD, R_HEADS)), axis=2)
            elif ACT_MODE == 4:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                u_max = tl.max(u, axis=2)
                acc_q = u_max + tl.log(tl.sum(tl.exp(u - u_max[:, :, None]), axis=2))
            else:
                u = tl.reshape(tl.where(mask_qr[None, :], dots * w_vec[None, :], 0.0), (BLOCK_S, N_Q_PAD, R_HEADS))
                acc_q = tl.max(u, axis=2)

            causal_q = valid_s[:, None] & valid_q[None, :] & (offs_s[:, None] <= q_pos_v[None, :])
            if HAS_INKLING:
                if (tile_start + (BLOCK_S - 1)) > (pos_start - EXTENT):
                    delta_q = q_pos_v[None, :] - offs_s[:, None]
                    in_band_q = causal_q & (delta_q >= 0) & (delta_q < EXTENT)
                    safe_d_q = tl.where(in_band_q, delta_q, 0)
                    b_ink_q = tl.load(
                        INK_BIAS + ink_rows[None, :] + safe_d_q,
                        mask=in_band_q,
                        other=0.0,
                    ).to(tl.float32)
                    acc_q += b_ink_q

            acc_q = tl.where(causal_q, acc_q, -float("inf"))
            best_acc = tl.max(acc_q, axis=1)
            is_floor = valid_s & ((offs_s < SINK_TOKENS) | (offs_s > (pos_start - LOCAL_WINDOW)))
            best_acc = tl.where(is_floor, 1.0e30, best_acc)
            best_acc = tl.where(valid_s, best_acc, -float("inf"))
            best_bf16 = best_acc.to(tl.bfloat16)

            in_max = offs_s < SCORE_STRIDE
            tl.store(sc_row_base + offs_s, best_bf16, mask=in_max)
            is_samp = in_max & (offs_local < 8)
            tl.store(sm_row_base + tile_id * 8 + offs_local, best_bf16.to(tl.float32), mask=is_samp)


@triton.jit
def _sgl_sparse_prefill_gqa_d256_kernel(
    Q,                  # [N_TOK, H_LOCAL, 256] bf16
    K_BUF,              # [POOL_SLOTS, HK_LOCAL, 256] bf16
    V_BUF,              # [POOL_SLOTS, HK_LOCAL, 256] bf16
    SEL_PACKED,         # [N_CHUNKS, HK_LOCAL, K_EFF] int64: `(flat_slot << 20) | key_pos`, `-1` invalid
    SUB_CHUNK_ID,       # [N_SUBTILES] int32
    SUB_Q_START,        # [N_SUBTILES] int32 (token index in Q/OUT)
    SUB_Q_CNT,          # [N_SUBTILES] int32 (1..Q_SUB)
    SUB_POS_START,      # [N_SUBTILES] int32 (position of first query in subtile)
    CHUNK_TOT_LENS,     # [N_CHUNKS] int32
    OUT,                # [N_TOK, H_LOCAL, 256] bf16
    STRIDE_QT,
    STRIDE_QH,
    STRIDE_KT,
    STRIDE_KH,
    STRIDE_VT,
    STRIDE_VH,
    STRIDE_OT,
    STRIDE_OH,
    SCALE,
    K_EFF,
    Q_SUB: tl.constexpr,        # 4 queries per subtile (4 * 6 = 24 rows in BLOCK_M = 32)
    HK_LOCAL: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    st = tl.program_id(0)
    g = tl.program_id(1)

    c = tl.load(SUB_CHUNK_ID + st).to(tl.int64)
    q_start = tl.load(SUB_Q_START + st).to(tl.int64)
    q_cnt = tl.load(SUB_Q_CNT + st)
    pos_start = tl.load(SUB_POS_START + st).to(tl.int64)
    tot_len = tl.load(CHUNK_TOT_LENS + c)
    if q_cnt <= 0 or tot_len <= 0:
        return

    offs_m = tl.arange(0, BLOCK_M)
    row_q_off = offs_m // GROUP_SIZE
    row_h_off = offs_m % GROUP_SIZE
    mask_m = (row_q_off < q_cnt) & (row_q_off < Q_SUB)
    safe_q_off = tl.minimum(row_q_off, q_cnt - 1)
    q_tok_idx = q_start + safe_q_off.to(tl.int64)
    head_idx = g * GROUP_SIZE + row_h_off
    row_q_pos = pos_start + safe_q_off.to(tl.int64)

    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)
    q0 = tl.load(
        Q + q_tok_idx[:, None] * STRIDE_QT + head_idx[:, None] * STRIDE_QH + d0[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q1 = tl.load(
        Q + q_tok_idx[:, None] * STRIDE_QT + head_idx[:, None] * STRIDE_QH + d1[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

    eff_keys = tl.minimum(K_EFF, tot_len)
    sel_base = SEL_PACKED + (c * HK_LOCAL + g) * K_EFF
    k_g_base = K_BUF + g * STRIDE_KH
    v_g_base = V_BUF + g * STRIDE_VH
    offs_r = tl.arange(0, BLOCK_N)

    for start in range(0, eff_keys, BLOCK_N):
        offs_k = start + offs_r
        in_k = offs_k < eff_keys
        packed = tl.load(sel_base + offs_k, mask=in_k, other=-1)
        valid_k = in_k & (packed >= 0)
        safe_p = tl.where(valid_k, packed, 0)
        flat_slot = safe_p >> 20
        key_pos = safe_p & 0xFFFFF

        k_row_off = flat_slot[:, None] * STRIDE_KT
        k0 = tl.load(k_g_base + k_row_off + d0[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        k1 = tl.load(k_g_base + k_row_off + d1[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)

        qk = (tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)) * SCALE
        causal_mask = valid_k[None, :] & (key_pos[None, :] <= row_q_pos[:, None])
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        p = tl.where(qk == -float("inf"), 0.0, tl.exp(qk - m_safe[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_row_off = flat_slot[:, None] * STRIDE_VT
        v0 = tl.load(v_g_base + v_row_off + d0[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        v1 = tl.load(v_g_base + v_row_off + d1[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf16, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf16, v1, out_dtype=tl.float32)
        m_i = m_new

    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    inv_l = 1.0 / l_safe[:, None]
    o_ptrs0 = OUT + q_tok_idx[:, None] * STRIDE_OT + head_idx[:, None] * STRIDE_OH + d0[None, :]
    o_ptrs1 = OUT + q_tok_idx[:, None] * STRIDE_OT + head_idx[:, None] * STRIDE_OH + d1[None, :]
    tl.store(o_ptrs0, (acc0 * inv_l).to(tl.bfloat16), mask=mask_m[:, None])
    tl.store(o_ptrs1, (acc1 * inv_l).to(tl.bfloat16), mask=mask_m[:, None])


@triton.jit
def _hiding_recent_table(
    RTT, REQS, RAW, TOTAL, OUT, MTP, VALID,
    MAX_REQS_CAP,
    STRIDE: tl.constexpr, GROUPS: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr,
):
    bg = tl.program_id(1)
    b = bg // GROUPS
    g = bg % GROUPS
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(TOTAL + b).to(tl.int64)
    r = tl.load(REQS + b).to(tl.int64)
    raw = tl.load(RAW + b)
    in_req = (r >= 0) & (r < MAX_REQS_CAP)
    pos = tl.maximum(0, n - K) + j
    good = (j < K) & (pos < n) & (raw > 0) & in_req
    safe_r = tl.where(in_req, r, 0)
    safe_pos = tl.where(good, pos, 0)
    slot = tl.load(RTT + safe_r * STRIDE + safe_pos, mask=good, other=0).to(tl.int64)
    packed = tl.where(good, (slot << 20) | (pos & 0xFFFFF), -1)
    tl.store(OUT + bg * K + j, packed, mask=j < K)
    tl.store(MTP + (safe_r * GROUPS + g) * K + j, packed, mask=(j < K) & (raw > 0) & in_req)
    if (tl.program_id(0) == 0) & (g == 0) & (raw > 0) & in_req:
        tl.store(VALID + safe_r, tl.where(n > K, n, 0).to(tl.int32))


@triton.jit
def _map_sgl_pos_to_packed_slot_pos_kernel(
    SEL_POS,                # [BS, G_LOCAL, K_EFF] int64 contiguous
    REQ_POOL_INDICES,       # [BS] int32/int64
    RAW_SEQ_LENS,           # [BS] int32/int64
    TOTAL_LENS,             # [BS] int32
    REQ_TO_TOKEN,           # [MAX_REQS, RTT_STRIDE_B] int32
    SEL_PACKED,             # [BS, G_LOCAL, K_EFF] int64: `(flat_slot << 20) | pos`, or `-1`
    REQ_LAST_PAIR_PACKED,   # [MAX_REQS_CAP, G_LOCAL, K_EFF] int64 (used when SAVE_REQ_POOL == True)
    REQ_LAST_PAIR_VALID_LEN,# [MAX_REQS_CAP] int32 (used when SAVE_REQ_POOL == True)
    RTT_STRIDE_B,
    MAX_REQS_CAP,
    G_LOCAL,
    K_EFF,
    SAVE_REQ_POOL: tl.constexpr,
    BLOCK_K: tl.constexpr,
    K_SKIP: tl.constexpr = 0,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
    RTT_MAX_REQS: tl.constexpr = 0,
    KV_POOL_SLOTS: tl.constexpr = 0,
    RTT_COLS: tl.constexpr = 0,
):
    pid_k = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G_LOCAL
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_k = offs_k < K_EFF

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b).to(tl.int64)
    if raw_len <= 0 or total_len <= 0:
        tl.store(SEL_PACKED + pid_bg * K_EFF + offs_k, tl.full((BLOCK_K,), -1, dtype=tl.int64), mask=m_k)
        return

    if (K_SKIP > 0) or (DENSE_ABOVE_LEN > 0):
        is_dense_lo = (K_SKIP > K_EFF) & (total_len <= K_SKIP)
        is_dense_hi = (DENSE_ABOVE_LEN > 0) & (total_len >= DENSE_ABOVE_LEN)
        if is_dense_lo | is_dense_hi:
            if SAVE_REQ_POOL and pid_k == 0:
                g = pid_bg % G_LOCAL
                req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
                in_req = (req_slot >= 0) & (req_slot < MAX_REQS_CAP)
                is_first = (offs_k == 0) & (g == 0) & in_req
                tl.store(REQ_LAST_PAIR_VALID_LEN + req_slot + offs_k * 0, tl.zeros((BLOCK_K,), dtype=tl.int32), mask=is_first)
            return

    # Short sequences (`total_len <= K_EFF`) keep all `0..total_len-1` positions directly!
    pos = tl.where(
        total_len <= K_EFF,
        offs_k.to(tl.int64),
        tl.load(SEL_POS + pid_bg * K_EFF + offs_k, mask=m_k, other=total_len).to(tl.int64),
    )
    valid = m_k & (pos >= 0) & (pos < total_len)
    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    valid_req = (req_slot >= 0) & ((RTT_MAX_REQS <= 0) | (req_slot < RTT_MAX_REQS))
    valid = valid & valid_req & (pos < RTT_STRIDE_B)
    if RTT_COLS > 0:
        valid = valid & (pos < RTT_COLS)
    safe_req = tl.where(valid_req, req_slot, 0)
    safe_pos = tl.where(valid, pos, 0)
    flat_slot = tl.load(
        REQ_TO_TOKEN + safe_req * RTT_STRIDE_B + safe_pos,
        mask=valid,
        other=0,
    ).to(tl.int64)
    valid = valid & (flat_slot >= 0)
    if KV_POOL_SLOTS > 0:
        valid = valid & (flat_slot < KV_POOL_SLOTS)
    packed = tl.where(valid, (flat_slot << 20) | (pos & 0xFFFFF), -1)
    tl.store(SEL_PACKED + pid_bg * K_EFF + offs_k, packed, mask=m_k)

    if SAVE_REQ_POOL:
        g = pid_bg % G_LOCAL
        in_req = (req_slot >= 0) & (req_slot < MAX_REQS_CAP)
        if total_len > K_EFF:
            tl.store(
                REQ_LAST_PAIR_PACKED + (req_slot * G_LOCAL + g) * K_EFF + offs_k,
                packed,
                mask=m_k & in_req,
            )
        if pid_k == 0:
            is_first = (offs_k == 0) & (g == 0) & in_req
            vlen = tl.where(total_len > K_EFF, total_len.to(tl.int32), 0)
            tl.store(REQ_LAST_PAIR_VALID_LEN + req_slot + offs_k * 0, vlen, mask=is_first)


@triton.jit
def _save_sel_packed_to_req_pool_kernel(
    SEL_PACKED,             # [BS, 1, K_EFF] int64
    REQ_POOL_INDICES,       # [BS] int32/int64
    RAW_SEQ_LENS,           # [BS] int32/int64
    TOTAL_LENS,             # [BS] int32
    REQ_LAST_PAIR_PACKED,   # [MAX_REQS_CAP, 1, K_EFF] int64
    REQ_LAST_PAIR_VALID_LEN,# [MAX_REQS_CAP] int32
    MAX_REQS_CAP,
    K_EFF,
    BLOCK_K: tl.constexpr,
    K_SKIP: tl.constexpr = 0,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
):
    pid_k = tl.program_id(0)
    b = tl.program_id(1)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_k = offs_k < K_EFF

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b).to(tl.int64)
    if raw_len <= 0 or total_len <= 0:
        return

    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    in_req = (req_slot >= 0) & (req_slot < MAX_REQS_CAP)
    if DENSE_ABOVE_LEN > 0:
        is_dense_hi = (DENSE_ABOVE_LEN > 0) & (total_len >= DENSE_ABOVE_LEN)
        if is_dense_hi:
            if pid_k == 0:
                is_first = (offs_k == 0) & in_req
                tl.store(REQ_LAST_PAIR_VALID_LEN + req_slot + offs_k * 0, tl.zeros((BLOCK_K,), dtype=tl.int32), mask=is_first)
            return
    k_thresh = K_SKIP if K_SKIP > K_EFF else K_EFF
    if total_len > k_thresh:
        packed = tl.load(SEL_PACKED + b.to(tl.int64) * K_EFF + offs_k, mask=m_k, other=-1)
        tl.store(
            REQ_LAST_PAIR_PACKED + req_slot * K_EFF + offs_k,
            packed,
            mask=m_k & in_req,
        )
    if pid_k == 0:
        is_first = (offs_k == 0) & in_req
        vlen = tl.where(total_len > k_thresh, total_len.to(tl.int32), 0)
        tl.store(REQ_LAST_PAIR_VALID_LEN + req_slot + offs_k * 0, vlen, mask=is_first)


@triton.jit
def _build_mtp_shared_sparse_packed_kernel(
    REQ_POOL_INDICES,       # [BS] int32/int64
    RAW_SEQ_LENS,           # [BS] int32/int64
    TOTAL_LENS,             # [BS] int32
    REQ_TO_TOKEN,           # [MAX_REQS, RTT_STRIDE_B] int32
    REQ_LAST_PAIR_PACKED,   # [MAX_REQS_CAP, G_LOCAL, K_BUDGET] int64
    REQ_LAST_PAIR_VALID_LEN,# [MAX_REQS_CAP] int32
    MTP_SEL_PACKED,         # [BS, G_LOCAL, K_MTP] int64 (`K_MTP = K_BUDGET + TAIL_LEN`)
    RTT_STRIDE_B,
    MAX_REQS_CAP,
    G_LOCAL,
    K_BUDGET,
    K_MTP,
    TAIL_LEN: tl.constexpr,
    BLOCK_K: tl.constexpr,
    DENSE_MAX_LEN: tl.constexpr = 0,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
    RTT_ROWS=0,
    RTT_COLS=0,
    KV_POOL_SLOTS=0,
):
    pid_k = tl.program_id(0)
    pid_bg = tl.program_id(1)
    b = pid_bg // G_LOCAL
    g = pid_bg % G_LOCAL
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_k = offs_k < K_MTP

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b).to(tl.int64)
    if raw_len <= 0 or total_len <= 0:
        tl.store(MTP_SEL_PACKED + pid_bg * K_MTP + offs_k, tl.full((BLOCK_K,), -1, dtype=tl.int64), mask=m_k)
        return

    if DENSE_MAX_LEN > K_MTP:
        if total_len <= DENSE_MAX_LEN:
            return
    if DENSE_ABOVE_LEN > 0:
        if total_len >= DENSE_ABOVE_LEN:
            return

    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    rtt_req_ok = (req_slot >= 0) & ((RTT_ROWS <= 0) | (req_slot < RTT_ROWS))
    safe_req_rtt = tl.where(rtt_req_ok, req_slot, 0)
    if total_len <= K_MTP:
        pos = offs_k.to(tl.int64)
        valid = m_k & rtt_req_ok & (pos >= 0) & (pos < total_len) & ((RTT_COLS <= 0) | (pos < RTT_COLS))
        safe_pos = tl.where(valid, pos, 0)
        flat_slot = tl.load(REQ_TO_TOKEN + safe_req_rtt * RTT_STRIDE_B + safe_pos, mask=valid, other=-1).to(tl.int64)
        slot_ok = valid & (flat_slot >= 0) & ((KV_POOL_SLOTS <= 0) | (flat_slot < KV_POOL_SLOTS))
        packed = tl.where(slot_ok, (flat_slot << 20) | (pos & 0xFFFFF), -1)
        tl.store(MTP_SEL_PACKED + pid_bg * K_MTP + offs_k, packed, mask=m_k)
        return

    in_req = (req_slot >= 0) & (req_slot < MAX_REQS_CAP)
    valid_len = tl.load(
        REQ_LAST_PAIR_VALID_LEN + tl.where(in_req, req_slot, 0), mask=in_req, other=0
    ).to(tl.int64)
    has_shared = in_req & (valid_len > K_BUDGET) & (total_len >= valid_len - 8) & (total_len <= valid_len + 16)
    tail_start = total_len - TAIL_LEN

    if has_shared:
        in_prefix = m_k & (offs_k < K_BUDGET)
        safe_pk = tl.where(in_prefix, offs_k, 0)
        saved = tl.load(
            REQ_LAST_PAIR_PACKED + (req_slot * G_LOCAL + g) * K_BUDGET + safe_pk,
            mask=in_prefix,
            other=-1,
        )
        saved_pos = saved & 0xFFFFF
        keep = (
            in_prefix
            & (saved >= 0)
            & rtt_req_ok
            & (saved_pos < tail_start)
            & ((RTT_COLS <= 0) | (saved_pos < RTT_COLS))
        )
        live_slot = tl.load(
            REQ_TO_TOKEN + safe_req_rtt * RTT_STRIDE_B + tl.where(keep, saved_pos, 0),
            mask=keep,
            other=-1,
        ).to(tl.int64)
        keep_saved = (
            keep
            & (live_slot > 0)
            & ((KV_POOL_SLOTS <= 0) | (live_slot < KV_POOL_SLOTS))
        )
        saved = (live_slot << 20) | saved_pos

        in_tail = m_k & (offs_k >= K_BUDGET)
        tail_pos = tail_start + (offs_k - K_BUDGET).to(tl.int64)
        valid_tail = (
            in_tail
            & rtt_req_ok
            & (tail_pos >= 0)
            & (tail_pos < total_len)
            & ((RTT_COLS <= 0) | (tail_pos < RTT_COLS))
        )
        safe_tpos = tl.where(valid_tail, tail_pos, 0)
        t_slot = tl.load(
            REQ_TO_TOKEN + safe_req_rtt * RTT_STRIDE_B + safe_tpos,
            mask=valid_tail,
            other=-1,
        ).to(tl.int64)
        tail_slot_ok = valid_tail & (t_slot >= 0) & ((KV_POOL_SLOTS <= 0) | (t_slot < KV_POOL_SLOTS))
        tail_packed = tl.where(tail_slot_ok, (t_slot << 20) | (tail_pos & 0xFFFFF), -1)
        out_packed = tl.where(in_tail, tail_packed, tl.where(keep_saved, saved, -1))
        tl.store(MTP_SEL_PACKED + pid_bg * K_MTP + offs_k, out_packed, mask=m_k)
    else:
        win_len = K_MTP - TAIL_LEN
        pos = tl.where(
            offs_k < TAIL_LEN,
            offs_k.to(tl.int64),
            (total_len - win_len) + (offs_k - TAIL_LEN).to(tl.int64),
        )
        valid = m_k & rtt_req_ok & (pos >= 0) & (pos < total_len) & ((RTT_COLS <= 0) | (pos < RTT_COLS))
        safe_pos = tl.where(valid, pos, 0)
        flat_slot = tl.load(REQ_TO_TOKEN + safe_req_rtt * RTT_STRIDE_B + safe_pos, mask=valid, other=-1).to(tl.int64)
        slot_ok = valid & (flat_slot >= 0) & ((KV_POOL_SLOTS <= 0) | (flat_slot < KV_POOL_SLOTS))
        packed = tl.where(slot_ok, (flat_slot << 20) | (pos & 0xFFFFF), -1)
        tl.store(MTP_SEL_PACKED + pid_bg * K_MTP + offs_k, packed, mask=m_k)


@triton.jit
def _dg_mqa_prequant_q_kernel(
    IQ,             # [BS * Q_PER_REQ, 1, R_HEADS, D] bf16 contiguous
    IW,             # [BS * Q_PER_REQ, 1, R_HEADS] fp32 contiguous
    Q_FP8_OUT,      # [BS * NEXT_N, R_DG, D] fp8_e4m3fn contiguous
    W_EFF_OUT,      # [BS * NEXT_N, R_DG] fp32 contiguous
    R_HEADS: tl.constexpr,
    HEAD_SPLITS: tl.constexpr,
    R_DG: tl.constexpr,
    D: tl.constexpr,
):
    bn = tl.program_id(0).to(tl.int64)
    offs_r = tl.arange(0, R_DG)
    offs_d = tl.arange(0, D)
    head = (bn % HEAD_SPLITS) * R_DG + offs_r
    src_r = (bn // HEAD_SPLITS) * R_HEADS + head
    valid_r = head < R_HEADS
    q_f32 = tl.load(
        IQ + src_r[:, None] * D + offs_d[None, :],
        mask=valid_r[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.max(tl.abs(q_f32), axis=1)
    q_sc = tl.maximum(amax / 448.0, 1e-12)
    q_fp8 = tl.where(valid_r[:, None], (q_f32 / q_sc[:, None]), 0.0).to(tl.float8e4nv)
    tl.store(Q_FP8_OUT + (bn * R_DG + offs_r[:, None]) * D + offs_d[None, :], q_fp8)
    w_raw = tl.load(IW + src_r, mask=valid_r, other=0.0).to(tl.float32)
    w_eff = tl.where(valid_r, w_raw * q_sc, 0.0)
    tl.store(W_EFF_OUT + bn * R_DG + offs_r, w_eff)


@triton.jit
def _dg_mqa_build_bt_cl_kernel(
    REQ_POOL_INDICES,   # [BS] int32/int64
    RAW_SEQ_LENS,       # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32
    REQ_TO_TOKEN,       # [MAX_REQS, RTT_STRIDE_B] int32
    BT_OUT,             # [BS * GROUPS_PER_REQ, MAX_BLKS] int32 contiguous
    CL2_OUT,            # [BS * GROUPS_PER_REQ, NEXT_N] int32 contiguous
    RTT_STRIDE_B,
    MAX_BLKS,
    K_EFF,
    GROUPS_PER_REQ: tl.constexpr,
    NEXT_N: tl.constexpr,
    BLOCK_B: tl.constexpr,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
):
    pid_blk = tl.program_id(0)
    group = tl.program_id(1).to(tl.int64)
    b = group // GROUPS_PER_REQ
    raw_len = tl.load(RAW_SEQ_LENS + b).to(tl.int64)
    tot_len = tl.load(TOTAL_LENS + b).to(tl.int64)
    active = (raw_len > 0) & (tot_len > K_EFF)
    if DENSE_ABOVE_LEN > 0:
        active = active & (tot_len < DENSE_ABOVE_LEN)
    cl_eff = tl.where(active, tot_len, 1).to(tl.int32)

    if pid_blk == 0:
        for ni in tl.static_range(0, NEXT_N):
            tl.store(CL2_OUT + group * NEXT_N + ni, cl_eff)

    offs = pid_blk * BLOCK_B + tl.arange(0, BLOCK_B)
    m = offs < MAX_BLKS
    if not active:
        # Ensure block 0 points to safe page 0 for cl_eff=1 short-bypass rows
        tl.store(BT_OUT + group * MAX_BLKS + offs, tl.zeros((BLOCK_B,), dtype=tl.int32), mask=m & (offs == 0))
        return

    n_blks = (tot_len + 63) >> 6
    in_seq = m & (offs < n_blks)
    req_slot = tl.load(REQ_POOL_INDICES + b).to(tl.int64)
    tok_pos = offs.to(tl.int64) * 64
    slot = tl.load(REQ_TO_TOKEN + req_slot * RTT_STRIDE_B + tok_pos, mask=in_seq, other=0).to(tl.int32)
    pg = slot >> 6
    tl.store(BT_OUT + group * MAX_BLKS + offs, pg, mask=in_seq)


@triton.jit
def _dg_mqa_sink_local_inplace_kernel(
    LOGITS,             # [BS, SCORE_STRIDE] fp32 contiguous
    RAW_SEQ_LENS,       # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32
    SCORE_STRIDE,
    K_EFF,
    Q_PER_REQ: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    BLOCK_W: tl.constexpr,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
):
    b = tl.program_id(0).to(tl.int64)
    raw_len = tl.load(RAW_SEQ_LENS + b).to(tl.int64)
    tot_len = tl.load(TOTAL_LENS + b).to(tl.int64)
    if (raw_len <= 0) or (tot_len <= K_EFF):
        return
    if DENSE_ABOVE_LEN > 0:
        if tot_len >= DENSE_ABOVE_LEN:
            return
    row = LOGITS + b * SCORE_STRIDE
    offs = tl.arange(0, BLOCK_W)
    # Sink tokens [0, SINK_TOKENS)
    if SINK_TOKENS > 0:
        m_sink = (offs < SINK_TOKENS) & (offs < tot_len) & (offs < SCORE_STRIDE)
        tl.store(row + offs, tl.full((BLOCK_W,), 1.0e30, dtype=tl.float32), mask=m_sink)
    # Local window: matches W7 `offs_s > (pos_start - LOCAL_WINDOW)` where pos_start = tot_len - Q_PER_REQ
    pos_start = tot_len - Q_PER_REQ
    loc_start = tl.maximum(pos_start - LOCAL_WINDOW + 1, 0)
    loc_pos = loc_start + offs.to(tl.int64)
    m_loc = (loc_pos >= loc_start) & (loc_pos < tot_len) & (loc_pos < SCORE_STRIDE)
    tl.store(row + loc_pos, tl.full((BLOCK_W,), 1.0e30, dtype=tl.float32), mask=m_loc)


@triton.jit
def _dg_mqa_max_sink_local_kernel(
    LOGITS_IN,          # [BS * SCORE_ROWS, S] with DG-padded rows
    LOGITS_OUT,         # [BS, SCORE_STRIDE] fp32 contiguous
    RAW_SEQ_LENS,       # [BS] int32/int64
    TOTAL_LENS,         # [BS] int32
    SCORE_STRIDE,
    INPUT_STRIDE,
    SCORE_ROWS: tl.constexpr,
    K_EFF,
    Q_PER_REQ: tl.constexpr,
    SINK_TOKENS: tl.constexpr,
    LOCAL_WINDOW: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_SPLITS: tl.constexpr = 1,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
):
    pid_s = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    raw_len = tl.load(RAW_SEQ_LENS + b).to(tl.int64)
    tot_len = tl.load(TOTAL_LENS + b).to(tl.int64)
    if (raw_len <= 0) or (tot_len <= K_EFF):
        return
    if DENSE_ABOVE_LEN > 0:
        if tot_len >= DENSE_ABOVE_LEN:
            return
    offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    m = (offs < tot_len) & (offs < SCORE_STRIDE)
    if pid_s * BLOCK_S >= tot_len:
        return
    pos_start = tot_len - Q_PER_REQ
    v = tl.full((BLOCK_S,), -float("inf"), tl.float32)
    for q in tl.static_range(0, Q_PER_REQ):
        causal = (offs <= pos_start + q) if Q_PER_REQ > 1 else m
        m_q = m & causal
        row0 = LOGITS_IN + (b * SCORE_ROWS + q * HEAD_SPLITS) * INPUT_STRIDE
        acc = tl.load(row0 + offs, mask=m_q, other=-float("inf"))
        for hs in tl.static_range(1, HEAD_SPLITS):
            row = LOGITS_IN + (b * SCORE_ROWS + q * HEAD_SPLITS + hs) * INPUT_STRIDE
            acc += tl.load(row + offs, mask=m_q, other=0.0)
        v = tl.maximum(v, acc)
    is_floor = (offs < SINK_TOKENS) | (offs > (pos_start - LOCAL_WINDOW))
    v = tl.where(is_floor, 1.0e30, v)
    tl.store(LOGITS_OUT + b * SCORE_STRIDE + offs, v, mask=m)


@triton.jit
def _sgl_sparse_gqa_d256_splitk_kernel(
    Q,              # [BS * Q_PER_REQ, H_LOCAL, 256] bf16
    K_BUF,          # [POOL_SLOTS, HK_LOCAL, 256] bf16
    V_BUF,          # [POOL_SLOTS, HK_LOCAL, 256] bf16
    SEL_PACKED,     # [BS, HK_LOCAL, K_EFF] int64: `(flat_slot << 20) | key_pos`, `-1` invalid
    RAW_SEQ_LENS,   # [BS] int32/int64
    TOTAL_LENS,     # [BS] int32
    REQ_POOL_IDX,   # [BS] int32/int64 (used when DENSE_MAX_LEN > 0 or DENSE_ABOVE_LEN > 0)
    REQ_TO_TOKEN,   # [MAX_REQS, STRIDE_RTT] int32 (used when DENSE_MAX_LEN > 0 or DENSE_ABOVE_LEN > 0)
    OUT,            # [BS * Q_PER_REQ, H_LOCAL, 256] bf16 (written directly when NUM_SPLITS == 1)
    PART_OUT,       # [BS, HK_LOCAL, NUM_SPLITS, M_ROWS, 256] fp32 contiguous
    PART_ML,        # [BS, HK_LOCAL, NUM_SPLITS, M_ROWS, 2] fp32 contiguous
    STRIDE_QT,
    STRIDE_QH,
    STRIDE_KT,
    STRIDE_KH,
    STRIDE_VT,
    STRIDE_VH,
    STRIDE_OT,
    STRIDE_OH,
    STRIDE_RTT,
    SCALE,
    K_EFF,
    SPLIT_CHUNK,
    DENSE_SLOT_IDS,             # [BS] int32 (used only when SKIP_DENSE_ABOVE=True)
    NUM_SPLITS: tl.constexpr,
    Q_PER_REQ: tl.constexpr,    # 1 (decode) or 4 (MTP target_verify)
    HK_LOCAL: tl.constexpr,     # 1 at TP=4
    GROUP_SIZE: tl.constexpr,   # 6 for Qwen3.8-27B (24 / 4)
    BLOCK_M: tl.constexpr,      # 16 when Q_PER_REQ==1 (6 rows), 32 when Q_PER_REQ==4 (24 rows)
    BLOCK_N: tl.constexpr,      # 64 keys per iteration
    DENSE_MAX_LEN: tl.constexpr = 0,
    DENSE_ABOVE_LEN: tl.constexpr = 0,
    SKIP_DENSE_ABOVE: tl.constexpr = False,
    MAX_DENSE_SLOTS: tl.constexpr = 0,
    RTT_ROWS=0,
    RTT_COLS=0,
    KV_POOL_SLOTS=0,
):
    b = tl.program_id(0)
    if SKIP_DENSE_ABOVE:
        d_slot = tl.load(DENSE_SLOT_IDS + b)
        if (d_slot >= 0) and (d_slot < MAX_DENSE_SLOTS):
            return
    g = tl.program_id(1)
    s = tl.program_id(2)

    M_ROWS: tl.constexpr = Q_PER_REQ * GROUP_SIZE
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M_ROWS
    safe_m = tl.minimum(offs_m, M_ROWS - 1)
    row_q_off = safe_m // GROUP_SIZE
    row_h_off = safe_m % GROUP_SIZE
    q_tok_idx = b.to(tl.int64) * Q_PER_REQ + row_q_off
    head_idx = g * GROUP_SIZE + row_h_off

    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)

    raw_len = tl.load(RAW_SEQ_LENS + b)
    total_len = tl.load(TOTAL_LENS + b)
    if raw_len <= 0 or total_len <= 0:
        if NUM_SPLITS == 1:
            if s == 0:
                z_bf16 = tl.zeros((BLOCK_M, 128), dtype=tl.bfloat16)
                o_ptrs0 = OUT + q_tok_idx[:, None] * STRIDE_OT + head_idx[:, None] * STRIDE_OH + d0[None, :]
                o_ptrs1 = OUT + q_tok_idx[:, None] * STRIDE_OT + head_idx[:, None] * STRIDE_OH + d1[None, :]
                tl.store(o_ptrs0, z_bf16, mask=mask_m[:, None])
                tl.store(o_ptrs1, z_bf16, mask=mask_m[:, None])
        else:
            p_base = ((b.to(tl.int64) * HK_LOCAL + g) * NUM_SPLITS + s) * M_ROWS
            pml_base = PART_ML + (p_base + safe_m) * 2
            tl.store(pml_base + 0, tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32), mask=mask_m)
            tl.store(pml_base + 1, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
        return

    q_ptrs0 = Q + q_tok_idx[:, None] * STRIDE_QT + head_idx[:, None] * STRIDE_QH + d0[None, :]
    q_ptrs1 = Q + q_tok_idx[:, None] * STRIDE_QT + head_idx[:, None] * STRIDE_QH + d1[None, :]
    q0 = tl.load(q_ptrs0, mask=mask_m[:, None], other=0.0)
    q1 = tl.load(q_ptrs1, mask=mask_m[:, None], other=0.0)
    row_q_pos = (total_len - Q_PER_REQ + row_q_off).to(tl.int64)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

    k_g_base = K_BUF + g * STRIDE_KH
    v_g_base = V_BUF + g * STRIDE_VH
    offs_r = tl.arange(0, BLOCK_N)

    use_dense_direct = ((DENSE_MAX_LEN > 0) & (total_len <= DENSE_MAX_LEN)) | (
        (DENSE_ABOVE_LEN > 0) & (total_len >= DENSE_ABOVE_LEN)
    )
    req_id = tl.load(REQ_POOL_IDX + b).to(tl.int64) if ((DENSE_MAX_LEN > 0) or (DENSE_ABOVE_LEN > 0)) else 0
    rtt_req_ok = (req_id >= 0) & ((RTT_ROWS <= 0) | (req_id < RTT_ROWS))
    safe_req_id = tl.where(rtt_req_ok, req_id, 0)
    rtt_base = REQ_TO_TOKEN + safe_req_id * STRIDE_RTT
    sel_base = SEL_PACKED + (b.to(tl.int64) * HK_LOCAL + g) * K_EFF

    d_chunk = (((total_len + NUM_SPLITS - 1) // NUM_SPLITS + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    eff_keys = tl.minimum(K_EFF, total_len)
    k_start = tl.where(use_dense_direct, s * d_chunk, s * SPLIT_CHUNK)
    k_end = tl.where(
        use_dense_direct,
        tl.minimum(total_len, k_start + d_chunk),
        tl.minimum(eff_keys, k_start + SPLIT_CHUNK),
    )

    for start in range(k_start, k_end, BLOCK_N):
        offs_k = start + offs_r
        in_k = offs_k < k_end
        if use_dense_direct:
            offs_k64 = offs_k.to(tl.int64)
            rtt_ok = in_k & rtt_req_ok & (offs_k64 >= 0) & ((RTT_COLS <= 0) | (offs_k64 < RTT_COLS))
            safe_col = tl.where(rtt_ok, offs_k64, 0)
            flat_slot = tl.load(rtt_base + safe_col, mask=rtt_ok, other=-1).to(tl.int64)
            valid_k = rtt_ok & (flat_slot >= 0) & ((KV_POOL_SLOTS <= 0) | (flat_slot < KV_POOL_SLOTS))
            key_pos = offs_k64
        else:
            packed = tl.load(sel_base + offs_k, mask=in_k, other=-1)
            valid_p = in_k & (packed >= 0)
            safe_p = tl.where(valid_p, packed, 0)
            flat_slot = safe_p >> 20
            valid_k = valid_p & (flat_slot >= 0) & ((KV_POOL_SLOTS <= 0) | (flat_slot < KV_POOL_SLOTS))
            key_pos = safe_p & 0xFFFFF

        safe_slot = tl.where(valid_k, flat_slot, 0)
        k_row_off = safe_slot[:, None] * STRIDE_KT
        k0 = tl.load(k_g_base + k_row_off + d0[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        k1 = tl.load(k_g_base + k_row_off + d1[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)

        qk = (tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)) * SCALE
        causal_mask = valid_k[None, :] & (key_pos[None, :] <= row_q_pos[:, None])
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        p = tl.where(qk == -float("inf"), 0.0, tl.exp(qk - m_safe[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_row_off = safe_slot[:, None] * STRIDE_VT
        v0 = tl.load(v_g_base + v_row_off + d0[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        v1 = tl.load(v_g_base + v_row_off + d1[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf16, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf16, v1, out_dtype=tl.float32)
        m_i = m_new

    if NUM_SPLITS == 1:
        l_safe = tl.where(l_i == 0.0, 1.0, l_i)
        inv_l = 1.0 / l_safe[:, None]
        o_ptrs0 = OUT + q_tok_idx[:, None] * STRIDE_OT + head_idx[:, None] * STRIDE_OH + d0[None, :]
        o_ptrs1 = OUT + q_tok_idx[:, None] * STRIDE_OT + head_idx[:, None] * STRIDE_OH + d1[None, :]
        tl.store(o_ptrs0, (acc0 * inv_l).to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(o_ptrs1, (acc1 * inv_l).to(tl.bfloat16), mask=mask_m[:, None])
    else:
        p_base = ((b.to(tl.int64) * HK_LOCAL + g) * NUM_SPLITS + s) * M_ROWS
        po_base = PART_OUT + (p_base + safe_m)[:, None] * 256
        tl.store(po_base + d0[None, :], acc0, mask=mask_m[:, None])
        tl.store(po_base + d1[None, :], acc1, mask=mask_m[:, None])
        pml_base = PART_ML + (p_base + safe_m) * 2
        tl.store(pml_base + 0, m_i, mask=mask_m)
        tl.store(pml_base + 1, l_i, mask=mask_m)


@triton.jit
def _sgl_sparse_gqa_merge_kernel(
    PART_OUT,       # [BS, HK_LOCAL, NUM_SPLITS, M_ROWS, 256] fp32 contiguous
    PART_ML,        # [BS, HK_LOCAL, NUM_SPLITS, M_ROWS, 2] fp32 contiguous
    RAW_SEQ_LENS,   # [BS] int32/int64
    OUT,            # [BS * Q_PER_REQ, H_LOCAL, 256] bf16
    STRIDE_OT,
    STRIDE_OH,
    DENSE_SLOT_IDS, # [BS] int32 (used only when SKIP_DENSE_ABOVE=True)
    NUM_SPLITS: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    HK_LOCAL: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    M_ROWS: tl.constexpr,
    SKIP_DENSE_ABOVE: tl.constexpr = False,
    MAX_DENSE_SLOTS: tl.constexpr = 0,
):
    bg = tl.program_id(0)
    m = tl.program_id(1)
    b = bg // HK_LOCAL
    if SKIP_DENSE_ABOVE:
        d_slot = tl.load(DENSE_SLOT_IDS + b)
        if (d_slot >= 0) and (d_slot < MAX_DENSE_SLOTS):
            return
    g = bg % HK_LOCAL
    row_q_off = m // GROUP_SIZE
    row_h_off = m % GROUP_SIZE
    q_tok_idx = b.to(tl.int64) * Q_PER_REQ + row_q_off
    head_idx = g * GROUP_SIZE + row_h_off
    d = tl.arange(0, 256)
    o_ptrs = OUT + q_tok_idx * STRIDE_OT + head_idx * STRIDE_OH + d

    if tl.load(RAW_SEQ_LENS + b) <= 0:
        tl.store(o_ptrs, tl.zeros((256,), dtype=tl.bfloat16))
        return

    bg_base = bg.to(tl.int64) * NUM_SPLITS * M_ROWS + m
    m_global = -float("inf")
    for s in tl.static_range(0, NUM_SPLITS):
        ms = tl.load(PART_ML + (bg_base + s * M_ROWS) * 2 + 0)
        m_global = tl.maximum(m_global, ms)

    m_safe = tl.where(m_global == -float("inf"), 0.0, m_global)
    l_global = 0.0
    acc = tl.zeros((256,), dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        s_off = bg_base + s * M_ROWS
        ms = tl.load(PART_ML + s_off * 2 + 0)
        ls = tl.load(PART_ML + s_off * 2 + 1)
        valid_s = (ms > -float("inf")) & (ls > 0.0)
        f = tl.where(valid_s, tl.exp(ms - m_safe), 0.0)
        l_global += ls * f
        if valid_s:
            v = tl.load(PART_OUT + s_off * 256 + d)
            acc += v * f

    inv_l = 1.0 / tl.where(l_global == 0.0, 1.0, l_global)
    tl.store(o_ptrs, (acc * inv_l).to(tl.bfloat16))


@triton.jit
def _compute_dense_above_slots_kernel(
    RAW_SEQ_LENS,     # [BS] int32/int64
    TOTAL_LENS,       # [BS] int32/int64
    DENSE_SLOTS_OUT,  # [BS] int32: compacted 0,1,2,... for dense-above rows (or 0 if WRITE_FA3_CSEQ), -1 otherwise
    FA3_CSEQ_OUT,     # [BS] int32: total_len for dense-above rows, 0 otherwise (when WRITE_FA3_CSEQ=True)
    BS,
    DENSE_ABOVE_LEN: tl.constexpr,
    BLOCK_B: tl.constexpr,
    WRITE_FA3_CSEQ: tl.constexpr = False,
):
    """Single-CTA CUDA-Graph-safe slot assignment (0 atomics, 0 `.item()`)."""
    offs = tl.arange(0, BLOCK_B)
    m = offs < BS
    rsl = tl.load(RAW_SEQ_LENS + offs, mask=m, other=0)
    tl_v = tl.load(TOTAL_LENS + offs, mask=m, other=0)
    is_dense = m & (rsl > 0) & (tl_v >= DENSE_ABOVE_LEN)
    if WRITE_FA3_CSEQ:
        cseq = tl.where(is_dense, tl_v.to(tl.int32), 0)
        tl.store(FA3_CSEQ_OUT + offs, cseq, mask=m)
        out_slot = tl.where(is_dense, 0, -1).to(tl.int32)
        tl.store(DENSE_SLOTS_OUT + offs, out_slot, mask=m)
    else:
        slot = tl.cumsum(is_dense.to(tl.int32), axis=0) - 1
        out_slot = tl.where(is_dense, slot, -1).to(tl.int32)
        tl.store(DENSE_SLOTS_OUT + offs, out_slot, mask=m)


@triton.jit
def _sgl_dense_above_p64_splitk_kernel(
    Q,                # [BS * Q_PER_REQ, H_LOCAL, 256] bf16
    K_BUF,            # [POOL_SLOTS, HK_LOCAL, 256] bf16
    V_BUF,            # [POOL_SLOTS, HK_LOCAL, 256] bf16
    TOTAL_LENS,       # [BS] int32/int64
    REQ_POOL_IDX,     # [BS] int32/int64
    REQ_TO_TOKEN,     # [MAX_REQS, STRIDE_RTT] int32
    PAGE_TABLE,       # [BS, PT_MAX_PAGES] int32 (used when USE_PAGE_TABLE=True)
    DENSE_SLOT_IDS,   # [BS] int32: 0..MAX_DENSE_SLOTS-1 for Pass-2 rows; -1 or >=MAX_DENSE_SLOTS skipped
    PART_OUT,         # [MAX_DENSE_SLOTS, HK_LOCAL, DENSE_SPLITS, M_ROWS, 256] fp32 contiguous
    PART_ML,          # [MAX_DENSE_SLOTS, HK_LOCAL, DENSE_SPLITS, M_ROWS, 2] fp32 contiguous
    STRIDE_QT,
    STRIDE_QH,
    STRIDE_KT,
    STRIDE_KH,
    STRIDE_VT,
    STRIDE_VH,
    STRIDE_RTT,
    STRIDE_PT,
    PT_MAX_PAGES,
    SCALE,
    DENSE_SPLITS: tl.constexpr,
    MAX_DENSE_SLOTS: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    HK_LOCAL: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,      # 64 (aligned to page_size=64)
    USE_PAGE64: tl.constexpr = True,
    USE_PAGE_TABLE: tl.constexpr = False,
):
    """Decoupled 128-split Hopper page_size=64 dense attention Pass-2 kernel.

    Exits on instruction 1 for non-dense / padded / overflow rows (`slot < 0 or slot >= MAX_DENSE_SLOTS`),
    eliminating SM underutilization for >=DENSE_ABOVE_LEN requests with 0 `<DENSE_ABOVE_LEN` regression.
    Strict FP32 online softmax & TensorCore accumulation (no fast_math / fast_expf).
    """
    b = tl.program_id(0)
    slot = tl.load(DENSE_SLOT_IDS + b)
    if (slot < 0) or (slot >= MAX_DENSE_SLOTS):
        return

    g = tl.program_id(1)
    s = tl.program_id(2)

    M_ROWS: tl.constexpr = Q_PER_REQ * GROUP_SIZE
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M_ROWS
    safe_m = tl.minimum(offs_m, M_ROWS - 1)
    row_q_off = safe_m // GROUP_SIZE
    row_h_off = safe_m % GROUP_SIZE
    q_tok_idx = b.to(tl.int64) * Q_PER_REQ + row_q_off
    head_idx = g * GROUP_SIZE + row_h_off

    d0 = tl.arange(0, 128)
    d1 = 128 + tl.arange(0, 128)

    total_len = tl.load(TOTAL_LENS + b)
    d_chunk = (((total_len + DENSE_SPLITS - 1) // DENSE_SPLITS + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    k_start = s * d_chunk
    k_end = tl.minimum(total_len, k_start + d_chunk)

    p_base = ((slot.to(tl.int64) * HK_LOCAL + g) * DENSE_SPLITS + s) * M_ROWS
    pml_base = PART_ML + (p_base + safe_m) * 2
    if k_start >= k_end:
        tl.store(pml_base + 0, tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32), mask=mask_m)
        tl.store(pml_base + 1, tl.zeros((BLOCK_M,), dtype=tl.float32), mask=mask_m)
        return

    q_ptrs0 = Q + q_tok_idx[:, None] * STRIDE_QT + head_idx[:, None] * STRIDE_QH + d0[None, :]
    q_ptrs1 = Q + q_tok_idx[:, None] * STRIDE_QT + head_idx[:, None] * STRIDE_QH + d1[None, :]
    q0 = tl.load(q_ptrs0, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    q1 = tl.load(q_ptrs1, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
    row_q_pos = (total_len - Q_PER_REQ + row_q_off).to(tl.int64)

    m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_M, 128), dtype=tl.float32)

    k_g_base = K_BUF + g * STRIDE_KH
    v_g_base = V_BUF + g * STRIDE_VH
    offs_r = tl.arange(0, BLOCK_N)
    offs_r_i64 = offs_r.to(tl.int64)

    req_id = tl.load(REQ_POOL_IDX + b).to(tl.int64)
    rtt_base = REQ_TO_TOKEN + req_id * STRIDE_RTT
    pt_base = PAGE_TABLE + b.to(tl.int64) * STRIDE_PT

    for start in range(k_start, k_end, BLOCK_N):
        offs_k = start + offs_r
        valid_k = offs_k < k_end
        key_pos = offs_k.to(tl.int64)

        if USE_PAGE64:
            if USE_PAGE_TABLE:
                lp = start // 64
                in_pt = lp < PT_MAX_PAGES
                pt_slot = tl.load(pt_base + lp, mask=in_pt, other=0).to(tl.int64) * 64
                rtt_slot = tl.load(rtt_base + start, mask=(lp >= PT_MAX_PAGES), other=0).to(tl.int64)
                page_base_slot = tl.where(in_pt, pt_slot, rtt_slot)
            else:
                page_base_slot = tl.load(rtt_base + start).to(tl.int64)
            k_blk_base = k_g_base + page_base_slot * STRIDE_KT
            v_blk_base = v_g_base + page_base_slot * STRIDE_VT
            k_row_off = offs_r_i64[:, None] * STRIDE_KT
            v_row_off = offs_r_i64[:, None] * STRIDE_VT
            k0 = tl.load(k_blk_base + k_row_off + d0[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
            k1 = tl.load(k_blk_base + k_row_off + d1[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        else:
            flat_slot = tl.load(rtt_base + offs_k, mask=valid_k, other=0).to(tl.int64)
            k_row_off = flat_slot[:, None] * STRIDE_KT
            v_row_off = flat_slot[:, None] * STRIDE_VT
            k_blk_base = k_g_base
            v_blk_base = v_g_base
            k0 = tl.load(k_blk_base + k_row_off + d0[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
            k1 = tl.load(k_blk_base + k_row_off + d1[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)

        qk = (tl.dot(q0, tl.trans(k0), out_dtype=tl.float32) + tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)) * SCALE
        causal_mask = valid_k[None, :] & (key_pos[None, :] <= row_q_pos[:, None])
        qk = tl.where(causal_mask, qk, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_safe))
        p = tl.where(qk == -float("inf"), 0.0, tl.exp(qk - m_safe[:, None]))
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v0 = tl.load(v_blk_base + v_row_off + d0[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        v1 = tl.load(v_blk_base + v_row_off + d1[None, :], mask=valid_k[:, None], other=0.0).to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_bf16, v0, out_dtype=tl.float32)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_bf16, v1, out_dtype=tl.float32)
        m_i = m_new

    po_base = PART_OUT + (p_base + safe_m)[:, None] * 256
    tl.store(po_base + d0[None, :], acc0, mask=mask_m[:, None])
    tl.store(po_base + d1[None, :], acc1, mask=mask_m[:, None])
    tl.store(pml_base + 0, m_i, mask=mask_m)
    tl.store(pml_base + 1, l_i, mask=mask_m)


@triton.jit
def _sgl_dense_above_merge_kernel(
    PART_OUT,        # [MAX_DENSE_SLOTS, HK_LOCAL, DENSE_SPLITS, M_ROWS, 256] fp32 contiguous
    PART_ML,         # [MAX_DENSE_SLOTS, HK_LOCAL, DENSE_SPLITS, M_ROWS, 2] fp32 contiguous
    DENSE_SLOT_IDS,  # [BS] int32
    OUT,             # [BS * Q_PER_REQ, H_LOCAL, 256] bf16
    STRIDE_OT,
    STRIDE_OH,
    DENSE_SPLITS: tl.constexpr,
    MAX_DENSE_SLOTS: tl.constexpr,
    Q_PER_REQ: tl.constexpr,
    HK_LOCAL: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    M_ROWS: tl.constexpr,
):
    """FP32 reduction across `DENSE_SPLITS` (e.g. 128) for Pass-2 dense-above rows."""
    bg = tl.program_id(0)
    b = bg // HK_LOCAL
    slot = tl.load(DENSE_SLOT_IDS + b)
    if (slot < 0) or (slot >= MAX_DENSE_SLOTS):
        return

    m = tl.program_id(1)
    g = bg % HK_LOCAL
    row_q_off = m // GROUP_SIZE
    row_h_off = m % GROUP_SIZE
    q_tok_idx = b.to(tl.int64) * Q_PER_REQ + row_q_off
    head_idx = g * GROUP_SIZE + row_h_off

    base_slot_g = (slot.to(tl.int64) * HK_LOCAL + g) * DENSE_SPLITS * M_ROWS + m
    offs_s = tl.arange(0, DENSE_SPLITS)
    s_idx = base_slot_g + offs_s.to(tl.int64) * M_ROWS
    ms_vec = tl.load(PART_ML + s_idx * 2 + 0)
    ls_vec = tl.load(PART_ML + s_idx * 2 + 1)
    m_global = tl.max(ms_vec, axis=0)
    m_safe = tl.where(m_global == -float("inf"), 0.0, m_global)
    valid_vec = (ms_vec > -float("inf")) & (ls_vec > 0.0)
    f_vec = tl.where(valid_vec, tl.exp(ms_vec - m_safe), 0.0)
    l_global = tl.sum(ls_vec * f_vec, axis=0)

    d = tl.arange(0, 256)
    acc = tl.zeros((256,), dtype=tl.float32)
    for s in range(0, DENSE_SPLITS):
        s_off = base_slot_g + s * M_ROWS
        ms = tl.load(PART_ML + s_off * 2 + 0)
        ls = tl.load(PART_ML + s_off * 2 + 1)
        valid_s = (ms > -float("inf")) & (ls > 0.0)
        if valid_s:
            f = tl.exp(ms - m_safe)
            v = tl.load(PART_OUT + s_off * 256 + d)
            acc += v * f

    inv_l = 1.0 / tl.where(l_global == 0.0, 1.0, l_global)
    o_ptrs = OUT + q_tok_idx * STRIDE_OT + head_idx * STRIDE_OH + d
    tl.store(o_ptrs, (acc * inv_l).to(tl.bfloat16))


@_reexport_kernel(_native_fa3_gqa._sgl_extract_fa3_pt_seqlens_kernel)
def _sgl_extract_fa3_pt_seqlens_kernel(*args, **kwargs):
    """Re-exported Triton kernel (canonical definition in `_native_fa3_gqa.py`)."""


@_reexport_kernel(_induction_cursor_runtime._sgl_induction_cursor_boost_kernel)
def _sgl_induction_cursor_boost_kernel(*args, **kwargs):
    """Re-exported Triton kernel (canonical definition in `_induction_cursor_runtime.py`)."""


@_reexport_kernel(_induction_cursor_runtime._sgl_induction_cursor_extract_kernel)
def _sgl_induction_cursor_extract_kernel(*args, **kwargs):
    """Re-exported Triton kernel (canonical definition in `_induction_cursor_runtime.py`)."""


# ==============================================================================
# 2. Runtime State &CUDA-Graph-Safe Buffer Pools
# ==============================================================================


def _default_safe_cuda_build_dir() -> Path:
    env_dir = os.environ.get("SPARSE_BUILD_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    if Path("/tmp/pdw").is_dir():
        return Path("/tmp/pdw/build")
    return Path("/dev/shm/sparseattn_cuda_build")


def _pick_num_splits(bs: int, hk_local: int, k_eff: int, q_per_req: int) -> int:
    override = os.environ.get("SPARSE_ATTN_NUM_SPLITS", "").strip()
    if override:
        return max(1, int(override))
    if k_eff <= 256:
        return 1
    base_ctas = max(1, bs * hk_local)
    target_ctas = 256 if q_per_req >= 4 else 320
    raw = min(16, max(1, (target_ctas + base_ctas - 1) // base_ctas), max(1, k_eff // 128))
    for p2 in (16, 8, 4, 2):
        if raw >= p2:
            return p2
    return 1


def _parse_optional_nonneg_int_env(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    s = raw.strip()
    if s == "":
        return None
    try:
        val = int(s)
    except ValueError as exc:
        raise ValueError(
            f"[sglang_qwen38_sparse] Invalid integer {raw!r} for {name}"
        ) from exc
    if val < 0:
        raise ValueError(
            f"[sglang_qwen38_sparse] Invalid negative value {val} for {name}; must be >= 0"
        )
    return val


def resolve_sink_local_tokens(
    ckpt_sink_tokens: int,
    ckpt_local_window: int,
    k_budget: int,
    *,
    c2f_topk: bool = False,
    c2f_g: int = 16,
    c2f_cand: int = 8192,
    subpage_g: int = 0,
    max_q_per_req: int = 4,
) -> Tuple[int, int]:
    """Resolve effective `(sink_tokens, local_window)` with opt-in env overrides & strict bounds checks.

    When `SGLANG_SPARSE_SINK_TOKENS` / `SGLANG_SPARSE_LOCAL_WINDOW` are unset or empty,
    preserves exact checkpoint values for 100% backward compatibility.
    """
    sink_override = _parse_optional_nonneg_int_env("SGLANG_SPARSE_SINK_TOKENS")
    local_override = _parse_optional_nonneg_int_env("SGLANG_SPARSE_LOCAL_WINDOW")
    sink_tokens = int(ckpt_sink_tokens) if sink_override is None else int(sink_override)
    local_window = int(ckpt_local_window) if local_override is None else int(local_override)
    k_eff = int(k_budget)

    if sink_tokens < 0:
        raise ValueError(
            f"[sglang_qwen38_sparse] sink_tokens must be >= 0, got {sink_tokens}"
        )
    if local_window < 0:
        raise ValueError(
            f"[sglang_qwen38_sparse] local_window must be >= 0, got {local_window}"
        )
    if k_eff <= 0:
        raise ValueError(
            f"[sglang_qwen38_sparse] k_budget must be > 0, got {k_eff}"
        )
    if sink_tokens + local_window >= k_eff:
        raise ValueError(
            f"[sglang_qwen38_sparse] Invalid sink_tokens={sink_tokens} + local_window={local_window} "
            f"({sink_tokens + local_window}) >= k_budget={k_eff}; "
            f"must satisfy sink_tokens + local_window < k_budget"
        )

    eff_local_max = local_window + max(0, int(max_q_per_req) - 1)
    if sink_tokens + eff_local_max >= k_eff:
        print(
            f"[sglang_qwen38_sparse] WARNING: sink_tokens={sink_tokens} + local_window={local_window} + "
            f"(q_per_req-1)={max(0, int(max_q_per_req) - 1)} = {sink_tokens + eff_local_max} >= k_budget={k_eff}; "
            f"MTP q={max_q_per_req} verify will have 0 dynamic sparse slots (recommend sink + local <= {k_eff - max_q_per_req}).",
            flush=True,
        )

    if c2f_topk:
        g = int(c2f_g)
        cand = int(c2f_cand)
        if g <= 0:
            raise ValueError(f"[sglang_qwen38_sparse] Invalid c2f_g={g}")
        m_c = min(3072, (cand + g - 1) // g)
        sink_chunks = (sink_tokens + g - 1) // g if sink_tokens > 0 else 0
        local_chunks = ((eff_local_max + g - 1) // g + 1) if eff_local_max > 0 else 0
        if sink_chunks + local_chunks > m_c:
            raise ValueError(
                f"[sglang_qwen38_sparse] C2F Stage-1 chunk overflow: sink_chunks={sink_chunks} + "
                f"local_chunks={local_chunks} ({sink_chunks + local_chunks}) > m_c={m_c} "
                f"(c2f_g={g}, c2f_cand={cand}, sink_tokens={sink_tokens}, local_window={local_window})"
            )

    if int(subpage_g) in (16, 64):
        sg = int(subpage_g)
        k_chunks = k_eff // sg
        sink_chunks = (sink_tokens + sg - 1) // sg if sink_tokens > 0 else 0
        local_chunks = ((eff_local_max + sg - 1) // sg + 1) if eff_local_max > 0 else 0
        if sink_chunks + local_chunks >= k_chunks:
            raise ValueError(
                f"[sglang_qwen38_sparse] Subpage chunk overflow: sink_chunks={sink_chunks} + "
                f"local_chunks={local_chunks} ({sink_chunks + local_chunks}) >= k_chunks={k_chunks} "
                f"(subpage_g={sg}, k_budget={k_eff}, sink_tokens={sink_tokens}, local_window={local_window})"
            )

    return sink_tokens, local_window


def _parse_sparse_dense_above_len() -> int:
    raw = os.environ.get("SGLANG_SPARSE_DENSE_ABOVE_LEN", "0")
    s = raw.strip() if raw is not None else ""
    return max(0, int(s or "0"))


_DENSE_ABOVE_BACKENDS = ("auto", "fa3", "triton_p64", "legacy")


def _parse_sparse_dense_above_backend(override: Optional[str] = None) -> str:
    raw = os.environ.get("SGLANG_SPARSE_DENSE_ABOVE_BACKEND", "auto") if override is None else override
    s = raw.strip().lower() if raw is not None else ""
    if not s:
        return "auto"
    if s not in _DENSE_ABOVE_BACKENDS:
        raise ValueError(
            f"[sglang_qwen38_sparse] Invalid SGLANG_SPARSE_DENSE_ABOVE_BACKEND={raw!r}; "
            f"expected one of {_DENSE_ABOVE_BACKENDS}"
        )
    return s


def _parse_sparse_dense_above_splits() -> int:
    raw = os.environ.get("SGLANG_SPARSE_DENSE_ABOVE_SPLITS", "128")
    s = raw.strip() if raw is not None else ""
    val = int(s or "128")
    val = max(16, min(256, val))
    return int(triton.next_power_of_2(val))


def _parse_sparse_dense_above_max_slots() -> int:
    raw = os.environ.get("SGLANG_SPARSE_DENSE_ABOVE_MAX_SLOTS", "16")
    s = raw.strip() if raw is not None else ""
    val = int(s or "16")
    return max(1, min(64, val))


def _parse_sparse_dense_above_fa3_splits() -> int:
    raw = os.environ.get("SGLANG_SPARSE_DENSE_ABOVE_FA3_SPLITS", "64")
    s = raw.strip() if raw is not None else ""
    return max(0, int(s or "64"))


def _parse_sparse_dense_above_fa3_pack_gqa() -> Optional[bool]:
    raw = os.environ.get("SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA", "")
    s = raw.strip().lower() if raw is not None else ""
    if not s or s == "auto":
        return None
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"[sglang_qwen38_sparse] Invalid SGLANG_SPARSE_DENSE_ABOVE_FA3_PACK_GQA={raw!r}"
    )


def _mask_dense_bypass_rsl_i32(
    rsl_i32: Tensor,
    tl_i32: Tensor,
    k_eff: int,
    k_skip: int,
    dense_above: int,
) -> Tensor:
    """Zero out `raw_seq_lens` for requests handled by dense bypass (`k_eff < tl <= k_skip` or `tl >= dense_above`)."""
    has_lo = int(k_skip) > int(k_eff)
    has_hi = int(dense_above) > 0
    if has_lo and has_hi:
        skip_m = ((tl_i32 > k_eff) & (tl_i32 <= k_skip)) | (tl_i32 >= dense_above)
        return torch.where(skip_m, 0, rsl_i32).to(torch.int32).contiguous()
    if has_lo:
        return torch.where((tl_i32 > k_eff) & (tl_i32 <= k_skip), 0, rsl_i32).to(torch.int32).contiguous()
    if has_hi:
        return torch.where(tl_i32 >= dense_above, 0, rsl_i32).to(torch.int32).contiguous()
    return rsl_i32


class _SglangSparseRuntimeState:
    def __init__(self) -> None:
        self.ckpt_path: str = ""
        self.k_budget: int = 4096
        self.sparse_dense_above_len: int = 0
        self.sparse_dense_above_backend: str = "auto"
        self.stats_dir: Optional[str] = None
        self.ckpt_meta: Optional[dict] = None
        self.attn_layers: Tuple[int, ...] = tuple(range(3, 64, 4))
        self.stride: int = 2
        self.sink_tokens: int = 4
        self.local_window: int = 124
        self._sink_local_overridden: bool = False
        self.rope_mode: str = "inkling"
        self.rope_dim: int = 0
        self.rope_theta: float = 5_000_000.0
        self.rope_max_wavelength: float = 2048.0
        self.position_scale: float = 1.0
        self.activation: str = "relu"
        self.act_mode: int = 0
        self.per_group_k: bool = False
        self.q_rms_norm: bool = True
        self.k_rms_norm: bool = False
        self.ik_fp8: bool = os.environ.get("SGLANG_SPARSE_IK_FP8", "0").strip() == "1"
        self.tp_rank: int = -1
        self.tp_size: int = 1
        self.key_dim: int = 128
        self.g_local: int = 1
        self.k_groups: int = 1
        self.r_heads: int = 8
        self.rel_rank: int = 16
        self.extent: int = 1024

        self.leader_modules: Dict[int, object] = {}
        self.ik_pools: Dict[int, Tensor] = {}
        self.ik_scale_pools: Dict[int, Tensor] = {}
        self.pair_sel_packed_buf: Dict[int, Tensor] = {}
        self.pair_current_sel: Dict[int, Tensor] = {}
        self.pair_prefill_sel: Dict[int, tuple] = {}
        self.has_adapters: bool = False
        self.wall_adapters: Dict[int, tuple] = {}
        self.wk_adapters: Dict[int, tuple] = {}
        self.wall_cat_adapters: Dict[int, dict] = {}
        self.wk_cat_adapters: Dict[int, dict] = {}

        self._rope_cos_cache: Optional[Tensor] = None
        self._rope_sin_cache: Optional[Tensor] = None
        self._dummy_f32: Optional[Tensor] = None

        self._fast_selector: Optional[object] = None
        self._fast_selector_tried: bool = False
        self._score_buf: Optional[Tensor] = None
        self._score_bf16_buf: Optional[Tensor] = None
        self._sample_f32_buf: Optional[Tensor] = None
        self._sel_pos_buf: Optional[Tensor] = None
        self._sel_pos_i32_buf: Optional[Tensor] = None
        self._iq_buf: Optional[Tensor] = None
        self._iw_buf: Optional[Tensor] = None
        self._ir_buf: Optional[Tensor] = None
        self._ir_bf16_buf: Optional[Tensor] = None
        self._part_out_buf: Optional[Tensor] = None
        self._part_ml_buf: Optional[Tensor] = None
        self._dense_above_slot_buf: Optional[Tensor] = None
        self._dense_above_fa3_cseq_buf: Optional[Tensor] = None
        self._step_active_pos: Optional[Tensor] = None
        self._step_active_pos_buf: Optional[Tensor] = None
        self._step_tile_prefix: Optional[Tensor] = None
        self._step_tile_prefix_buf: Optional[Tensor] = None
        self._step_d16_page_prefix: Optional[Tensor] = None
        self._step_d16_page_prefix_k: int = 0
        self._d16_page_prefix_buf: Optional[Tensor] = None
        self._step_compact_page_table: Optional[Tensor] = None
        self._step_compact_page_table_buf: Optional[Tensor] = None
        self._step_compact_page_table_max_pages: int = 0
        self._d16_q_h_buf: Optional[Tensor] = None
        self._d16_w_h_buf: Optional[Tensor] = None
        self.use_d32_int4: bool = False
        self.k_quant_mode: str = "none"
        self.d32_int4_scales: Dict[int, float] = {}
        self._d32_q_h_buf: Optional[Tensor] = None
        self._d32_w_f32_buf: Optional[Tensor] = None
        self.ik_int4_had: bool = False
        self._d128_q_had_buf: Optional[Tensor] = None
        self._d128_k_rope_buf: Optional[Tensor] = None
        self._d128_k_only_rope_buf: Optional[Tensor] = None
        self.use_dg_mqa: bool = False
        self._dg_q_fp8_buf: Optional[Tensor] = None
        self._dg_w_eff_buf: Optional[Tensor] = None
        self._dg_bt_buf: Optional[Tensor] = None
        self._dg_cl2_buf: Optional[Tensor] = None
        self._step_dg_cache: Optional[tuple] = None
        self._subpage_scores_buf: Optional[Tensor] = None
        self._subpage_topk_slots_buf: Optional[Tensor] = None
        self._subpage_q_h_buf: Optional[Tensor] = None
        self._subpage_w_h_buf: Optional[Tensor] = None
        self._subpage_page_prefix_buf: Optional[Tensor] = None
        self._subpage_chunk_stride: int = 0
        self._c2f_chunk_max_buf: Optional[Tensor] = None
        self._c2f_chunk_stride: int = 0
        self._fa3_page_table_buf: Optional[Tensor] = None
        self._fa3_cache_seqlens_buf: Optional[Tensor] = None
        self._induction_cursor: Optional["InductionCursorState"] = None
        self.page_size: int = 0
        self.idx_stream: Optional[torch.cuda.Stream] = None
        self.ar_green_stream: Optional[torch.cuda.Stream] = None
        self._green_ctx_keepalive: Optional[tuple] = None
        self._idx_green_sms: int = 0
        self._pred_res_buf: Optional[Tensor] = None
        self.pred_target_by_linear_layer: Dict[int, object] = {}
        self.pred_pending: Dict[int, tuple] = {}
        self.pair_score_done_ev: Dict[int, object] = {}
        self.deferred_k_scatter: Optional[tuple] = None
        self.pending_deferred_k_scatter_ev: Optional[object] = None
        self._deferred_k_scatter_hook_installed: bool = False
        self.sync_schedule: Dict[tuple, tuple] = {}
        self.sync_active_job: Optional[dict] = None
        self._dispatched_prepare_attn_lid: int = -1
        self._sync_gdn_ctx: Optional[tuple] = None
        self._sync_attn_prep_ctx: Optional[tuple] = None
        self._dispatch_sync_fn: Optional[object] = None
        self.req_last_pair_packed: Optional[Tensor] = None
        self.req_last_pair_valid_len: Optional[Tensor] = None
        self.mtp_sel_packed_buf: Optional[Tensor] = None
        self.max_reqs_cap: int = 512
        self._ext_slots_reset_done: bool = False
        self.max_running_requests_hint: int = 0

        self.sparse_decode_steps: int = 0
        self.sparse_verify_steps: int = 0
        self.mtp_sparse_decode_steps: int = 0
        self.dense_extend_steps: int = 0
        self.sparse_prefill_steps: int = 0
        self.ik_scatter_calls: int = 0

    def get_d32_int4_scale(self, pair_id: int) -> float:
        return _resolve_d32_int4_scale(self.d32_int4_scales.get(int(pair_id), 0.0))

    def load_ckpt_once(self) -> dict:
        if self.ckpt_meta is None:
            ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=True)
            self.ckpt_meta = ck
            cfg = ck["indexer_cfg"]
            self.stride = int(cfg.get("layer_share_stride", 2))
            ckpt_sink = int(cfg.get("sink_tokens", 4))
            ckpt_local = int(cfg.get("local_window", 124))
            self.sink_tokens, self.local_window = resolve_sink_local_tokens(
                ckpt_sink,
                ckpt_local,
                self.k_budget,
                c2f_topk=_C2F_TOPK,
                c2f_g=_C2F_G,
                c2f_cand=_C2F_CAND,
                subpage_g=_SUBPAGE_G,
            )
            self._sink_local_overridden = (
                _parse_optional_nonneg_int_env("SGLANG_SPARSE_SINK_TOKENS") is not None
                or _parse_optional_nonneg_int_env("SGLANG_SPARSE_LOCAL_WINDOW") is not None
            )
            if self.sink_tokens != ckpt_sink or self.local_window != ckpt_local:
                print(
                    f"[sglang_qwen38_sparse] Applied sink/local runtime override: "
                    f"sink_tokens={self.sink_tokens} (ckpt={ckpt_sink}), "
                    f"local_window={self.local_window} (ckpt={ckpt_local}), k={self.k_budget}",
                    flush=True,
                )
            self.rope_mode = str(cfg.get("rope_mode", "inkling"))
            self.rope_dim = (
                0
                if self.rope_mode in ("none", "log_distance", "inkling")
                else int(cfg.get("rope_dim", 0))
            )
            self.rope_theta = float(cfg.get("rope_theta", 5_000_000.0))
            self.rope_max_wavelength = float(cfg.get("rope_max_wavelength", 2048.0))
            self.position_scale = float(cfg.get("position_scale", 1.0))
            act_override = os.environ.get("SGLANG_SPARSE_ACT_OVERRIDE", "").strip().lower()
            self.activation = act_override if act_override else str(cfg.get("activation", "relu"))
            if self.activation not in _ACT_TO_ID:
                raise ValueError(
                    f"[sglang_qwen38_sparse] Unsupported activation={self.activation!r}; "
                    f"expected one of {sorted(_ACT_TO_ID)}"
                )
            self.act_mode = int(_ACT_TO_ID[self.activation])
            self.per_group_k = bool(cfg.get("per_group_k", False))
            self.q_rms_norm = bool(cfg.get("q_rms_norm", True))
            self.k_rms_norm = bool(cfg.get("k_rms_norm", False))
            self.key_dim = int(cfg.get("key_dim", 128))
            self.r_heads = int(cfg.get("heads_per_group", 8))
            self.rel_rank = int(cfg.get("rel_bias_rank", 16))
            self.ik_fp8 = os.environ.get("SGLANG_SPARSE_IK_FP8", "0").strip() == "1"
            if "attention_layers" in ck and ck["attention_layers"]:
                self.attn_layers = tuple(int(x) for x in ck["attention_layers"])
            self.k_quant_mode = str(ck.get("k_quant_mode", cfg.get("k_quant_mode", "none")))
            self.d32_int4_scales = _extract_k_int4_scales_from_ckpt(
                ck, self.attn_layers, self.stride
            )
        return self.ckpt_meta

    def get_fast_selector(self, device: torch.device) -> Optional[object]:
        if os.environ.get("SPARSE_DISABLE_FAST_SR", "") == "1":
            return None
        if not self._fast_selector_tried:
            self._fast_selector_tried = True
            try:
                major, _ = torch.cuda.get_device_capability(device)
                if major == 9:
                    os.environ.setdefault("SPARSE_SKIP_AUTOTUNE", "1")
                    from sparseattn.decode.fast_selector import FastPagedSelector

                    with torch.cuda.device(device):
                        self._fast_selector = FastPagedSelector(_default_safe_cuda_build_dir())
            except Exception as exc:
                print(f"[sglang_qwen38_sparse] FastPagedSelector error: {exc!r}", flush=True)
                self._fast_selector = None
        return self._fast_selector

    def ensure_rope_cache(self, max_ctx_len: int, dev: torch.device) -> None:
        if self._dummy_f32 is None or self._dummy_f32.device != dev:
            self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        if self.rope_dim <= 0:
            self._rope_cos_cache = self._dummy_f32
            self._rope_sin_cache = self._dummy_f32
            return
        need_pos = max(int(max_ctx_len) + 4096, 135168)
        rope_half = self.rope_dim // 2
        if (
            self._rope_cos_cache is None
            or self._rope_cos_cache.ndim != 2
            or self._rope_cos_cache.shape[0] < need_pos
            or self._rope_cos_cache.shape[1] != rope_half
            or self._rope_cos_cache.device != dev
        ):
            inv_freq = _build_rope_inv_freq(
                self.rope_mode,
                self.rope_dim,
                theta=self.rope_theta,
                max_wavelength=self.rope_max_wavelength,
            ).to(device=dev, dtype=torch.float32)
            pos = torch.arange(need_pos, device=dev, dtype=torch.float32)
            if self.position_scale != 1.0:
                pos = pos * self.position_scale
            freqs = pos[:, None] * inv_freq[None, :]
            self._rope_cos_cache = torch.cos(freqs).contiguous()
            self._rope_sin_cache = torch.sin(freqs).contiguous()

    def ensure_static_pools(
        self,
        total_kv_slots: int,
        max_bs: int,
        max_ctx_len: int,
        dev: torch.device,
        max_reqs: int = 512,
        page_size: int = 1,
    ) -> None:
        if int(max_ctx_len) > (1 << 20):
            raise ValueError(
                f"[sglang_qwen38_sparse] max_ctx_len={max_ctx_len} exceeds 20-bit packed key_pos limit ({1 << 20})"
            )
        self.page_size = int(page_size)
        min_bs_cap = int(os.environ.get("QWEN38_SPARSE_BS_CAP", "128"))
        bs_cap = max(int(max_bs), min_bs_cap)
        self.k_groups = self.g_local if self.per_group_k else 1
        self.ensure_rope_cache(max_ctx_len, dev)

        want_ik_int4_had = bool(_USE_IK_INT4_HAD or _parse_ik_int4_had_env())
        want_dg = os.environ.get("SGLANG_SPARSE_DG_MQA", "0").strip() == "1"
        sp_prefill = bool(getattr(self, "sparse_prefill", False))
        sp_prefill_p32 = bool(getattr(self, "sparse_prefill_p32", False))
        self.use_dg_mqa = bool(
            want_dg
            and not want_ik_int4_had
            and int(page_size) == 64
            and self.ik_fp8
            and self.k_groups == 1
            and self.g_local == 1
            and self.key_dim in (64, 128)
            and self.act_mode == 0
            and self.k_budget == 2048
            and self.rope_mode != "inkling"
            and not sp_prefill
            and not sp_prefill_p32
            and not _SYNC_ONLY_SLICE
            and float(_PREDICTIVE_SHIFT or 0.0) <= 0.0
        )
        if want_dg and not self.use_dg_mqa:
            print(
                f"[sglang_qwen38_sparse] WARNING: SGLANG_SPARSE_DG_MQA=1 skipped "
                f"(page_size={page_size}, ik_fp8={self.ik_fp8}, k_groups={self.k_groups}, "
                f"g_local={self.g_local}, D={self.key_dim}, act={self.act_mode}, "
                f"k={self.k_budget}, rope={self.rope_mode}, prefill={sp_prefill}/{sp_prefill_p32}, "
                f"sync_slice={_SYNC_ONLY_SLICE}, shift={_PREDICTIVE_SHIFT})",
                flush=True,
            )

        want_d32_int4 = bool(_USE_D32_INT4)
        d32_sp_prefill = bool(sp_prefill or _SPARSE_PREFILL_ENABLED)
        d32_sp_prefill_p32 = bool(sp_prefill_p32 or _SPARSE_PREFILL_P32)
        self.use_d32_int4 = bool(
            want_d32_int4
            and int(page_size) == 64
            and int(self.key_dim) == 32
            and self.k_groups == 1
            and self.g_local == 1
            and 1 <= int(self.r_heads) <= 16
            and int(self.act_mode) in (0, 4)
            and self.rope_mode != "inkling"
            and not self.use_dg_mqa
            and not d32_sp_prefill
            and not d32_sp_prefill_p32
        )
        if want_d32_int4 and not self.use_d32_int4:
            print(
                f"[sglang_qwen38_sparse] WARNING: SGLANG_SPARSE_D32_INT4=1 skipped "
                f"(page_size={page_size}, D={self.key_dim}, k_groups={self.k_groups}, "
                f"g_local={self.g_local}, R={self.r_heads}, act={self.act_mode}, "
                f"rope={self.rope_mode}, dg_mqa={self.use_dg_mqa}, prefill={d32_sp_prefill}/{d32_sp_prefill_p32}); "
                f"falling back to standard pools.",
                flush=True,
            )

        self.ik_int4_had = bool(
            want_ik_int4_had
            and int(page_size) == 64
            and int(self.key_dim) == 128
            and int(self.r_heads) == 2
            and bool(self.per_group_k)
            and int(self.g_local) >= 1
            and int(self.k_groups) == int(self.g_local)
            and int(self.act_mode) in (0, 1)
            and self.rope_mode != "inkling"
            and not self.use_dg_mqa
            and not self.use_d32_int4
            and not d32_sp_prefill
            and not d32_sp_prefill_p32
        )
        if want_ik_int4_had and not self.ik_int4_had:
            print(
                f"[sglang_qwen38_sparse] WARNING: SGLANG_SPARSE_IK_INT4_HAD=1 skipped "
                f"(page_size={page_size}, D={self.key_dim}, R={self.r_heads}, per_group_k={self.per_group_k}, "
                f"g_local={self.g_local}, k_groups={self.k_groups}, act={self.act_mode}, "
                f"rope={self.rope_mode}, dg_mqa={self.use_dg_mqa}, d32_int4={self.use_d32_int4}, "
                f"prefill={d32_sp_prefill}/{d32_sp_prefill_p32}); falling back to standard pools.",
                flush=True,
            )

        n_pairs = len(self.attn_layers) // self.stride
        if self.use_dg_mqa:
            num_pages = (int(total_kv_slots) + 63) // 64
            dg_shape = (num_pages, 64, 1, self.key_dim + 4)
            for pid in range(n_pairs):
                cur = self.ik_pools.get(pid)
                if cur is None or cur.shape != dg_shape or cur.dtype != torch.uint8 or cur.device != dev:
                    self.ik_pools[pid] = torch.zeros(dg_shape, dtype=torch.uint8, device=dev)
                self.ik_scale_pools[pid] = self._dummy_f32
                sp = self.pair_sel_packed_buf.get(pid)
                if sp is None or sp.shape[0] < bs_cap or sp.shape[2] != self.k_budget or sp.device != dev:
                    self.pair_sel_packed_buf[pid] = torch.full(
                        (bs_cap, self.g_local, self.k_budget),
                        -1,
                        dtype=torch.int64,
                        device=dev,
                    )
        elif self.use_d32_int4:
            d32_shape = (int(total_kv_slots), 16)
            for pid in range(n_pairs):
                cur = self.ik_pools.get(pid)
                if cur is None or cur.shape != d32_shape or cur.dtype != torch.uint8 or cur.device != dev:
                    self.ik_pools[pid] = torch.zeros(d32_shape, dtype=torch.uint8, device=dev)
                self.ik_scale_pools[pid] = self._dummy_f32
                sp = self.pair_sel_packed_buf.get(pid)
                if sp is None or sp.shape[0] < bs_cap or sp.shape[2] != self.k_budget or sp.device != dev:
                    self.pair_sel_packed_buf[pid] = torch.full(
                        (bs_cap, self.g_local, self.k_budget),
                        -1,
                        dtype=torch.int64,
                        device=dev,
                    )
        elif self.ik_int4_had:
            # Marlin-interleaved sym_int4_had_g128: 64 B/tok (int32[16]) + 2 B/tok (fp16 scale) = 66 B/tok
            # Cleanly overrides ik_fp8 (132 B/tok) to save ~50% indexer pool VRAM.
            d128_shape = (int(total_kv_slots), self.k_groups, 16)
            d128_scale_shape = (int(total_kv_slots), self.k_groups)
            for pid in range(n_pairs):
                cur = self.ik_pools.get(pid)
                if cur is None or cur.shape != d128_shape or cur.dtype != torch.int32 or cur.device != dev:
                    self.ik_pools[pid] = torch.empty(d128_shape, dtype=torch.int32, device=dev)
                sc = self.ik_scale_pools.get(pid)
                if sc is None or sc.shape != d128_scale_shape or sc.dtype != torch.float16 or sc.device != dev:
                    self.ik_scale_pools[pid] = torch.empty(d128_scale_shape, dtype=torch.float16, device=dev)
                sp = self.pair_sel_packed_buf.get(pid)
                if sp is None or sp.shape[0] < bs_cap or sp.shape[2] != self.k_budget or sp.device != dev:
                    self.pair_sel_packed_buf[pid] = torch.full(
                        (bs_cap, self.g_local, self.k_budget),
                        -1,
                        dtype=torch.int64,
                        device=dev,
                    )
        else:
            ik_dtype = torch.float8_e4m3fn if self.ik_fp8 else torch.bfloat16
            ik_shape = (total_kv_slots, self.k_groups, self.key_dim)
            for pid in range(n_pairs):
                cur = self.ik_pools.get(pid)
                if cur is None or cur.shape != ik_shape or cur.dtype != ik_dtype or cur.device != dev:
                    self.ik_pools[pid] = torch.zeros(ik_shape, dtype=ik_dtype, device=dev)
                if self.ik_fp8:
                    sc = self.ik_scale_pools.get(pid)
                    if sc is None or sc.shape != (total_kv_slots, self.k_groups) or sc.device != dev:
                        self.ik_scale_pools[pid] = torch.ones(
                            (total_kv_slots, self.k_groups), dtype=torch.float32, device=dev
                        )
                else:
                    self.ik_scale_pools[pid] = self._dummy_f32
                sp = self.pair_sel_packed_buf.get(pid)
                if sp is None or sp.shape[0] < bs_cap or sp.shape[2] != self.k_budget or sp.device != dev:
                    self.pair_sel_packed_buf[pid] = torch.full(
                        (bs_cap, self.g_local, self.k_budget),
                        -1,
                        dtype=torch.int64,
                        device=dev,
                    )

        score_stride = ((max_ctx_len + 255) // 256) * 256
        sample_stride = (score_stride // 128) * 8
        if self.idx_stream is None:
            _idx_prio = int(os.environ.get("SGLANG_SPARSE_IDX_STREAM_PRIORITY", "0") or "0")
            _green_ar_sms = _get_green_ar_sms()
            _idx_green_sms = _get_idx_green_sms()
            if _green_ar_sms > 0 and _SYNC_ONLY_SLICE:
                from cuda.bindings import driver as _cu

                def _ck(res):
                    err = res[0] if isinstance(res, tuple) else res
                    if int(err) != 0:
                        raise RuntimeError(f"CUDA Driver error {err} creating Green Context")
                    return res[1:] if isinstance(res, tuple) else None

                cu_dev = _ck(_cu.cuCtxGetDevice())[0]
                dev_res = _ck(
                    _cu.cuDeviceGetDevResource(cu_dev, _cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
                )[0]
                ar_res_list, _nb, rem_res = _ck(
                    _cu.cuDevSmResourceSplitByCount(1, dev_res, 0, _green_ar_sms)
                )
                ar_res = ar_res_list[0]
                ar_desc = _ck(_cu.cuDevResourceGenerateDesc([ar_res], 1))[0]
                w7_desc = _ck(_cu.cuDevResourceGenerateDesc([rem_res], 1))[0]
                ar_gctx = _ck(
                    _cu.cuGreenCtxCreate(
                        ar_desc, cu_dev, _cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
                    )
                )[0]
                w7_gctx = _ck(
                    _cu.cuGreenCtxCreate(
                        w7_desc, cu_dev, _cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
                    )
                )[0]
                ar_h = _ck(
                    _cu.cuGreenCtxStreamCreate(ar_gctx, _cu.CUstream_flags.CU_STREAM_NON_BLOCKING, 0)
                )[0]
                w7_h = _ck(
                    _cu.cuGreenCtxStreamCreate(
                        w7_gctx, _cu.CUstream_flags.CU_STREAM_NON_BLOCKING, _idx_prio
                    )
                )[0]
                self._green_ctx_keepalive = (ar_gctx, w7_gctx, ar_desc, w7_desc, ar_h, w7_h)
                self._idx_green_sms = int(rem_res.sm.smCount)
                self.ar_green_stream = torch.cuda.ExternalStream(int(ar_h), device=dev)
                self.idx_stream = torch.cuda.ExternalStream(int(w7_h), device=dev)
                print(
                    f"[sglang_qwen38_sparse] Enabled Disjoint Green Contexts on {dev}: "
                    f"AR={ar_res.sm.smCount} SMs, W7/TopK={rem_res.sm.smCount} SMs (prio={_idx_prio})",
                    flush=True,
                )
                _warn_if_pull_blocks_exceeds_green_ar_sms(
                    _CUSTOM_AR_PULL_BLOCKS, int(ar_res.sm.smCount)
                )
            elif _idx_green_sms > 0 and _SYNC_ONLY_SLICE:
                # CUDA 12.4+ Hopper single-child Green Context (`idx_stream` ONLY):
                # Hardware-caps `idx_stream` (W7/C2F/TopK/K-scatter) to `idx_res.sm.smCount` SMs
                # while keeping `ar_green_stream = None` so GDN, MLP, FA3, and CustomAllreduceV2
                # run untouched on the primary context (`current_stream`) with ZERO TP AR race
                # and at least `total_SMs - idx_sms` guaranteed contention-free SMs. Compatible
                # with CUDA Graph capture via standard fork/join events (`wait_event`/`wait_stream`).
                from cuda.bindings import driver as _cu

                def _ck(res):
                    err = res[0] if isinstance(res, tuple) else res
                    if int(err) != 0:
                        raise RuntimeError(f"CUDA Driver error {err} creating idx-only Green Context")
                    return res[1:] if isinstance(res, tuple) else None

                cu_dev = _ck(_cu.cuCtxGetDevice())[0]
                dev_res = _ck(
                    _cu.cuDeviceGetDevResource(cu_dev, _cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM)
                )[0]
                idx_res_list, _nb, _rem_res = _ck(
                    _cu.cuDevSmResourceSplitByCount(1, dev_res, 0, _idx_green_sms)
                )
                idx_res = idx_res_list[0]
                idx_desc = _ck(_cu.cuDevResourceGenerateDesc([idx_res], 1))[0]
                idx_gctx = _ck(
                    _cu.cuGreenCtxCreate(
                        idx_desc, cu_dev, _cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM
                    )
                )[0]
                idx_h = _ck(
                    _cu.cuGreenCtxStreamCreate(
                        idx_gctx, _cu.CUstream_flags.CU_STREAM_NON_BLOCKING, _idx_prio
                    )
                )[0]
                self._green_ctx_keepalive = (idx_gctx, idx_desc, idx_h)
                self._idx_green_sms = int(idx_res.sm.smCount)
                self.ar_green_stream = None
                self.idx_stream = torch.cuda.ExternalStream(int(idx_h), device=dev)
                print(
                    f"[sglang_qwen38_sparse] Enabled idx_stream-only Green Context on {dev}: "
                    f"W7/TopK={idx_res.sm.smCount} SMs (requested={_idx_green_sms}, prio={_idx_prio}), "
                    f"ar_green_stream=None (primary ctx untouched)",
                    flush=True,
                )
            else:
                self.ar_green_stream = None
                self._idx_green_sms = 0
                self.idx_stream = torch.cuda.Stream(device=dev, priority=_idx_prio)
        req_cap = max(self.max_reqs_cap, int(max_reqs), bs_cap, 512)
        self.max_reqs_cap = req_cap
        if (
            self.req_last_pair_packed is None
            or self.req_last_pair_packed.shape != (req_cap, self.g_local, self.k_budget)
            or self.req_last_pair_packed.device != dev
        ):
            self.req_last_pair_packed = torch.full(
                (req_cap, self.g_local, self.k_budget), -1, dtype=torch.int64, device=dev
            )
            self.req_last_pair_valid_len = torch.zeros((req_cap,), dtype=torch.int32, device=dev)
        k_mtp = self.k_budget + 64
        if (
            self.mtp_sel_packed_buf is None
            or self.mtp_sel_packed_buf.shape[0] < bs_cap
            or self.mtp_sel_packed_buf.shape[2] != k_mtp
            or self.mtp_sel_packed_buf.device != dev
        ):
            self.mtp_sel_packed_buf = torch.full(
                (bs_cap, self.g_local, k_mtp), -1, dtype=torch.int64, device=dev
            )

        need_scores = bs_cap * self.g_local * score_stride
        need_samples = bs_cap * self.g_local * sample_stride
        if self._score_buf is None or self._score_buf.numel() < need_scores or self._score_buf.device != dev:
            self._score_buf = torch.full((need_scores,), -float("inf"), dtype=torch.float32, device=dev)
        if self._score_bf16_buf is None or self._score_bf16_buf.numel() < need_scores or self._score_bf16_buf.device != dev:
            self._score_bf16_buf = torch.full((need_scores,), -float("inf"), dtype=torch.bfloat16, device=dev)
        if self._sample_f32_buf is None or self._sample_f32_buf.numel() < need_samples or self._sample_f32_buf.device != dev:
            self._sample_f32_buf = torch.full((need_samples,), -float("inf"), dtype=torch.float32, device=dev)
        if (
            self._sel_pos_buf is None
            or self._sel_pos_buf.shape[0] < bs_cap
            or self._sel_pos_buf.shape[2] != self.k_budget
            or self._sel_pos_buf.device != dev
        ):
            self._sel_pos_buf = torch.zeros(
                (bs_cap, self.g_local, self.k_budget), dtype=torch.int64, device=dev
            )
            self._sel_pos_i32_buf = torch.zeros(
                (bs_cap, self.g_local, self.k_budget), dtype=torch.int32, device=dev
            )
        max_tok_cap = max(bs_cap * 8, 32768)
        if self._iq_buf is None or self._iq_buf.shape[0] < max_tok_cap or self._iq_buf.device != dev:
            self._iq_buf = torch.empty(
                (max_tok_cap, self.g_local, self.r_heads, self.key_dim), dtype=torch.bfloat16, device=dev
            )
            self._iw_buf = torch.empty(
                (max_tok_cap, self.g_local, self.r_heads), dtype=torch.float32, device=dev
            )
            self._ir_buf = torch.empty(
                (max_tok_cap, self.g_local, max(1, self.rel_rank)), dtype=torch.float32, device=dev
            )
            self._ir_bf16_buf = torch.empty(
                (max_tok_cap, self.g_local, max(1, self.rel_rank)), dtype=torch.bfloat16, device=dev
            )
        max_split_rows = bs_cap * max(1, self.g_local) * 16 * 64
        if self._part_out_buf is None or self._part_out_buf.shape[0] < max_split_rows or self._part_out_buf.device != dev:
            self._part_out_buf = torch.empty((max_split_rows, 256), dtype=torch.float32, device=dev)
            self._part_ml_buf = torch.empty((max_split_rows, 2), dtype=torch.float32, device=dev)
        if self._step_active_pos_buf is None or self._step_active_pos_buf.shape[0] < bs_cap or self._step_active_pos_buf.device != dev:
            self._step_active_pos_buf = torch.empty((bs_cap,), dtype=torch.int64, device=dev)
        if self._step_tile_prefix_buf is None or self._step_tile_prefix_buf.shape[0] < (bs_cap + 1) or self._step_tile_prefix_buf.device != dev:
            self._step_tile_prefix_buf = torch.zeros((bs_cap + 1,), dtype=torch.int32, device=dev)
        if self._d16_page_prefix_buf is None or self._d16_page_prefix_buf.shape[0] < (bs_cap + 1) or self._d16_page_prefix_buf.device != dev:
            self._d16_page_prefix_buf = torch.zeros((bs_cap + 1,), dtype=torch.int32, device=dev)
        if self.use_dg_mqa:
            max_blks = (score_stride + 63) // 64
            need_w = bs_cap * 4 * (32 if self.r_heads <= 32 else 64)
            need_q = need_w * self.key_dim
            need_bt = bs_cap * 2 * max_blks
            if (
                self._dg_q_fp8_buf is None
                or self._dg_q_fp8_buf.numel() < need_q
                or self._dg_bt_buf.numel() < need_bt
                or self._dg_q_fp8_buf.device != dev
            ):
                self._dg_q_fp8_buf = torch.empty((need_q,), dtype=torch.float8_e4m3fn, device=dev)
                self._dg_w_eff_buf = torch.empty((need_w,), dtype=torch.float32, device=dev)
                self._dg_bt_buf = torch.zeros((need_bt,), dtype=torch.int32, device=dev)
                self._dg_cl2_buf = torch.ones((bs_cap * 4,), dtype=torch.int32, device=dev)
            _get_dg_mod_and_sms(dev)
        # Ensure FastPagedSelector .so is compiled & CUDA func attributes initialized BEFORE graph capture!
        self.get_fast_selector(dev)
        if _SUBPAGE_G in (16, 64) and int(self.key_dim) == 16 and self.ik_fp8 and not self.use_dg_mqa:
            if int(page_size) != 64:
                print(
                    f"[sglang_qwen38_sparse] WARNING: SGLANG_SPARSE_SUBPAGE_G={_SUBPAGE_G} requires "
                    f"page_size=64, got page_size={page_size}; subpage path will be bypassed.",
                    flush=True,
                )
            else:
                from sparseattn.decode.subpage_topk_cuda import (
                    get_subpage_topk_cuda_lib,
                    resolve_d16_r_pad,
                )

                sp_chunk_stride = _compute_subpage_chunk_stride(score_stride, _SUBPAGE_G)
                self._subpage_chunk_stride = sp_chunk_stride
                need_sp_scores = bs_cap * sp_chunk_stride
                if (
                    self._subpage_scores_buf is None
                    or self._subpage_scores_buf.numel() < need_sp_scores
                    or self._subpage_scores_buf.device != dev
                ):
                    self._subpage_scores_buf = torch.full(
                        (need_sp_scores,), -float("inf"), dtype=torch.float32, device=dev
                    )
                if (
                    self._subpage_topk_slots_buf is None
                    or self._subpage_topk_slots_buf.shape[0] < bs_cap
                    or self._subpage_topk_slots_buf.shape[1] != self.k_budget
                    or self._subpage_topk_slots_buf.device != dev
                ):
                    self._subpage_topk_slots_buf = torch.full(
                        (bs_cap, self.k_budget), -1, dtype=torch.int32, device=dev
                    )
                sp_r_pad = resolve_d16_r_pad(self.r_heads)
                if sp_r_pad > 0:
                    need_sp_q = max_tok_cap * sp_r_pad * 16
                    need_sp_w = max_tok_cap * sp_r_pad
                    if (
                        self._subpage_q_h_buf is None
                        or self._subpage_q_h_buf.numel() < need_sp_q
                        or self._subpage_q_h_buf.device != dev
                    ):
                        self._subpage_q_h_buf = torch.empty((need_sp_q,), dtype=torch.float16, device=dev)
                    if (
                        self._subpage_w_h_buf is None
                        or self._subpage_w_h_buf.numel() < need_sp_w
                        or self._subpage_w_h_buf.device != dev
                    ):
                        self._subpage_w_h_buf = torch.empty((need_sp_w,), dtype=torch.float16, device=dev)
                    if (
                        self._subpage_page_prefix_buf is None
                        or self._subpage_page_prefix_buf.numel() < (bs_cap + 1)
                        or self._subpage_page_prefix_buf.device != dev
                    ):
                        self._subpage_page_prefix_buf = torch.zeros(
                            (bs_cap + 1,), dtype=torch.int32, device=dev
                        )
                get_subpage_topk_cuda_lib()
        if (_USE_D16_CUDA or (_USE_WGMMA_V3 and self.ik_fp8)) and int(self.key_dim) == 16:
            from sparseattn.decode.d16_p64_cuda import get_d16_cuda_lib, resolve_d16_r_pad

            d16_r_pad = resolve_d16_r_pad(self.r_heads)
            if d16_r_pad > 0 and (int(page_size) == 64 or int(page_size) == 0):
                need_d16_q = max_tok_cap * d16_r_pad * 16
                need_d16_w = max_tok_cap * d16_r_pad
                if (
                    self._d16_q_h_buf is None
                    or self._d16_q_h_buf.numel() < need_d16_q
                    or self._d16_q_h_buf.device != dev
                ):
                    self._d16_q_h_buf = torch.empty((need_d16_q,), dtype=torch.float16, device=dev)
                if (
                    self._d16_w_h_buf is None
                    or self._d16_w_h_buf.numel() < need_d16_w
                    or self._d16_w_h_buf.device != dev
                ):
                    self._d16_w_h_buf = torch.empty((need_d16_w,), dtype=torch.float16, device=dev)
            if _USE_D16_CUDA:
                get_d16_cuda_lib()
        if self.use_d32_int4 or (_USE_WGMMA_V3 and int(self.key_dim) == 32 and self.ik_fp8 and not self.use_dg_mqa):
            from sparseattn.decode.d32_p64_cuda import build_d32_p64_cuda_lib, resolve_d32_r_pad

            d32_r_pad = resolve_d32_r_pad(self.r_heads)
            need_d32_q = max_tok_cap * d32_r_pad * 32
            need_d32_w = max_tok_cap * d32_r_pad
            if (
                self._d32_q_h_buf is None
                or self._d32_q_h_buf.numel() < need_d32_q
                or self._d32_q_h_buf.device != dev
            ):
                self._d32_q_h_buf = torch.empty((need_d32_q,), dtype=torch.float16, device=dev)
            if (
                self._d32_w_f32_buf is None
                or self._d32_w_f32_buf.numel() < need_d32_w
                or self._d32_w_f32_buf.device != dev
            ):
                self._d32_w_f32_buf = torch.empty((need_d32_w,), dtype=torch.float32, device=dev)
            build_d32_p64_cuda_lib()
        if self.ik_int4_had:
            from sparseattn.decode.hopper_d128_int4_cuda import get_d128_int4_lib

            need_d128_q = bs_cap * 4 * self.g_local * 2 * 128
            if (
                self._d128_q_had_buf is None
                or self._d128_q_had_buf.numel() < need_d128_q
                or self._d128_q_had_buf.dtype != torch.float16
                or self._d128_q_had_buf.device != dev
            ):
                self._d128_q_had_buf = torch.empty((need_d128_q,), dtype=torch.float16, device=dev)
            if (
                self._d128_k_rope_buf is None
                or int(self._d128_k_rope_buf.shape[0]) < max_tok_cap
                or int(self._d128_k_rope_buf.shape[1]) != self.k_groups
                or self._d128_k_rope_buf.device != dev
            ):
                self._d128_k_rope_buf = torch.empty(
                    (max_tok_cap, self.k_groups, 128), dtype=torch.bfloat16, device=dev
                )
            if (
                self._d128_k_only_rope_buf is None
                or int(self._d128_k_only_rope_buf.shape[0]) < max_tok_cap
                or int(self._d128_k_only_rope_buf.shape[1]) != self.k_groups
                or self._d128_k_only_rope_buf.device != dev
            ):
                self._d128_k_only_rope_buf = torch.empty(
                    (max_tok_cap, self.k_groups, 128), dtype=torch.bfloat16, device=dev
                )
            get_d128_int4_lib()
        if (
            (
                _USE_WGMMA_V3
                and (int(page_size) == 64 or int(page_size) == 0)
                and int(self.key_dim) in (16, 32)
                and (self.ik_fp8 or self.use_d32_int4)
                and 1 <= int(self.r_heads) <= 16
                and (not self.use_dg_mqa)
            )
            or self.ik_int4_had
            or (
                int(page_size) == 64
                and (
                    _FAST_MAP_POS
                    or _W7_COMPACT_PT
                    or (_C2F_TOPK and _USE_W7_BALANCED and int(self.key_dim) not in (16, 32))
                )
            )
        ):
            from sparseattn.decode.wgmma_p64_cuda import get_wgmma_v3_lib

            max_pages = max(1, (int(score_stride) + 63) // 64)
            if (
                self._step_compact_page_table_buf is None
                or int(self._step_compact_page_table_buf.shape[0]) < bs_cap
                or int(self._step_compact_page_table_buf.shape[1]) < max_pages
                or self._step_compact_page_table_buf.device != dev
            ):
                self._step_compact_page_table_buf = torch.full(
                    (bs_cap, max_pages), -1, dtype=torch.int32, device=dev
                )
            self._step_compact_page_table_max_pages = max_pages
            get_wgmma_v3_lib()
        if _C2F_TOPK:
            c2f_d16_ok = (
                (_USE_D16_CUDA or (_USE_WGMMA_V3 and int(_C2F_G) == 16))
                and int(page_size) == 64
                and int(self.key_dim) == 16
                and self.ik_fp8
                and (not self.use_dg_mqa)
            )
            c2f_d32_i4_ok = bool(self.use_d32_int4 and int(page_size) == 64)
            c2f_d32_fp8_ok = (
                _USE_WGMMA_V3
                and (not self.use_d32_int4)
                and int(page_size) == 64
                and int(self.key_dim) == 32
                and self.ik_fp8
                and (not self.use_dg_mqa)
                and int(_C2F_G) == 16
            )
            c2f_d128_i4_ok = bool(
                self.ik_int4_had
                and int(page_size) == 64
                and int(self.g_local) == 1
                and int(_C2F_G) == 16
            )
            c2f_w7_ok = (
                _USE_W7_BALANCED
                and (not self.use_d32_int4)
                and (not self.ik_int4_had)
                and (not self.use_dg_mqa)
                and int(page_size) == 64
                and int(self.g_local) == 1
                and int(_C2F_G) in (16, 64)
            )
            if _SUBPAGE_G > 0:
                print(
                    f"[sglang_qwen38_sparse] WARNING: SGLANG_SPARSE_SUBPAGE_G={_SUBPAGE_G} takes precedence "
                    f"over SGLANG_SPARSE_C2F_TOPK=1 (mutually exclusive); C2F TopK will be bypassed.",
                    flush=True,
                )
            elif (
                (not (c2f_d16_ok or c2f_d32_i4_ok or c2f_d32_fp8_ok or c2f_d128_i4_ok or c2f_w7_ok))
                or int(self.k_budget) <= 0
                or int(_C2F_CAND) < int(self.k_budget)
            ):
                print(
                    f"[sglang_qwen38_sparse] WARNING: SGLANG_SPARSE_C2F_TOPK=1 bypassed "
                    f"(d16_cuda={int(_USE_D16_CUDA)}, wgmma_v3={int(_USE_WGMMA_V3)}, "
                    f"w7_balanced={int(_USE_W7_BALANCED)}, "
                    f"d32_int4={int(self.use_d32_int4)}, ik_int4_had={int(self.ik_int4_had)}, "
                    f"page_size={page_size}, D={self.key_dim}, "
                    f"ik_fp8={self.ik_fp8}, dg_mqa={self.use_dg_mqa}, k={self.k_budget}, "
                    f"c2f_g={_C2F_G}, c2f_cand={_C2F_CAND}); falling back cleanly to SR3.",
                    flush=True,
                )
            else:
                from sparseattn.decode.c2f_topk_cuda import (
                    build_c2f_topk_cuda_lib,
                    compute_c2f_chunk_stride,
                )

                c2f_chunk_stride = compute_c2f_chunk_stride(score_stride, _C2F_G)
                self._c2f_chunk_stride = c2f_chunk_stride
                need_c2f = bs_cap * c2f_chunk_stride
                if (
                    self._c2f_chunk_max_buf is None
                    or self._c2f_chunk_max_buf.numel() < need_c2f
                    or self._c2f_chunk_max_buf.device != dev
                ):
                    self._c2f_chunk_max_buf = torch.full(
                        (need_c2f,), -float("inf"), dtype=torch.float32, device=dev
                    )
                build_c2f_topk_cuda_lib()
        if _NATIVE_FA3_GQA:
            if (
                self._fa3_page_table_buf is None
                or int(self._fa3_page_table_buf.shape[0]) < bs_cap
                or int(self._fa3_page_table_buf.shape[1]) < self.k_budget
                or self._fa3_page_table_buf.device != dev
            ):
                self._fa3_page_table_buf = torch.zeros(
                    (bs_cap, self.k_budget), dtype=torch.int32, device=dev
                )
            if (
                self._fa3_cache_seqlens_buf is None
                or int(self._fa3_cache_seqlens_buf.shape[0]) < bs_cap
                or self._fa3_cache_seqlens_buf.device != dev
            ):
                self._fa3_cache_seqlens_buf = torch.zeros(
                    (bs_cap,), dtype=torch.int32, device=dev
                )
        if _INDUCTION_CURSOR and _CURSOR_M > 0 and _CURSOR_W > 0:
            if (
                self._induction_cursor is None
                or self._induction_cursor.n_slots < n_pairs
                or self._induction_cursor.max_reqs_cap < req_cap
                or self._induction_cursor.bs_cap < bs_cap
                or self._induction_cursor.g_local != self.g_local
                or self._induction_cursor.device != dev
            ):
                self._induction_cursor = InductionCursorState(
                    n_slots=n_pairs,
                    max_reqs_cap=req_cap,
                    bs_cap=bs_cap,
                    g_local=self.g_local,
                    num_seeds=_CURSOR_M,
                    lookahead_window=_CURSOR_W,
                    k_budget=self.k_budget,
                    sink_tokens=self.sink_tokens,
                    local_window=self.local_window,
                    device=dev,
                )
        if (
            self.sink_tokens < 0
            or self.local_window < 0
            or (self._sink_local_overridden and (self.sink_tokens + self.local_window) >= int(self.k_budget))
        ):
            raise ValueError(
                f"[sglang_qwen38_sparse] Invalid sink_tokens={self.sink_tokens}, "
                f"local_window={self.local_window} for k_budget={self.k_budget}"
            )
        self.sparse_min_len = max(
            int(self.k_budget),
            int(os.environ.get("SGLANG_SPARSE_MIN_LEN", "0") or "0"),
        )
        self.sparse_dense_above_len = _parse_sparse_dense_above_len()
        self.sparse_dense_above_backend = _parse_sparse_dense_above_backend()
        if self.sparse_dense_above_len > 0 and self.sparse_dense_above_backend != "legacy":
            if (
                self._dense_above_slot_buf is None
                or int(self._dense_above_slot_buf.shape[0]) < bs_cap
                or self._dense_above_slot_buf.device != dev
            ):
                self._dense_above_slot_buf = torch.empty((bs_cap,), dtype=torch.int32, device=dev)
            if (
                self._dense_above_fa3_cseq_buf is None
                or int(self._dense_above_fa3_cseq_buf.shape[0]) < bs_cap
                or self._dense_above_fa3_cseq_buf.device != dev
            ):
                self._dense_above_fa3_cseq_buf = torch.empty((bs_cap,), dtype=torch.int32, device=dev)
        _dense_above_tag = (
            f", dense_above={self.sparse_dense_above_len}({self.sparse_dense_above_backend})"
            if self.sparse_dense_above_len > 0
            else ""
        )
        _pool_tag = (
            "DG_MQA_FP8_P64"
            if self.use_dg_mqa
            else (
                "D32_INT4_P64"
                if self.use_d32_int4
                else ("D128_INT4_HAD_P64" if self.ik_int4_had else ("FP8" if self.ik_fp8 else "BF16"))
            )
        )
        print(
            f"[sglang_qwen38_sparse] Static pools ready: {len(self.ik_pools)}x {_pool_tag} "
            f"(slots={total_kv_slots}, k_groups={self.k_groups}, D={self.key_dim}, k={self.k_budget}, "
            f"sink_tokens={self.sink_tokens}, local_window={self.local_window}, "
            f"sparse_min_len={self.sparse_min_len}{_dense_above_tag}, page_size={page_size}, bs_cap={bs_cap}, "
            f"dg_mqa={self.use_dg_mqa}, d32_int4={int(self.use_d32_int4)}, "
            f"ik_int4_had={self.ik_int4_had}, "
            f"d32_acc_fp16={int(_D32_ACC_FP16)}, d32_ctas={_resolve_d32_cuda_ctas(sliced=False)}, "
            f"wgmma_v3={int(_USE_WGMMA_V3)}, wgmma_v3_ctas={_resolve_wgmma_v3_ctas(sliced=False)}, "
            f"fast_map_pos={int(_FAST_MAP_POS)}, subpage_g={_SUBPAGE_G}, "
            f"c2f_topk={int(_C2F_TOPK)}, c2f_g={_C2F_G}, c2f_cand={_C2F_CAND}, c2f_pdl={int(_C2F_PDL)}) on {dev}",
            flush=True,
        )
        if self.ik_int4_had:
            print(
                f"[sglang_qwen38_sparse] D=128 R=2 sym_int4_had_g128 active: ik_int4_had=True (66 B/tok) "
                f"(slots={total_kv_slots}, k_groups={self.k_groups}, page_size={page_size}, "
                f"ctas={_resolve_d128_int4_ctas(sliced=False)}, slice_ctas={_resolve_d128_int4_ctas(sliced=True)}) on {dev}",
                flush=True,
            )
        if _NATIVE_FA3_GQA:
            print(
                f"[sglang_qwen38_sparse] Native FA3 Sparse-GQA enabled "
                f"(splits={_NATIVE_FA3_SPLITS}, pack_gqa={int(_NATIVE_FA3_PACK_GQA)}, "
                f"bs_cap={bs_cap}, k={self.k_budget}) on {dev}",
                flush=True,
            )
        if _INDUCTION_CURSOR:
            print(
                f"[sglang_qwen38_sparse] Zero-Retrain Induction Cursor enabled "
                f"(M={_CURSOR_M}, W={_CURSOR_W}, slots={n_pairs}, max_reqs={req_cap}) on {dev}",
                flush=True,
            )

    def invalidate_step_caches(self) -> None:
        self._step_active_pos = None
        self._step_tile_prefix = None
        self._step_d16_page_prefix = None
        self._step_d16_page_prefix_k = 0
        self._step_compact_page_table = None
        self._step_dg_cache = None
        self._dispatched_prepare_attn_lid = -1

    def get_or_build_step_compact_page_table(
        self,
        req_pool_indices_i32: Tensor,
        page_prefix_i32: Tensor,
        req_to_token: Tensor,
        max_pages: int,
    ) -> Optional[Tensor]:
        """Build & cache compact `[bs, max_pages]` page table once per decode step (~2 us across all 16L)."""
        bs = int(req_pool_indices_i32.shape[0])
        mp = max(1, int(max_pages))
        dev = req_pool_indices_i32.device
        cached = self._step_compact_page_table
        if (
            cached is not None
            and cached.device == dev
            and int(cached.shape[0]) == bs
            and int(cached.shape[1]) >= mp
        ):
            return cached
        buf = self._step_compact_page_table_buf
        if (
            buf is not None
            and buf.device == dev
            and int(buf.shape[0]) >= bs
            and int(buf.shape[1]) >= mp
        ):
            pt_out = buf[:bs, :mp]
        else:
            pt_out = torch.full((bs, mp), -1, dtype=torch.int32, device=dev)
        from sparseattn.decode.wgmma_p64_cuda import launch_build_compact_page_table

        launch_build_compact_page_table(
            req_pool_indices_i32,
            page_prefix_i32,
            req_to_token,
            pt_out,
            bs,
            mp,
        )
        self._step_compact_page_table = pt_out
        return pt_out

    def compute_step_active_pos(self, raw_seq_lens: Tensor, total_lens: Tensor) -> Tensor:
        self._step_dg_cache = None
        self._step_compact_page_table = None
        bs = int(total_lens.shape[0])
        dev = total_lens.device
        k_thresh = int(getattr(self, "sparse_min_len", self.k_budget))
        dense_above = int(getattr(self, "sparse_dense_above_len", 0))
        if (
            self._step_active_pos_buf is not None
            and bs <= int(self._step_active_pos_buf.shape[0])
            and bs <= 1024
            and self._step_active_pos_buf.device == dev
        ):
            out = self._step_active_pos_buf[:bs]
            want_tp = bool(
                _USE_W7_BALANCED
                and self._step_tile_prefix_buf is not None
                and bs < int(self._step_tile_prefix_buf.shape[0])
                and self._step_tile_prefix_buf.device == dev
            )
            tp_out = self._step_tile_prefix_buf[: bs + 1] if want_tp else out
            want_pp = bool(
                (
                    ((_USE_D16_CUDA or _USE_WGMMA_V3 or _SUBPAGE_G in (16, 64)) and int(self.key_dim) == 16)
                    or self.use_d32_int4
                    or self.ik_int4_had
                    or (_USE_WGMMA_V3 and int(self.key_dim) == 32 and self.ik_fp8)
                    or (
                        int(getattr(self, "page_size", 0)) == 64
                        and (_FAST_MAP_POS or _W7_COMPACT_PT or _C2F_TOPK)
                    )
                )
                and self._d16_page_prefix_buf is not None
                and bs < int(self._d16_page_prefix_buf.shape[0])
                and self._d16_page_prefix_buf.device == dev
            )
            pp_out = self._d16_page_prefix_buf[: bs + 1] if want_pp else out
            block_b = max(32, triton.next_power_of_2(max(1, bs)))
            w7_bs = _resolve_w7_block_s(self.key_dim) if want_tp else 128
            _compute_step_active_pos_kernel[(1,)](
                raw_seq_lens,
                total_lens,
                out,
                tp_out,
                pp_out,
                bs,
                k_thresh,
                BLOCK_B=block_b,
                BLOCK_S=w7_bs,
                WRITE_TILE_PREFIX=want_tp,
                WRITE_PAGE_PREFIX=want_pp,
                DENSE_ABOVE_LEN=dense_above,
                num_warps=2,
            )
            self._step_tile_prefix = tp_out if want_tp else None
            self._step_d16_page_prefix = pp_out if want_pp else None
            self._step_d16_page_prefix_k = k_thresh if want_pp else 0
            return out
        self._step_tile_prefix = None
        self._step_d16_page_prefix = None
        self._step_d16_page_prefix_k = 0
        active_m = (raw_seq_lens > 0) & (total_lens > k_thresh)
        if dense_above > 0:
            active_m = active_m & (total_lens < dense_above)
        return torch.where(
            active_m,
            total_lens.to(torch.int64) - 1,
            -1,
        ).contiguous()

    def dump_stats(self) -> None:
        if not self.stats_dir:
            return
        try:
            out_dir = Path(self.stats_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            payload = {
                "pid": os.getpid(),
                "tp_rank": self.tp_rank,
                "tp_size": self.tp_size,
                "k_budget": self.k_budget,
                "sparse_dense_above_len": int(getattr(self, "sparse_dense_above_len", 0)),
                "sparse_dense_above_backend": str(getattr(self, "sparse_dense_above_backend", "auto")),
                "stride": self.stride,
                "activation": self.activation,
                "rope_mode": self.rope_mode,
                "rope_dim": self.rope_dim,
                "per_group_k": self.per_group_k,
                "k_rms_norm": self.k_rms_norm,
                "ik_fp8": self.ik_fp8,
                "ik_int4_had": bool(self.ik_int4_had),
                "d128_int4_ctas": _resolve_d128_int4_ctas(sliced=False),
                "d32_int4": bool(self.use_d32_int4),
                "d32_acc_fp16": bool(_D32_ACC_FP16),
                "d32_cuda_ctas": _resolve_d32_cuda_ctas(sliced=False),
                "k_quant_mode": self.k_quant_mode,
                "d32_int4_scales": {str(k): float(v) for k, v in self.d32_int4_scales.items()},
                "subpage_g": _SUBPAGE_G,
                "c2f_topk": bool(_C2F_TOPK),
                "c2f_g": _C2F_G,
                "c2f_cand": _C2F_CAND,
                "c2f_pdl": bool(_C2F_PDL),
                "native_fa3_gqa": bool(_NATIVE_FA3_GQA),
                "native_fa3_splits": int(_NATIVE_FA3_SPLITS),
                "native_fa3_pack_gqa": bool(_NATIVE_FA3_PACK_GQA),
                "induction_cursor": bool(_INDUCTION_CURSOR),
                "cursor_m": int(_CURSOR_M),
                "cursor_w": int(_CURSOR_W),
                "sync_mode": _SYNC_MODE,
                "idx_green_sms": int(getattr(self, "_idx_green_sms", 0)),
                "defer_k_scatter": _DEFER_K_SCATTER_TO_OPROJ_AR,
                "w7_balanced": _USE_W7_BALANCED,
                "w7_compact_pt": bool(_W7_COMPACT_PT),
                "w7_block_s": _resolve_w7_block_s(self.key_dim),
                "w7_target_ctas": _W7_TARGET_CTAS,
                "sr3_fast_out": _USE_SR3_FAST_OUT,
                "sparse_prefill_enabled": _SPARSE_PREFILL_ENABLED,
                "num_ik_pools": len(self.ik_pools),
                "ik_pool_shape": list(next(iter(self.ik_pools.values())).shape) if self.ik_pools else None,
                "ik_pool_dtype": str(next(iter(self.ik_pools.values())).dtype) if self.ik_pools else None,
                "ik_scale_pool_dtype": str(next(iter(self.ik_scale_pools.values())).dtype) if self.ik_scale_pools else None,
                "sparse_decode_steps": self.sparse_decode_steps,
                "sparse_verify_steps": self.sparse_verify_steps,
                "mtp_sparse_decode_steps": self.mtp_sparse_decode_steps,
                "dense_extend_steps": self.dense_extend_steps,
                "sparse_prefill_steps": self.sparse_prefill_steps,
                "ik_scatter_calls": self.ik_scatter_calls,
                "at": time.time(),
            }
            p = out_dir / f"sparse_sglang_rank{self.tp_rank}_pid{os.getpid()}.json"
            tmp = p.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2) + "\n")
            tmp.replace(p)
        except Exception:
            pass


_STATE = _SglangSparseRuntimeState()
_SPARSE_INSTALLED = False


# ==============================================================================
# 3. Core Execution Helpers (Callable Both in SGLang & Standalone Self-Test)
# ==============================================================================


def _positions_1d(positions: Optional[Tensor]) -> Optional[Tensor]:
    if positions is None:
        return None
    if positions.ndim == 2:
        return positions[0]
    return positions.reshape(-1)


def _extract_pair_adapter_spec(
    ad_sd: Optional[dict],
    pair_id: int,
    dev,
    down_dev,
) -> Optional[Tuple[Tensor, Tensor, Optional[Tensor], str, int]]:
    """Extract `(up_w, down_f32, norm_w, adapter_type, bottleneck)` for `pair_id` from an adapter state_dict.

    Supports both:
    - `PreNormSwiGLUAdapter`: `{pair_id}.gate_up.weight` [2*B, H], `{pair_id}.down.weight` [H, B], `{pair_id}.norm_w` [H]
    - `ResidualMLPAdapter`: `{pair_id}.up.weight` [B, H], `{pair_id}.down.weight` [H, B] (`norm_w=None`)
    """
    if not isinstance(ad_sd, dict):
        return None
    swiglu_key = f"{pair_id}.gate_up.weight"
    silu_key = f"{pair_id}.up.weight"
    if swiglu_key in ad_sd:
        up_w = ad_sd[swiglu_key].to(dtype=torch.bfloat16, device=dev).contiguous()
        down_f = ad_sd[f"{pair_id}.down.weight"].to(device=down_dev, dtype=torch.float32)
        norm_key = f"{pair_id}.norm_w"
        if norm_key in ad_sd and ad_sd[norm_key] is not None:
            norm_w = ad_sd[norm_key].to(dtype=torch.float32, device=dev).contiguous()
        else:
            norm_w = torch.ones((int(up_w.shape[1]),), dtype=torch.float32, device=dev)
        return up_w, down_f, norm_w, "swiglu", int(up_w.shape[0]) // 2
    if silu_key in ad_sd:
        up_w = ad_sd[silu_key].to(dtype=torch.bfloat16, device=dev).contiguous()
        down_f = ad_sd[f"{pair_id}.down.weight"].to(device=down_dev, dtype=torch.float32)
        return up_w, down_f, None, "silu", int(up_w.shape[0])
    return None


def _compute_pair_adapter_deltas(
    wq_slice: Tensor,
    wk_slice: Tensor,
    ww_slice: Tensor,
    q_down_f: Tensor,
    k_down_f: Optional[Tensor],
    *,
    g_start: int,
    g_end: int,
    g_total: int,
    r_heads: int,
    key_dim: int,
    scale_w: float,
    per_group_k: bool,
    q_only_mlp: bool,
    adapter_type_meta: str = "",
    wr_slice: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor], Optional[Tensor], bool]:
    """Compute TP-sharded `(d_wq, d_wk_in_q, d_ww, d_wr, wk_delta, is_direct_q)`.

    Supports both:
    - Residual `5120 -> B -> 5120` adapters (`PreNormSwiGLUAdapter` / `ResidualMLPAdapter`):
      algebraically folded via `wq_slice @ q_down_f`, `ww_slice @ q_down_f`, `wk_slice @ k_down_f`.
    - Direct-out `5120 -> B -> out_dim` adapters (`DirectSwiGLUAdapter`):
      `q_down_f` has shape `[G*R*D + G*R, B_q]` (directly sliced for `[g_start:g_end]`, with
      `scale_w = (R*D)**-0.5` folded into `d_ww`), and optional `k_down_f` has shape
      `[G*D, B_k]` (if `per_group_k`) or `[D, B_k]` (if shared K).
    """
    h_in = int(wq_slice.shape[1])
    wk_rows = int(wk_slice.shape[0])
    has_sep_k = k_down_f is not None
    is_direct_q = (str(adapter_type_meta).strip().lower() == "direct_swiglu") or (int(q_down_f.shape[0]) != h_in)

    if is_direct_q:
        q_total_rows = int(g_total) * int(r_heads) * int(key_dim)
        w_total_rows = int(g_total) * int(r_heads)
        exp_q_rows = q_total_rows + w_total_rows
        if int(q_down_f.shape[0]) != exp_q_rows:
            raise ValueError(
                f"DirectSwiGLUAdapter Q down.weight rows={int(q_down_f.shape[0])} != "
                f"expected G*R*D + G*R = {exp_q_rows} (G={g_total}, R={r_heads}, D={key_dim})"
            )
        d_wq = q_down_f[g_start * r_heads * key_dim : g_end * r_heads * key_dim].to(torch.bfloat16)
        d_ww = (
            q_down_f[q_total_rows + g_start * r_heads : q_total_rows + g_end * r_heads] * float(scale_w)
        ).to(torch.bfloat16)
        d_wk_in_q = torch.zeros((wk_rows, int(q_down_f.shape[1])), dtype=torch.bfloat16, device=d_wq.device)
        d_wr = (
            torch.zeros((int(wr_slice.shape[0]), int(q_down_f.shape[1])), dtype=torch.bfloat16, device=d_wq.device)
            if wr_slice is not None
            else None
        )
    else:
        d_wq = (wq_slice.float() @ q_down_f).to(torch.bfloat16)
        d_ww = (ww_slice.float() @ q_down_f).to(torch.bfloat16)
        if q_only_mlp or has_sep_k:
            d_wk_in_q = torch.zeros((wk_rows, int(q_down_f.shape[1])), dtype=torch.bfloat16, device=d_wq.device)
        else:
            d_wk_in_q = (wk_slice.float() @ q_down_f).to(torch.bfloat16)
        d_wr = (wr_slice.float() @ q_down_f).to(torch.bfloat16) if wr_slice is not None else None

    wk_delta: Optional[Tensor] = None
    if has_sep_k and k_down_f is not None:
        is_direct_k = (str(adapter_type_meta).strip().lower() == "direct_swiglu") or (int(k_down_f.shape[0]) != h_in)
        if is_direct_k:
            if per_group_k and int(k_down_f.shape[0]) == int(g_total) * int(key_dim):
                wk_delta = k_down_f[g_start * key_dim : g_end * key_dim].to(torch.bfloat16)
            elif int(k_down_f.shape[0]) == wk_rows:
                wk_delta = k_down_f.to(torch.bfloat16)
            else:
                raise ValueError(
                    f"DirectSwiGLUAdapter K down.weight rows={int(k_down_f.shape[0])} != "
                    f"expected {int(g_total) * int(key_dim) if per_group_k else wk_rows}"
                )
        else:
            wk_delta = (wk_slice.float() @ k_down_f).to(torch.bfloat16)

    return d_wq, d_wk_in_q, d_ww, d_wr, wk_delta, is_direct_q


_FUSED_ADAPTER = os.environ.get("SGLANG_SPARSE_FUSED_ADAPTER", "1").strip() != "0"
_ADAPTER_FOLD_NORM = os.environ.get("SGLANG_SPARSE_ADAPTER_FOLD_NORM", "1").strip() != "0"

_SGL_SILU_AND_MUL_UNSET = object()
_SGL_SILU_AND_MUL = _SGL_SILU_AND_MUL_UNSET


def _get_sgl_silu_and_mul():
    """Lazily probe and cache `sgl_kernel.silu_and_mul` once (CUDA Graph safe after warmup)."""
    global _SGL_SILU_AND_MUL
    if _SGL_SILU_AND_MUL is _SGL_SILU_AND_MUL_UNSET:
        try:
            from sgl_kernel import silu_and_mul as _sgl_silu_and_mul

            _SGL_SILU_AND_MUL = _sgl_silu_and_mul if callable(_sgl_silu_and_mul) else None
        except Exception:
            _SGL_SILU_AND_MUL = None
    return _SGL_SILU_AND_MUL


@triton.jit
def _sgl_adapter_rmsnorm_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_xm,
    stride_ym,
    H,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Fused RMSNorm for folded PreNormSwiGLUAdapter (`[M, H]` BF16 + `[H]` FP32 -> `[M, H]` BF16).

    Single-pass register path for `H <= 8192` (e.g. Qwen3.8-27B `H=5120`, `BLOCK_H=8192`) reads
    `hs_bf16` once from HBM; chunked 2-pass fallback handles arbitrary `H > 8192`.
    """
    row = tl.program_id(0).to(tl.int64)
    x_row = X_ptr + row * stride_xm
    y_row = Y_ptr + row * stride_ym
    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / H
        rstd = tl.rsqrt(mean_sq + EPS)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd) * w
        tl.store(y_row + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)
    else:
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, H, BLOCK_H):
            offs = start + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            acc += x * x
        mean_sq = tl.sum(acc, axis=0) / H
        rstd = tl.rsqrt(mean_sq + EPS)
        for start in range(0, H, BLOCK_H):
            offs = start + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y = (x * rstd) * w
            tl.store(y_row + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sgl_adapter_silu_mul_kernel(
    X_ptr,
    Y_ptr,
    stride_xm,
    stride_ym,
    B,
    BLOCK_B: tl.constexpr,
):
    """Fused SwiGLU `silu(gate) * up` in FP32 (`[M, 2*B]` BF16 -> `[M, B]` BF16)."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    offs = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < B
    x_row = X_ptr + row * stride_xm
    gate = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(x_row + B + offs, mask=mask, other=0.0).to(tl.float32)
    out = (gate * tl.sigmoid(gate)) * up
    tl.store(Y_ptr + row * stride_ym + offs, out.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _sgl_adapter_inv_rms_kernel(
    X_ptr,
    INV_RMS_ptr,
    stride_xm,
    H,
    EPS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SINGLE_PASS: tl.constexpr,
):
    """Scalar per-row inverse RMS (`[M, H]` BF16 -> `[M]` FP32, zero `[M, H]` HBM write)."""
    row = tl.program_id(0).to(tl.int64)
    x_row = X_ptr + row * stride_xm
    if SINGLE_PASS:
        offs = tl.arange(0, BLOCK_H)
        mask = offs < H
        x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / H
    else:
        acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
        for start in range(0, H, BLOCK_H):
            offs = start + tl.arange(0, BLOCK_H)
            mask = offs < H
            x = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            acc += x * x
        mean_sq = tl.sum(acc, axis=0) / H
    tl.store(INV_RMS_ptr + row, tl.rsqrt(mean_sq + EPS))


@triton.jit
def _sgl_adapter_scaled_silu_mul_kernel(
    X_ptr,
    INV_RMS_ptr,
    Y_ptr,
    stride_xm,
    stride_ym,
    B,
    BLOCK_B: tl.constexpr,
):
    """Fused `silu(gate * inv_rms) * (up * inv_rms)` for `norm_w`-folded PreNormSwiGLUAdapter."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1)
    offs = blk * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs < B
    rstd = tl.load(INV_RMS_ptr + row).to(tl.float32)
    x_row = X_ptr + row * stride_xm
    gate = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32) * rstd
    up = tl.load(x_row + B + offs, mask=mask, other=0.0).to(tl.float32) * rstd
    out = (gate * tl.sigmoid(gate)) * up
    tl.store(Y_ptr + row * stride_ym + offs, out.to(Y_ptr.dtype.element_ty), mask=mask)


def _fused_adapter_inv_rms(hs_bf16: Tensor, eps: float = 1e-6) -> Tensor:
    """Compute `[M]` FP32 `rsqrt(mean(x^2) + eps)` without materializing `[M, H]` in HBM."""
    m = int(hs_bf16.shape[0])
    h = int(hs_bf16.shape[1])
    if m == 0 or h == 0:
        return torch.empty((m,), dtype=torch.float32, device=hs_bf16.device)
    if not getattr(hs_bf16, "is_cuda", False):
        xf = hs_bf16.float()
        return torch.rsqrt(xf.square().mean(dim=-1) + eps)
    x = hs_bf16 if hs_bf16.stride(-1) == 1 else hs_bf16.contiguous()
    inv_rms = torch.empty((m,), dtype=torch.float32, device=x.device)
    if h <= 8192:
        block_h = max(64, triton.next_power_of_2(h))
        single_pass = True
        num_warps = 2 if block_h <= 256 else (4 if block_h <= 1024 else 8)
    else:
        block_h = 4096
        single_pass = False
        num_warps = 8
    _sgl_adapter_inv_rms_kernel[(m,)](
        x,
        inv_rms,
        x.stride(0),
        h,
        EPS=eps,
        BLOCK_H=block_h,
        SINGLE_PASS=single_pass,
        num_warps=num_warps,
    )
    return inv_rms


def _fused_adapter_scaled_silu_and_mul(raw_gate_up: Tensor, inv_rms: Tensor) -> Tensor:
    """Compute `silu(gate * inv_rms) * (up * inv_rms)` directly from strided `[M, 2*B]` GEMM slice."""
    m = int(raw_gate_up.shape[0])
    b = int(raw_gate_up.shape[1]) // 2
    if m == 0 or b == 0:
        return torch.empty((m, b), dtype=raw_gate_up.dtype, device=raw_gate_up.device)
    if not getattr(raw_gate_up, "is_cuda", False):
        gate, up = raw_gate_up.float().chunk(2, dim=-1)
        sc = inv_rms.float().unsqueeze(-1)
        return (F.silu(gate * sc) * (up * sc)).to(raw_gate_up.dtype)
    x = raw_gate_up if raw_gate_up.stride(-1) == 1 else raw_gate_up.contiguous()
    y = torch.empty((m, b), dtype=x.dtype, device=x.device)
    block_b = min(1024, max(64, triton.next_power_of_2(b)))
    num_warps = 2 if block_b <= 256 else (4 if block_b <= 512 else 8)
    grid = (m, triton.cdiv(b, block_b))
    _sgl_adapter_scaled_silu_mul_kernel[grid](
        x,
        inv_rms,
        y,
        x.stride(0),
        y.stride(0),
        b,
        BLOCK_B=block_b,
        num_warps=num_warps,
    )
    return y


def _addmm_in_place(dst: Tensor, mid: Tensor, delta_w: Tensor) -> Tensor:
    """Accumulate `mid @ delta_w.t()` into `dst` in-place (supports strided row-major views)."""
    if hasattr(dst, "addmm_") and dst.ndim == 2 and dst.stride(-1) == 1 and mid.ndim == 2:
        dst.addmm_(mid, delta_w.t())
    else:
        dst.add_(F.linear(mid, delta_w))
    return dst


def _fused_adapter_rmsnorm(hs_bf16: Tensor, norm_w: Tensor, eps: float = 1e-6) -> Tensor:
    """Single-kernel RMSNorm for folded adapter pre-norm (CUDA Graph safe, handles M=0)."""
    m = int(hs_bf16.shape[0])
    h = int(hs_bf16.shape[1])
    if m == 0 or h == 0:
        return torch.empty_like(hs_bf16)
    if not getattr(hs_bf16, "is_cuda", False):
        xf = hs_bf16.float()
        return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * norm_w).to(hs_bf16.dtype)
    x = hs_bf16 if hs_bf16.stride(-1) == 1 else hs_bf16.contiguous()
    w = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
    y = torch.empty((m, h), dtype=x.dtype, device=x.device)
    if h <= 8192:
        block_h = max(64, triton.next_power_of_2(h))
        single_pass = True
        num_warps = 2 if block_h <= 256 else (4 if block_h <= 1024 else 8)
    else:
        block_h = 4096
        single_pass = False
        num_warps = 8
    _sgl_adapter_rmsnorm_kernel[(m,)](
        x,
        w,
        y,
        x.stride(0),
        y.stride(0),
        h,
        EPS=eps,
        BLOCK_H=block_h,
        SINGLE_PASS=single_pass,
        num_warps=num_warps,
    )
    return y


def _fused_adapter_silu_and_mul(gate_up: Tensor) -> Tensor:
    """Single-kernel `silu(gate) * up` via `sgl_kernel.silu_and_mul` or Triton fallback."""
    m = int(gate_up.shape[0])
    b = int(gate_up.shape[1]) // 2
    if m == 0 or b == 0:
        return torch.empty((m, b), dtype=gate_up.dtype, device=gate_up.device)
    if not getattr(gate_up, "is_cuda", False):
        gate, up = gate_up.chunk(2, dim=-1)
        return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)
    x = gate_up if gate_up.stride(-1) == 1 else gate_up.contiguous()
    sgl_fn = _get_sgl_silu_and_mul()
    if (
        sgl_fn is not None
        and x.is_contiguous()
        and x.dtype in (torch.bfloat16, torch.float16)
        and (b * x.element_size()) % 16 == 0
    ):
        return sgl_fn(x)
    y = torch.empty((m, b), dtype=x.dtype, device=x.device)
    block_b = min(1024, max(64, triton.next_power_of_2(b)))
    num_warps = 2 if block_b <= 256 else (4 if block_b <= 512 else 8)
    grid = (m, triton.cdiv(b, block_b))
    _sgl_adapter_silu_mul_kernel[grid](
        x,
        y,
        x.stride(0),
        y.stride(0),
        b,
        BLOCK_B=block_b,
        num_warps=num_warps,
    )
    return y


def _apply_folded_adapter(
    hs_bf16: Tensor,
    up_w: Tensor,
    delta_w: Tensor,
    norm_w: Optional[Tensor] = None,
    out: Optional[Tensor] = None,
) -> Tensor:
    """Apply folded ResidualMLPAdapter (`norm_w is None`) or PreNormSwiGLUAdapter (`norm_w is not None`).

    When `out` is provided, accumulates the adapter contribution into `out` in-place
    (`out.addmm_(mid, delta_w.t())` when row-major under `SGLANG_SPARSE_FUSED_ADAPTER=1`)
    and returns `out`.
    """
    m = int(hs_bf16.shape[0])
    if m == 0:
        if out is not None:
            return out
        return torch.empty((0, int(delta_w.shape[0])), dtype=hs_bf16.dtype, device=hs_bf16.device)
    if not _FUSED_ADAPTER:
        if norm_w is not None:
            xf = hs_bf16.float()
            xn = (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-6) * norm_w).to(hs_bf16.dtype)
            gate, up = F.linear(xn, up_w).chunk(2, dim=-1)
            res = F.linear(F.silu(gate) * up, delta_w)
        else:
            res = F.linear(F.silu(F.linear(hs_bf16, up_w)), delta_w)
        if out is not None:
            out.add_(res)
            return out
        return res

    if norm_w is not None:
        xn = _fused_adapter_rmsnorm(hs_bf16, norm_w)
        mid = _fused_adapter_silu_and_mul(F.linear(xn, up_w))
    else:
        mid = F.silu(F.linear(hs_bf16, up_w), inplace=True)

    if out is not None:
        return _addmm_in_place(out, mid, delta_w)
    return F.linear(mid, delta_w)


def _mask_oob_cache_loc(
    out_cache_loc: Tensor,
    pool_cap: int,
    *,
    min_slot: int = 0,
) -> Tensor:
    """Mask `< min_slot` or `>= pool_cap` capture/padding slots to `-1` without host sync."""
    if int(pool_cap) <= 0:
        return out_cache_loc
    if hasattr(torch, "where") and hasattr(torch, "full_like"):
        try:
            valid = (out_cache_loc >= int(min_slot)) & (out_cache_loc < int(pool_cap))
            return torch.where(valid, out_cache_loc, torch.full_like(out_cache_loc, -1))
        except TypeError:
            return out_cache_loc
    return out_cache_loc


def run_fused_indexer_proj_and_scatter(
    hidden_states_2d: Tensor,   # [N_TOK, H] bf16
    idx_wall: Tensor,           # [ROW_DIM, H] bf16
    q_norm_w: Tensor,           # [D] fp32
    k_norm_w: Tensor,           # [D] fp32
    k_norm_b: Tensor,           # [D] fp32
    out_cache_loc: Optional[Tensor],
    ik_pool: Tensor,            # [POOL_SLOTS, K_GROUPS, D] bf16/fp8, DG packed, or [POOL_SLOTS, 16] uint8 D32 INT4
    iq_out: Tensor,             # [>=N_TOK, G_LOCAL, R_HEADS, D] bf16
    iw_out: Tensor,             # [>=N_TOK, G_LOCAL, R_HEADS] fp32
    ir_out: Tensor,             # [>=N_TOK, G_LOCAL, REL_RANK] fp32 or bf16
    *,
    save_ik: bool,
    has_inkling: bool,
    g_local: int,
    r_heads: int,
    d_dim: int,
    rel_rank: int,
    k_groups: int = 1,
    q_rms_norm: bool = True,
    k_rms_norm: bool = False,
    w_bias: Optional[Tensor] = None,
    positions: Optional[Tensor] = None,
    rope_cos: Optional[Tensor] = None,
    rope_sin: Optional[Tensor] = None,
    rope_dim: int = 0,
    ik_scale_pool: Optional[Tensor] = None,
    idx_wall_qonly: Optional[Tensor] = None,
    k_int4_scale: float = 0.0,
) -> Tuple[Tensor, Tensor, Tensor]:
    n_tok = int(hidden_states_2d.shape[0])
    hs_bf16 = (
        hidden_states_2d
        if hidden_states_2d.dtype == torch.bfloat16
        else hidden_states_2d.to(torch.bfloat16)
    )
    do_save = bool(save_ik and out_cache_loc is not None)
    use_qonly = (not do_save) and (idx_wall_qonly is not None)
    wall_use = idx_wall_qonly if use_qonly else idx_wall
    cat_entry = (
        _STATE.wall_cat_adapters.get(wall_use.data_ptr())
        if (_STATE.has_adapters and _FUSED_ADAPTER and _ADAPTER_FOLD_NORM and n_tok > 0)
        else None
    )
    if cat_entry is not None:
        # Zero-RMSNorm-write single-GEMM folded adapter:
        # `wall_cat = cat([wall_use, q_up_eff, (k_up_eff)])` reads `hs_bf16` once.
        both = F.linear(hs_bf16, cat_entry["wall_cat"])
        orig_rows = int(cat_entry["orig_rows"])
        q_rows = int(cat_entry["q_rows"])
        k_rows = int(cat_entry["k_rows"])
        idx_all = both[:, :orig_rows]
        inv_rms = (
            _fused_adapter_inv_rms(hs_bf16)
            if (cat_entry["q_has_norm"] or (not use_qonly and k_rows > 0 and cat_entry["k_has_norm"]))
            else None
        )
        if q_rows > 0 and cat_entry["q_delta"] is not None:
            raw_q = both[:, orig_rows : orig_rows + q_rows]
            if cat_entry["q_has_norm"]:
                mid_q = _fused_adapter_scaled_silu_and_mul(raw_q, inv_rms)
            else:
                mid_q = F.silu(raw_q)
            _addmm_in_place(idx_all, mid_q, cat_entry["q_delta"])
        if (not use_qonly) and k_rows > 0 and cat_entry["k_delta"] is not None:
            raw_k = both[:, orig_rows + q_rows : orig_rows + q_rows + k_rows]
            if cat_entry["k_has_norm"]:
                mid_k = _fused_adapter_scaled_silu_and_mul(raw_k, inv_rms)
            else:
                mid_k = F.silu(raw_k)
            wk_off = int(cat_entry["wk_off"])
            wk_rows = int(cat_entry["wk_rows"])
            _addmm_in_place(idx_all[:, wk_off : wk_off + wk_rows], mid_k, cat_entry["k_delta"])
    else:
        idx_all = F.linear(hs_bf16, wall_use)
        if _STATE.has_adapters:
            ad_entry = _STATE.wall_adapters.get(wall_use.data_ptr())
            if ad_entry is not None:
                if len(ad_entry) == 8:
                    q_up, wall_q_delta, q_norm_ad, k_up, wk_delta, k_norm_ad, wk_off, wk_rows = ad_entry
                else:
                    q_up, wall_q_delta, k_up, wk_delta, wk_off, wk_rows = ad_entry
                    q_norm_ad = None
                    k_norm_ad = None
                if q_up is not None and wall_q_delta is not None:
                    if _FUSED_ADAPTER:
                        _apply_folded_adapter(hs_bf16, q_up, wall_q_delta, q_norm_ad, out=idx_all)
                    else:
                        idx_all = idx_all + _apply_folded_adapter(hs_bf16, q_up, wall_q_delta, q_norm_ad)
                if (not use_qonly) and k_up is not None and wk_delta is not None:
                    k_slice = idx_all[:, wk_off : wk_off + wk_rows]
                    if _FUSED_ADAPTER:
                        _apply_folded_adapter(hs_bf16, k_up, wk_delta, k_norm_ad, out=k_slice)
                    else:
                        k_slice.add_(_apply_folded_adapter(hs_bf16, k_up, wk_delta, k_norm_ad))
    if n_tok <= iq_out.shape[0]:
        iq = iq_out[:n_tok]
        iw = iw_out[:n_tok]
        ir = ir_out[:n_tok]
    else:
        iq = torch.empty((n_tok, g_local, r_heads, d_dim), dtype=torch.bfloat16, device=hs_bf16.device)
        iw = torch.empty((n_tok, g_local, r_heads), dtype=torch.float32, device=hs_bf16.device)
        ir = torch.empty((n_tok, g_local, max(1, rel_rank)), dtype=ir_out.dtype, device=hs_bf16.device)
    ir_is_bf16 = ir.dtype == torch.bfloat16
    ik_is_dg = ik_pool.dtype == torch.uint8 and ik_pool.ndim == 4 and int(ik_pool.shape[1]) == 64
    ik_is_d32_int4 = _is_d32_int4_pool(ik_pool)
    ik_is_d128_int4 = _is_d128_int4_had_pool(ik_pool)
    ik_is_fp8 = ik_is_dg or (ik_pool.dtype == torch.float8_e4m3fn)
    pool_slots = (int(ik_pool.shape[0]) * 64) if ik_is_dg else int(ik_pool.shape[0])
    rope_half = int(rope_dim) // 2
    if n_tok > 0:
        loc_1d = out_cache_loc.reshape(-1) if (do_save and out_cache_loc is not None and out_cache_loc.ndim != 1) else out_cache_loc
        d128_k_rope_buf = None
        d128_n_scatter = 0
        if do_save and ik_is_d128_int4 and loc_1d is not None:
            if int(d_dim) != 128:
                raise ValueError(f"D=128 INT4-Had scatter requires d_dim=128, got d_dim={d_dim}")
            if ik_scale_pool is None:
                raise ValueError("D=128 INT4-Had scatter requires non-None float16 ik_scale_pool")
            d128_n_scatter = min(n_tok, int(loc_1d.shape[0]))
            if d128_n_scatter > 0:
                _kr_pool = _STATE._d128_k_rope_buf
                if (
                    _kr_pool is not None
                    and int(_kr_pool.shape[0]) >= d128_n_scatter
                    and int(_kr_pool.shape[1]) == int(k_groups)
                    and _kr_pool.device == hs_bf16.device
                ):
                    d128_k_rope_buf = _kr_pool[:d128_n_scatter]
                else:
                    d128_k_rope_buf = torch.empty(
                        (d128_n_scatter, int(k_groups), 128), dtype=torch.bfloat16, device=hs_bf16.device
                    )
        contig_k_out = bool(d128_k_rope_buf is not None)
        triton_save_ik = (do_save and (not ik_is_d32_int4) and (not ik_is_d128_int4)) or contig_k_out
        loc_len = d128_n_scatter if contig_k_out else (int(loc_1d.shape[0]) if (triton_save_ik and loc_1d is not None) else 0)
        loc_t = loc_1d if (triton_save_ik and (not contig_k_out) and loc_1d is not None) else idx_all
        has_wb = w_bias is not None
        wb_t = w_bias if has_wb else q_norm_w
        pos_1d = _positions_1d(positions) if rope_half > 0 else idx_all
        rcos = rope_cos if (rope_half > 0 and rope_cos is not None) else q_norm_w
        rsin = rope_sin if (rope_half > 0 and rope_sin is not None) else q_norm_w
        max_rope_pos = int(rope_cos.shape[0]) if (rope_half > 0 and rope_cos is not None) else 1
        if ik_is_dg:
            _u8_2d = ik_pool.view(int(ik_pool.shape[0]), 64 * (d_dim + 4))
            ik_pool_t = _u8_2d.view(torch.float8_e4m3fn)
            ik_sc_t = _u8_2d[:, 64 * d_dim :].view(torch.float32)
            triton_pool_slots = pool_slots
        elif contig_k_out:
            ik_pool_t = d128_k_rope_buf
            ik_sc_t = q_norm_w
            triton_pool_slots = d128_n_scatter
        elif ik_is_d32_int4 or ik_is_d128_int4:
            ik_pool_t = idx_all
            ik_sc_t = q_norm_w
            triton_pool_slots = pool_slots
        else:
            ik_pool_t = ik_pool
            ik_sc_t = ik_scale_pool if (ik_is_fp8 and ik_scale_pool is not None) else q_norm_w
            triton_pool_slots = pool_slots
        _sgl_indexer_norm_split_scatter_kernel[(n_tok,)] (
            idx_all,
            q_norm_w,
            k_norm_w,
            k_norm_b,
            wb_t,
            pos_1d,
            rcos,
            rsin,
            loc_t,
            ik_pool_t,
            ik_sc_t,
            iq,
            iw,
            ir,
            max_rope_pos,
            triton_pool_slots,
            loc_len,
            SAVE_IK=triton_save_ik,
            HAS_INKLING=bool(has_inkling),
            IR_BF16=ir_is_bf16,
            Q_RMS_NORM=bool(q_rms_norm),
            K_RMS_NORM=bool(k_rms_norm),
            HAS_W_BIAS=has_wb,
            IK_FP8=(False if contig_k_out else ik_is_fp8),
            G_LOCAL=g_local,
            K_GROUPS=int(k_groups),
            R_HEADS=r_heads,
            D=d_dim,
            ROPE_HALF=rope_half,
            REL_RANK=rel_rank,
            ROW_DIM=int(idx_all.stride(0)),
            HAS_K_IN_WALL=not use_qonly,
            DG_PACKED=(False if contig_k_out else ik_is_dg),
            STATIC_K_SCALE=float(_IK_FP8_STATIC_SCALE),
            CONTIG_K_OUT=contig_k_out,
            num_warps=4,
        )
        if contig_k_out and loc_1d is not None:
            from sparseattn.decode.hopper_d128_int4_cuda import fwht128_quant_k_int4_scatter

            loc_d128 = loc_1d[:d128_n_scatter] if d128_n_scatter < int(loc_1d.shape[0]) else loc_1d
            if not loc_d128.is_contiguous():
                loc_d128 = loc_d128.contiguous()
            fwht128_quant_k_int4_scatter(
                d128_k_rope_buf,
                loc_d128,
                ik_pool,
                ik_scale_pool,
                skip_zero_slot=True,
            )
        elif do_save and ik_is_d32_int4 and loc_1d is not None:
            if int(d_dim) != 32 or int(k_groups) != 1:
                raise ValueError(
                    f"D=32 INT4 scatter requires d_dim=32, k_groups=1; got d_dim={d_dim}, k_groups={k_groups}"
                )
            n_scatter = min(n_tok, int(loc_1d.shape[0]))
            if n_scatter > 0:
                from sparseattn.decode.d32_p64_cuda import launch_d32_k_norm_rope_int4_scatter

                loc_d32 = _mask_oob_cache_loc(
                    loc_1d[:n_scatter] if n_scatter < int(loc_1d.shape[0]) else loc_1d,
                    pool_slots,
                    min_slot=1,
                )
                idx_d32 = idx_all[:n_scatter] if n_scatter < n_tok else idx_all
                pos_d32 = _positions_1d(positions) if rope_half > 0 else None
                if pos_d32 is not None and n_scatter < int(pos_d32.shape[0]):
                    pos_d32 = pos_d32[:n_scatter]
                launch_d32_k_norm_rope_int4_scatter(
                    idx_d32,
                    k_norm_w,
                    k_norm_b,
                    loc_d32,
                    ik_pool,
                    col_offset=int(g_local * r_heads * d_dim),
                    k_rms_norm=bool(k_rms_norm),
                    positions=pos_d32,
                    rope_cos=rope_cos if rope_half > 0 else None,
                    rope_sin=rope_sin if rope_half > 0 else None,
                    rope_dim=int(rope_dim),
                    static_k_scale=_resolve_d32_int4_scale(k_int4_scale),
                    ik_scales_out=None,
                )
    return iq, iw, ir


def run_k_only_indexer_scatter(
    hidden_states_2d: Tensor,   # [N_TOK, H] bf16
    wk_weight: Tensor,          # [K_GROUPS * D, H] bf16 (view into `idx_wall`)
    k_norm_w: Tensor,           # [D] fp32
    k_norm_b: Tensor,           # [D] fp32
    out_cache_loc: Optional[Tensor],
    ik_pool: Tensor,            # [POOL_SLOTS, K_GROUPS, D] bf16/fp8, DG packed, D32 INT4, or [POOL_SLOTS, K_GROUPS, 16] int32 D128 INT4-Had
    *,
    k_groups: int = 1,
    k_rms_norm: bool = False,
    positions: Optional[Tensor] = None,
    rope_cos: Optional[Tensor] = None,
    rope_sin: Optional[Tensor] = None,
    rope_dim: int = 0,
    ik_scale_pool: Optional[Tensor] = None,
    k_int4_scale: float = 0.0,
) -> None:
    n_tok = int(hidden_states_2d.shape[0])
    if n_tok <= 0 or out_cache_loc is None:
        return
    loc_1d = out_cache_loc.reshape(-1) if out_cache_loc.ndim != 1 else out_cache_loc
    n_eff = min(n_tok, int(loc_1d.shape[0]))
    if n_eff <= 0:
        return
    hs_in = hidden_states_2d[:n_eff] if n_eff < n_tok else hidden_states_2d
    loc_use = loc_1d[:n_eff] if n_eff < int(loc_1d.shape[0]) else loc_1d
    pos_use = positions
    if pos_use is not None and n_eff < n_tok:
        pos_flat = _positions_1d(pos_use)
        if pos_flat is not None and int(pos_flat.shape[0]) > n_eff:
            pos_use = pos_flat[:n_eff]
    n_tok = n_eff
    hs_bf16 = (
        hs_in
        if hs_in.dtype == torch.bfloat16
        else hs_in.to(torch.bfloat16)
    )
    wk_cat_entry = (
        _STATE.wk_cat_adapters.get(wk_weight.data_ptr())
        if (_STATE.has_adapters and _FUSED_ADAPTER and _ADAPTER_FOLD_NORM)
        else None
    )
    if wk_cat_entry is not None:
        both_k = F.linear(hs_bf16, wk_cat_entry["wk_cat"])
        wk_rows = int(wk_cat_entry["wk_rows"])
        ik_raw = both_k[:, :wk_rows]
        raw_k = both_k[:, wk_rows:]
        if wk_cat_entry["k_has_norm"]:
            inv_rms = _fused_adapter_inv_rms(hs_bf16)
            mid_k = _fused_adapter_scaled_silu_and_mul(raw_k, inv_rms)
        else:
            mid_k = F.silu(raw_k)
        _addmm_in_place(ik_raw, mid_k, wk_cat_entry["wk_delta"])
    else:
        ik_raw = F.linear(hs_bf16, wk_weight)
        if _STATE.has_adapters:
            wk_ad = _STATE.wk_adapters.get(wk_weight.data_ptr())
            if wk_ad is not None:
                if len(wk_ad) == 3:
                    k_ad_up, wk_delta, k_norm_ad = wk_ad
                else:
                    k_ad_up, wk_delta = wk_ad
                    k_norm_ad = None
                ik_raw = ik_raw + _apply_folded_adapter(hs_bf16, k_ad_up, wk_delta, k_norm_ad)
    d_dim = int(wk_weight.shape[0]) // int(k_groups)
    ik_is_dg = ik_pool.dtype == torch.uint8 and ik_pool.ndim == 4 and int(ik_pool.shape[1]) == 64
    ik_is_d32_int4 = _is_d32_int4_pool(ik_pool)
    ik_is_d128_int4 = _is_d128_int4_had_pool(ik_pool)
    pool_slots = (int(ik_pool.shape[0]) * 64) if ik_is_dg else int(ik_pool.shape[0])
    if ik_is_d128_int4:
        if int(d_dim) != 128:
            raise ValueError(f"D=128 INT4-Had k-only scatter requires d_dim=128, got d_dim={d_dim}")
        if ik_scale_pool is None:
            raise ValueError("D=128 INT4-Had k-only scatter requires non-None float16 ik_scale_pool")
        from sparseattn.decode.hopper_d128_int4_cuda import fwht128_quant_k_int4_scatter

        rope_half = int(rope_dim) // 2
        pos_1d = _positions_1d(pos_use) if rope_half > 0 else ik_raw
        rcos = rope_cos if (rope_half > 0 and rope_cos is not None) else k_norm_w
        rsin = rope_sin if (rope_half > 0 and rope_sin is not None) else k_norm_w
        max_rope_pos = int(rope_cos.shape[0]) if (rope_half > 0 and rope_cos is not None) else 1
        _kr_pool = _STATE._d128_k_only_rope_buf
        if (
            _kr_pool is not None
            and int(_kr_pool.shape[0]) >= n_tok
            and int(_kr_pool.shape[1]) == int(k_groups)
            and _kr_pool.device == hs_bf16.device
        ):
            k_rope_buf = _kr_pool[:n_tok]
        else:
            k_rope_buf = torch.empty((n_tok, int(k_groups), 128), dtype=torch.bfloat16, device=hs_bf16.device)
        _sgl_indexer_k_only_scatter_kernel[(n_tok,)](
            ik_raw,
            k_norm_w,
            k_norm_b,
            pos_1d,
            rcos,
            rsin,
            loc_use,
            k_rope_buf,
            k_norm_w,
            max_rope_pos,
            n_tok,
            K_RMS_NORM=bool(k_rms_norm),
            IK_FP8=False,
            K_GROUPS=int(k_groups),
            D=128,
            ROPE_HALF=rope_half,
            DG_PACKED=False,
            STATIC_K_SCALE=0.0,
            IK_RAW_STRIDE=int(ik_raw.stride(0)),
            CONTIG_K_OUT=True,
            num_warps=2 if k_groups == 1 else 4,
        )
        loc_c = loc_use if loc_use.is_contiguous() else loc_use.contiguous()
        fwht128_quant_k_int4_scatter(
            k_rope_buf,
            loc_c,
            ik_pool,
            ik_scale_pool,
            skip_zero_slot=True,
        )
        return
    if ik_is_d32_int4:
        if int(d_dim) != 32 or int(k_groups) != 1:
            raise ValueError(
                f"D=32 INT4 k-only scatter requires d_dim=32, k_groups=1; got d_dim={d_dim}, k_groups={k_groups}"
            )
        from sparseattn.decode.d32_p64_cuda import launch_d32_k_norm_rope_int4_scatter

        rope_half = int(rope_dim) // 2
        safe_loc = _mask_oob_cache_loc(loc_use, pool_slots, min_slot=1)
        launch_d32_k_norm_rope_int4_scatter(
            ik_raw,
            k_norm_w,
            k_norm_b,
            safe_loc,
            ik_pool,
            col_offset=0,
            k_rms_norm=bool(k_rms_norm),
            positions=_positions_1d(pos_use) if rope_half > 0 else None,
            rope_cos=rope_cos if rope_half > 0 else None,
            rope_sin=rope_sin if rope_half > 0 else None,
            rope_dim=int(rope_dim),
            static_k_scale=_resolve_d32_int4_scale(k_int4_scale),
            ik_scales_out=None,
        )
        return
    ik_is_fp8 = ik_is_dg or (ik_pool.dtype == torch.float8_e4m3fn)
    rope_half = int(rope_dim) // 2
    pos_1d = _positions_1d(pos_use) if rope_half > 0 else ik_raw
    rcos = rope_cos if (rope_half > 0 and rope_cos is not None) else k_norm_w
    rsin = rope_sin if (rope_half > 0 and rope_sin is not None) else k_norm_w
    max_rope_pos = int(rope_cos.shape[0]) if (rope_half > 0 and rope_cos is not None) else 1
    if ik_is_dg:
        _u8_2d = ik_pool.view(int(ik_pool.shape[0]), 64 * (d_dim + 4))
        ik_pool_t = _u8_2d.view(torch.float8_e4m3fn)
        ik_sc_t = _u8_2d[:, 64 * d_dim :].view(torch.float32)
    else:
        ik_pool_t = ik_pool
        ik_sc_t = ik_scale_pool if (ik_is_fp8 and ik_scale_pool is not None) else k_norm_w
    _sgl_indexer_k_only_scatter_kernel[(n_tok,)](
        ik_raw,
        k_norm_w,
        k_norm_b,
        pos_1d,
        rcos,
        rsin,
        loc_use,
        ik_pool_t,
        ik_sc_t,
        max_rope_pos,
        pool_slots,
        K_RMS_NORM=bool(k_rms_norm),
        IK_FP8=ik_is_fp8,
        K_GROUPS=int(k_groups),
        D=d_dim,
        ROPE_HALF=rope_half,
        DG_PACKED=ik_is_dg,
        STATIC_K_SCALE=float(_IK_FP8_STATIC_SCALE),
        IK_RAW_STRIDE=int(ik_raw.stride(0)),
        num_warps=2 if k_groups == 1 else 4,
    )


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


def _parse_nonneg_int_env(*names: str, default: int = 0) -> int:
    raw = _env_first(*names, default="")
    if not raw:
        return int(default)
    val = int(raw)
    if val < 0:
        raise ValueError(f"[sglang_qwen38_sparse] Invalid negative value {raw!r} for {names[0]}")
    return val


def _parse_subpage_g(raw: Optional[str]) -> int:
    """Parse `SGLANG_SPARSE_SUBPAGE_G`: default `0` (off), accepts `16` or `64`."""
    if raw is None:
        return 0
    s = str(raw).strip().lower()
    if s in ("", "0", "off", "false", "none"):
        return 0
    if s == "16":
        return 16
    if s == "64":
        return 64
    raise ValueError(
        f"[sglang_qwen38_sparse] Invalid SGLANG_SPARSE_SUBPAGE_G={raw!r}; expected 0, 16, or 64"
    )


def _parse_c2f_g(raw: Optional[str]) -> int:
    """Parse `SGLANG_SPARSE_C2F_G`: default `16`, accepts `16` or `64`."""
    if raw is None:
        return 16
    s = str(raw).strip()
    if s == "":
        return 16
    if s == "16":
        return 16
    if s == "64":
        return 64
    raise ValueError(
        f"[sglang_qwen38_sparse] Invalid SGLANG_SPARSE_C2F_G={raw!r}; expected 16 or 64"
    )


_VALID_C2F_CANDS = (4096, 8192, 16384, 32768, 49152)


def _parse_c2f_cand(raw: Optional[str]) -> int:
    """Parse `SGLANG_SPARSE_C2F_CAND`: default `8192`, accepts `4096, 8192, 16384, 32768, 49152`."""
    if raw is None:
        return 8192
    s = str(raw).strip()
    if s == "":
        return 8192
    try:
        val = int(s)
    except ValueError as exc:
        raise ValueError(
            f"[sglang_qwen38_sparse] Invalid SGLANG_SPARSE_C2F_CAND={raw!r}; "
            f"expected one of {_VALID_C2F_CANDS}"
        ) from exc
    if val not in _VALID_C2F_CANDS:
        raise ValueError(
            f"[sglang_qwen38_sparse] Invalid SGLANG_SPARSE_C2F_CAND={raw!r}; "
            f"expected one of {_VALID_C2F_CANDS}"
        )
    return val


def _get_green_ar_sms() -> int:
    return _parse_nonneg_int_env(
        "SGLANG_SPARSE_SYNC_GREEN_AR_SMS",
        "SGLANG_SPARSE_GREEN_AR_SMS",
        default=0,
    )


def _get_idx_green_sms() -> int:
    return _parse_nonneg_int_env(
        "SGLANG_SPARSE_IDX_GREEN_SMS",
        default=0,
    )


_USE_DG_MQA = os.environ.get("SGLANG_SPARSE_DG_MQA", "0").strip() == "1"
_DG_MQA_SMS = int(os.environ.get("SGLANG_SPARSE_DG_MQA_SMS", "0") or "0")
_USE_D16_CUDA = os.environ.get("SGLANG_SPARSE_D16_CUDA", "0").strip() == "1"
_USE_D32_INT4 = os.environ.get("SGLANG_SPARSE_D32_INT4", "0").strip() == "1"


def _parse_ik_int4_had_env(raw: Optional[str] = None) -> bool:
    """Parse `SGLANG_SPARSE_IK_INT4_HAD`: default OFF (`"0"`), opt-in `"1"` for D=128 R=2 sym_int4_had_g128."""
    if raw is None:
        raw = os.environ.get("SGLANG_SPARSE_IK_INT4_HAD", "0")
    return str(raw).strip() == "1"


_USE_IK_INT4_HAD = _parse_ik_int4_had_env()
_D128_INT4_CTAS_OVERRIDE = _parse_nonneg_int_env("SGLANG_SPARSE_D128_INT4_CTAS", default=0)
_D128_INT4_CUDA_CTAS = (
    _D128_INT4_CTAS_OVERRIDE if _D128_INT4_CTAS_OVERRIDE > 0 else 396
)
_USE_WGMMA_V3 = os.environ.get("SGLANG_SPARSE_WGMMA_V3", "0").strip() == "1"
_FAST_MAP_POS = os.environ.get("SGLANG_SPARSE_FAST_MAP_POS", "0").strip() == "1"
_W7_COMPACT_PT = os.environ.get("SGLANG_SPARSE_W7_COMPACT_PT", "0").strip() == "1"
_WGMMA_V3_CTAS_OVERRIDE = _parse_nonneg_int_env("SGLANG_SPARSE_WGMMA_V3_CTAS", default=0)
_WGMMA_V3_CUDA_CTAS = (
    _WGMMA_V3_CTAS_OVERRIDE if _WGMMA_V3_CTAS_OVERRIDE > 0 else 528
)
_D32_ACC_FP16 = os.environ.get("SGLANG_SPARSE_D32_ACC_FP16", "1").strip() != "0"
_D32_P64_CTAS_OVERRIDE = _parse_nonneg_int_env("SGLANG_SPARSE_D32_P64_CTAS", default=0)
_D32_CUDA_CTAS = (
    _D32_P64_CTAS_OVERRIDE
    if _D32_P64_CTAS_OVERRIDE > 0
    else _parse_nonneg_int_env("SGLANG_SPARSE_D32_CUDA_CTAS", default=528)
)
_D32_INT4_STATIC_SCALE = float(os.environ.get("SGLANG_SPARSE_D32_INT4_STATIC_SCALE", "0") or "0")
_D32_INT4_DEFAULT_SCALE = 0.15
_SUBPAGE_G = _parse_subpage_g(os.environ.get("SGLANG_SPARSE_SUBPAGE_G", "0"))
_C2F_TOPK = os.environ.get("SGLANG_SPARSE_C2F_TOPK", "0").strip() == "1"
_C2F_G = _parse_c2f_g(os.environ.get("SGLANG_SPARSE_C2F_G", "16"))
_C2F_CAND = _parse_c2f_cand(os.environ.get("SGLANG_SPARSE_C2F_CAND", "8192"))
_C2F_PDL = os.environ.get("SGLANG_SPARSE_C2F_PDL", "0").strip() == "1"
if _C2F_TOPK and _SUBPAGE_G > 0:
    raise ValueError(
        f"[sglang_qwen38_sparse] SGLANG_SPARSE_C2F_TOPK=1 and SGLANG_SPARSE_SUBPAGE_G={_SUBPAGE_G} "
        f"are mutually exclusive; disable one of them."
    )

# Opt-in Native SGLang FA3 Sparse-GQA (`page_size=1`, `causal=True`; default OFF = "0")
_NATIVE_FA3_GQA = os.environ.get("SGLANG_SPARSE_NATIVE_FA3_GQA", "0").strip() == "1"
_NATIVE_FA3_SPLITS = _parse_nonneg_int_env("SGLANG_SPARSE_NATIVE_FA3_SPLITS", default=0)
_NATIVE_FA3_PACK_GQA = os.environ.get("SGLANG_SPARSE_NATIVE_FA3_PACK_GQA", "0").strip() == "1"
_NATIVE_FA3_CACHE: Optional[Tuple[object, frozenset]] = None
_NATIVE_FA3_LOAD_TRIED: bool = False
_native_fa3_gqa._reset_native_fa3_cache()

# Opt-in Zero-Retrain Induction Cursor pinning (default OFF = "0")
_INDUCTION_CURSOR = os.environ.get("SGLANG_SPARSE_INDUCTION_CURSOR", "0").strip() == "1"
_CURSOR_M = _parse_nonneg_int_env("SGLANG_SPARSE_CURSOR_M", default=8)
_CURSOR_W = _parse_nonneg_int_env("SGLANG_SPARSE_CURSOR_W", default=8)


def _reset_native_fa3_cache() -> None:
    """Reset lazy FA3 import cache (delegates to `_native_fa3_gqa`)."""
    global _NATIVE_FA3_CACHE, _NATIVE_FA3_LOAD_TRIED
    _native_fa3_gqa._reset_native_fa3_cache()
    _NATIVE_FA3_CACHE = None
    _NATIVE_FA3_LOAD_TRIED = False


def _get_native_fa3_fn() -> Tuple[Optional[object], frozenset]:
    """Resolve the installed FA3 kernel through the shared lazy loader."""
    global _NATIVE_FA3_CACHE, _NATIVE_FA3_LOAD_TRIED
    if not _NATIVE_FA3_LOAD_TRIED and _native_fa3_gqa._NATIVE_FA3_LOAD_TRIED:
        _native_fa3_gqa._reset_native_fa3_cache()
    res = _native_fa3_gqa._get_native_fa3_fn()
    _NATIVE_FA3_CACHE = _native_fa3_gqa._NATIVE_FA3_CACHE
    _NATIVE_FA3_LOAD_TRIED = _native_fa3_gqa._NATIVE_FA3_LOAD_TRIED
    return res


def _can_use_native_fa3_gqa(
    *,
    bs: int,
    q_per_req: int,
    h_local: int,
    hk_local: int,
    head_dim: int,
    k_eff: int,
    dense_max_len: int,
    dense_above_len: int = 0,
    sel_is_sorted_packed: bool,
    sink_tokens: int,
    local_window: int,
    q_is_bf16: bool,
    k_is_bf16: bool,
    v_is_bf16: bool,
    enabled: Optional[bool] = None,
) -> bool:
    """Re-export of `_native_fa3_gqa._can_use_native_fa3_gqa` honoring module-global `_NATIVE_FA3_GQA`."""
    return _native_fa3_gqa._can_use_native_fa3_gqa(
        bs=bs,
        q_per_req=q_per_req,
        h_local=h_local,
        hk_local=hk_local,
        head_dim=head_dim,
        k_eff=k_eff,
        dense_max_len=dense_max_len,
        dense_above_len=dense_above_len,
        sel_is_sorted_packed=sel_is_sorted_packed,
        sink_tokens=sink_tokens,
        local_window=local_window,
        q_is_bf16=q_is_bf16,
        k_is_bf16=k_is_bf16,
        v_is_bf16=v_is_bf16,
        enabled=(_NATIVE_FA3_GQA if enabled is None else bool(enabled)),
    )


def _build_fa3_page_table_and_seqlens(
    sel_packed: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    *,
    bs: int,
    k_eff: int,
    fa3_pt_buf: Optional[Tensor] = None,
    fa3_cseq_buf: Optional[Tensor] = None,
    k_short: int = 0,
    k_long_thresh: int = 0,
    kv_pool_slots: int = 0,
) -> Tuple[Tensor, Tensor]:
    """Re-export of `_native_fa3_gqa._build_fa3_page_table_and_seqlens`."""
    return _native_fa3_gqa._build_fa3_page_table_and_seqlens(
        sel_packed,
        raw_seq_lens,
        total_lens,
        bs=bs,
        k_eff=k_eff,
        fa3_pt_buf=fa3_pt_buf,
        fa3_cseq_buf=fa3_cseq_buf,
        k_short=k_short,
        k_long_thresh=k_long_thresh,
        kv_pool_slots=kv_pool_slots,
    )


def _load_induction_cursor_proto():
    """Re-export of `_induction_cursor_runtime._load_induction_cursor_proto`."""
    return _induction_cursor_runtime._load_induction_cursor_proto()


class InductionCursorState(_induction_cursor_runtime.InductionCursorState):
    """Re-export of `_induction_cursor_runtime.InductionCursorState` bound to `_zero_valid_req_slots`."""

    def __init__(self, *args, **kwargs) -> None:
        kwargs.setdefault(
            "zero_valid_req_slots_fn",
            lambda buf, rpi, bs: _zero_valid_req_slots(buf, rpi, bs),
        )
        kwargs.setdefault("load_proto_fn", _load_induction_cursor_proto)
        super().__init__(*args, **kwargs)


_D16_P64_CTAS_OVERRIDE = _parse_nonneg_int_env("SGLANG_SPARSE_D16_P64_CTAS", default=0)
_SUBPAGE_CTAS_OVERRIDE = _parse_nonneg_int_env("SGLANG_SPARSE_SUBPAGE_CTAS", default=0)
_D16_CUDA_CTAS = (
    _D16_P64_CTAS_OVERRIDE
    if _D16_P64_CTAS_OVERRIDE > 0
    else _parse_nonneg_int_env("SGLANG_SPARSE_D16_CUDA_CTAS", default=1056)
)
_IK_FP8_STATIC_SCALE = float(os.environ.get("SGLANG_SPARSE_IK_FP8_STATIC_SCALE", "0") or "0")
_SYNC_JOIN_BEFORE_GEMM = (
    _env_first("SGLANG_SPARSE_SYNC_JOIN_BEFORE_GEMM", "SGLANG_SPARSE_JOIN_BEFORE_GEMM", default="0") == "1"
)
_AR_GREEN_SPLIT_LN = os.environ.get("SGLANG_SPARSE_AR_GREEN_SPLIT_LN", "1").strip() != "0"
_DOWN_PROJ_AR_OVERLAP = os.environ.get("SGLANG_SPARSE_DOWN_PROJ_AR_OVERLAP", "1").strip() != "0"


def _resolve_attn_tp_all_reduce():
    """Safely resolve SGLang's `attention_tensor_model_parallel_all_reduce` without crashing on mocks."""
    try:
        from sglang.srt.distributed.communication_op import (
            attention_tensor_model_parallel_all_reduce,
        )

        return attention_tensor_model_parallel_all_reduce
    except Exception:
        try:
            from sglang.srt.distributed import attention_tensor_model_parallel_all_reduce

            return attention_tensor_model_parallel_all_reduce
        except Exception:
            return None


def _resolve_tp_all_reduce():
    """Safely resolve SGLang's `tensor_model_parallel_all_reduce` without crashing on mocks."""
    try:
        from sglang.srt.distributed.communication_op import (
            tensor_model_parallel_all_reduce,
        )

        return tensor_model_parallel_all_reduce
    except Exception:
        try:
            from sglang.srt.distributed import tensor_model_parallel_all_reduce

            return tensor_model_parallel_all_reduce
        except Exception:
            return None


def _is_enabled_flag(obj, attr: str) -> bool:
    val = getattr(obj, attr, False)
    if callable(val):
        return False
    return bool(val)


def _resolve_req_to_token(forward_batch, be=None, fa_be=None) -> Optional[Tensor]:
    """Safely resolve `req_to_token` without crashing when `ForwardBatch` omits `req_to_token_pool` (e.g., breakable prefill CG capture)."""
    rtt = getattr(fa_be, "req_to_token", None) if fa_be is not None else None
    if rtt is not None:
        return rtt
    for obj in (forward_batch, be, fa_be):
        if obj is None:
            continue
        rpool = getattr(obj, "req_to_token_pool", None)
        if rpool is not None:
            rtt = getattr(rpool, "req_to_token", None)
            if rtt is not None:
                return rtt
    return getattr(be, "req_to_token", None) if be is not None else None


def _is_sparse_decode_or_verify_batch(forward_batch) -> bool:
    """Return True iff `forward_batch` is a non-idle DECODE or TARGET_VERIFY batch (strictly False for EXTEND/IDLE/None).

    NOTE: In SGLang 0.5.23, `ForwardMode.TARGET_VERIFY.is_extend()` returns `True`!
    Always check `is_decode()` and `is_target_verify()` BEFORE `is_extend()`.
    """
    if forward_batch is None:
        return False
    fmode = getattr(forward_batch, "forward_mode", None)
    if fmode is None:
        return False
    if hasattr(fmode, "is_idle") and fmode.is_idle():
        return False
    if hasattr(fmode, "is_draft_extend_v2") and fmode.is_draft_extend_v2():
        return False
    if hasattr(fmode, "is_decode") and fmode.is_decode():
        return True
    if hasattr(fmode, "is_target_verify") and fmode.is_target_verify():
        return True
    if hasattr(fmode, "is_extend") and fmode.is_extend():
        return False
    return False


def _can_split_prepare_mlp_ar_ln(layer_communicator, hidden_states, forward_batch) -> bool:
    """Return True iff `layer_communicator.prepare_mlp` executes only
    `attention_tensor_model_parallel_all_reduce(hidden_states)` followed by
    `post_attention_layernorm(hidden_states, residual)` (when `hidden_states.shape[0] != 0`),
    so we can run ONLY the AllReduce on the 40-SM `ar_green_stream` and keep
    `post_attention_layernorm` on the full 132-SM main stream.
    """
    if layer_communicator is None or hidden_states is None:
        return False
    if forward_batch is not None and not _is_sparse_decode_or_verify_batch(forward_batch):
        return False
    ctx = getattr(layer_communicator, "_context", None)
    if ctx is None:
        return False
    if int(getattr(ctx, "attn_dp_size", 1)) != 1 or int(getattr(ctx, "tp_size", 1)) <= 1:
        return False
    if not callable(getattr(layer_communicator, "post_attention_layernorm", None)):
        return False
    comm_fn = getattr(layer_communicator, "_communicate_with_all_reduce_and_layer_norm_fn", None)
    if comm_fn is None:
        return False
    fn_target = getattr(comm_fn, "func", comm_fn)
    fn_name = getattr(fn_target, "__name__", "")
    if fn_name not in ("_gather_hidden_states_and_residual", "_tp_attn_all_reduce_and_layernorm"):
        return False
    for flag_name in (
        "input_scattered",
        "apply_aiter_all_reduce_fusion",
        "apply_flashinfer_allreduce_fusion",
        "enable_flashinfer_allreduce_fusion",
        "enable_aiter_allreduce_fusion",
        "apply_symm_mem_allreduce_fusion",
        "quantize_communications",
    ):
        if _is_enabled_flag(layer_communicator, flag_name) or _is_enabled_flag(ctx, flag_name):
            return False
    # Note: `enable_fused_ar_quant` is intentionally NOT checked here because in SGLang's
    # `LayerCommunicator`, `enable_fused_ar_quant` is ONLY used in `prepare_attn`, not `prepare_mlp`.
    rs_fn = getattr(layer_communicator, "should_use_reduce_scatter", None)
    if callable(rs_fn) and forward_batch is not None:
        try:
            if rs_fn(forward_batch):
                return False
        except Exception:
            return False
    return _resolve_attn_tp_all_reduce() is not None


def _is_down_proj_ar_mode(forward_batch) -> bool:
    """Return True for non-idle decode / MTP target-verify batches eligible for down_proj AR overlap.

    NOTE: In SGLang 0.5.23, `ForwardMode.TARGET_VERIFY.is_extend()` returns `True`!
    Always check `is_decode()` and `is_target_verify()` BEFORE `is_extend()`.
    """
    if forward_batch is None:
        return False
    fmode = getattr(forward_batch, "forward_mode", None)
    if fmode is None:
        return False
    if hasattr(fmode, "is_idle") and fmode.is_idle():
        return False
    if hasattr(fmode, "is_draft_extend_v2") and fmode.is_draft_extend_v2():
        return False
    if hasattr(fmode, "is_decode_or_idle") and fmode.is_decode_or_idle():
        return True
    if hasattr(fmode, "is_decode") and fmode.is_decode():
        return True
    if hasattr(fmode, "is_target_verify") and fmode.is_target_verify():
        return True
    if hasattr(fmode, "is_extend") and fmode.is_extend():
        return False
    return False


def _can_use_down_proj_ar_overlap(
    *,
    enabled: bool,
    e_next_attn,
    fuse_mlp_allreduce: bool,
    mlp_reduce_scatter: bool,
    mlp_module,
    moe_cls,
    layer_communicator,
    forward_batch,
    sync_active_job,
    idx_stream,
) -> bool:
    """Return True iff layer `L`'s MLP `down_proj` AllReduce can be lifted onto `ar_green_stream`
    to overlap `(L + 1, "prepare_attn")` on `idx_stream`.
    """
    if not enabled or e_next_attn is None or sync_active_job is None or idx_stream is None:
        return False
    if isinstance(e_next_attn, tuple) and len(e_next_attn) >= 2 and e_next_attn[1] == "prep":
        return False
    if fuse_mlp_allreduce or mlp_reduce_scatter:
        return False
    if moe_cls is not None and isinstance(mlp_module, moe_cls):
        return False
    if layer_communicator is None:
        return False
    ctx = getattr(layer_communicator, "_context", None)
    if getattr(layer_communicator, "is_last_layer", False) or getattr(ctx, "is_last_layer", False):
        return False
    if ctx is None or int(getattr(ctx, "tp_size", 1)) <= 1:
        return False
    if not _is_down_proj_ar_mode(forward_batch):
        return False
    return _resolve_tp_all_reduce() is not None
_CUSTOM_AR_PULL_BLOCKS = _parse_nonneg_int_env(
    "SGLANG_SPARSE_CUSTOM_AR_PULL_BLOCKS",
    "SGLANG_SPARSE_AR_PULL_BLOCKS",
    default=0,
)


def _warn_if_pull_blocks_exceeds_green_ar_sms(
    pull_blocks: int,
    green_ar_sms: int,
) -> Optional[str]:
    """Emit a startup warning when CustomAllreduce pull_blocks exceeds AR Green Context SMs.

    Launching more pull blocks than the AR Green Context's SM count forces multi-wave
    scheduling inside the AR green context (+56..+227 us overhead per step on 4xH200).
    """
    pb = int(pull_blocks)
    sms = int(green_ar_sms)
    if sms > 0 and pb > sms:
        msg = (
            f"[sglang_qwen38_sparse] WARNING: ar_pull_blocks={pb} exceeds "
            f"AR Green Context SMs={sms}; multi-wave AR scheduling will add "
            f"decode latency! Set SGLANG_SPARSE_CUSTOM_AR_PULL_BLOCKS<={sms} "
            f"(e.g. gar={sms}/pull={sms} or gar=32/pull=32)."
        )
        print(msg, flush=True)
        return msg
    return None
_CUSTOM_AR_NUM_MC_BLOCKS = int(os.environ.get("SGLANG_SPARSE_CUSTOM_AR_NUM_MC_BLOCKS", "0") or "0")
_CUSTOM_AR_FORCE_MC = os.environ.get("SGLANG_SPARSE_CUSTOM_AR_FORCE_MC", "0").strip() == "1"
_SR3_NC_OVERRIDE = int(os.environ.get("SGLANG_SPARSE_SR3_NC", "0") or "0")
_SR3_TH_OVERRIDE = int(os.environ.get("SGLANG_SPARSE_SR3_TH", "0") or "0")
_SR3_CAP_OVERRIDE = int(os.environ.get("SGLANG_SPARSE_SR3_CAP", "0") or "0")
_USE_TC_SCORE = os.environ.get("SGLANG_SPARSE_TC_SCORE", "1").strip() != "0"
_USE_W5_INDEXER = os.environ.get("SGLANG_SPARSE_W5", "1").strip() != "0"
_USE_W6_PERSISTENT = os.environ.get("SGLANG_SPARSE_W6_PERSISTENT", "0").strip() == "1"
_USE_W6_FP8_TC = os.environ.get("SGLANG_SPARSE_W6_FP8_TC", "1").strip() != "0"
_W6_TARGET_CTAS = int(os.environ.get("SGLANG_SPARSE_W6_TARGET_CTAS", "528") or "528")
_W6_NUM_WARPS = int(os.environ.get("SGLANG_SPARSE_W6_NUM_WARPS", "4") or "4")
_SYNC_ONLY_SLICE = (not _USE_DG_MQA) and (os.environ.get("SGLANG_SPARSE_SYNC_ONLY_SLICE", "0").strip() == "1")
_SYNC_SLICE_CTAS = int(os.environ.get("SGLANG_SPARSE_SYNC_SLICE_CTAS", "132") or "132")
def _parse_sync_mode(raw: Optional[str] = None) -> str:
    """Parse sync overlap mode from `SGLANG_SPARSE_SYNC_MODE` or `SGLANG_SPARSE_SYNC_OVERLAP_MODE`."""
    if raw is None:
        raw = _env_first("SGLANG_SPARSE_SYNC_MODE", "SGLANG_SPARSE_SYNC_OVERLAP_MODE", default="ar")
    mode = str(raw).strip().lower()
    return mode or "ar"


_SYNC_MODE = _parse_sync_mode()
_USE_W7_BALANCED = os.environ.get("SGLANG_SPARSE_W7_BALANCED", "0").strip() == "1" or _SYNC_ONLY_SLICE
_W7_TARGET_CTAS = int(os.environ.get("SGLANG_SPARSE_W7_CTAS", "528") or "528")
_W7_QLOOP_MODE = os.environ.get("SGLANG_SPARSE_W7_QLOOP", "auto").strip().lower()
_W7_BLOCK_S_ENV = os.environ.get("SGLANG_SPARSE_W7_BLOCK_S", "auto").strip().lower()
_W7_NUM_STAGES_ENV = os.environ.get("SGLANG_SPARSE_W7_NUM_STAGES", "").strip()


def _resolve_w7_block_s(d_dim: int) -> int:
    if _W7_BLOCK_S_ENV in ("128", "256"):
        return int(_W7_BLOCK_S_ENV)
    # Restore 16 KB K-tiles for D<=64 (256 * 64 * 1B = 16 KB, bit-exact with BLOCK_S=128)
    return 256 if int(d_dim) <= 64 else 128


def _resolve_w7_num_stages(block_s: int) -> int:
    if _W7_NUM_STAGES_ENV:
        return max(1, int(_W7_NUM_STAGES_ENV))
    return 3


def _should_use_w7_qloop(ik_is_fp8: bool, q_per_req: int, r_heads: int, act_mode: int, d_dim: int = 64) -> bool:
    if not (ik_is_fp8 and _USE_W6_FP8_TC and int(d_dim) >= 32 and q_per_req > 1 and act_mode in (0, 4, 5)):
        return False
    if _W7_QLOOP_MODE in ("1", "true", "yes", "on"):
        return True
    if _W7_QLOOP_MODE == "auto":
        return (q_per_req * r_heads) > 64
    return False


def _as_i32_contig(t: Tensor) -> Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def _is_d32_int4_pool(ik_pool: Tensor) -> bool:
    """True when `ik_pool` is a packed D=32 INT4 pool `(num_slots, 16)` `torch.uint8` (distinct from 4D DG_MQA)."""
    return bool(
        ik_pool is not None
        and ik_pool.dtype == torch.uint8
        and ik_pool.ndim == 2
        and int(ik_pool.shape[1]) == 16
    )


def _is_d128_int4_had_pool(
    ik_pool: Optional[Tensor], ik_scale_pool: Optional[Tensor] = None
) -> bool:
    """True when `ik_pool` is a Marlin-interleaved D=128 INT4 Hadamard pool `(slots, k_groups, 16)` int32/uint32."""
    if ik_pool is None:
        return False
    u32_dt = getattr(torch, "uint32", None)
    valid_dts = (torch.int32, u32_dt) if u32_dt is not None else (torch.int32,)
    if ik_pool.dtype not in valid_dts or ik_pool.ndim != 3 or int(ik_pool.shape[2]) != 16:
        return False
    if ik_scale_pool is not None:
        if (
            ik_scale_pool.dtype != torch.float16
            or ik_scale_pool.ndim != 2
            or int(ik_scale_pool.shape[0]) != int(ik_pool.shape[0])
            or int(ik_scale_pool.shape[1]) != int(ik_pool.shape[1])
        ):
            return False
    return True


def _can_use_d128_int4_had(
    ik_is_d128_int4: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    per_group_k: bool,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    *,
    page_size: int = 0,
) -> bool:
    """Eligibility guard for Hopper SM90a `hopper_d128_int4_cuda` D=128 R=2 `sym_int4_had_g128` scorer."""
    if page_size > 0 and int(page_size) != 64:
        return False
    return bool(
        (_USE_IK_INT4_HAD or _parse_ik_int4_had_env())
        and ik_is_d128_int4
        and int(d_dim) == 128
        and int(r_heads) == 2
        and bool(per_group_k)
        and int(g_local) >= 1
        and int(k_groups) == int(g_local)
        and (not has_inkling)
        and int(act_mode) in (0, 1)
        and 1 <= int(q_per_req) <= 4
    )


def _resolve_d128_int4_ctas(sliced: bool, slice_ctas: Optional[int] = None) -> int:
    """Resolve persistent CTA grid size for `launch_d128_r2_int4_p64_score` (default 396 = 3 CTAs/SM)."""
    if slice_ctas is not None:
        return max(1, int(slice_ctas))
    if _D128_INT4_CTAS_OVERRIDE > 0:
        return max(1, int(_D128_INT4_CTAS_OVERRIDE))
    if sliced:
        return max(1, int(_SYNC_SLICE_CTAS))
    return max(1, int(_D128_INT4_CUDA_CTAS))


def _extract_k_int4_scales_from_ckpt(
    ck: dict,
    attn_layers: Sequence[int],
    stride: int,
) -> Dict[int, float]:
    """Extract per-pair positive fp32 `k_int4_scale` values from checkpoint metadata."""
    n_attn = len(attn_layers)
    n_pairs = n_attn // max(1, int(stride))
    scales: Dict[int, float] = {}

    def _to_float_list(obj) -> list[float]:
        if obj is None:
            return []
        if isinstance(obj, (int, float)):
            return [float(obj)]
        if hasattr(obj, "detach"):
            obj = obj.detach()
        if hasattr(obj, "cpu"):
            obj = obj.cpu()
        if hasattr(obj, "tolist"):
            raw = obj.tolist()
            if isinstance(raw, (int, float)):
                return [float(raw)]
            return [float(x) for x in raw]
        if isinstance(obj, (list, tuple)):
            return [float(x) for x in obj]
        return []

    raw_scales = _to_float_list(ck.get("k_int4_scale"))
    if raw_scales:
        if len(raw_scales) == n_attn and n_pairs > 0:
            for pid in range(n_pairs):
                val = float(raw_scales[pid * int(stride)])
                if val > 0.0:
                    scales[pid] = val
        elif len(raw_scales) == n_pairs and n_pairs > 0:
            for pid in range(n_pairs):
                val = float(raw_scales[pid])
                if val > 0.0:
                    scales[pid] = val
        elif len(raw_scales) == 1 and raw_scales[0] > 0.0:
            for pid in range(max(1, n_pairs)):
                scales[pid] = float(raw_scales[0])
        if scales:
            return scales

    kq = ck.get("k_quantizers")
    if isinstance(kq, dict) and kq:
        has_attn_indexed = any(f"{i}.k_int4_scale" in kq for i in range(n_pairs, n_attn))
        for pid in range(n_pairs):
            idx = pid * int(stride) if has_attn_indexed else pid
            key = f"{idx}.k_int4_scale"
            if key in kq:
                vals = _to_float_list(kq[key])
                if vals and vals[0] > 0.0:
                    scales[pid] = float(vals[0])
    return scales


def _resolve_d32_int4_scale(ckpt_scale: float = 0.0) -> float:
    """Resolve static INT4 key quantization scale: env override > ckpt layer scale > default 0.15."""
    if _D32_INT4_STATIC_SCALE > 0.0:
        return float(_D32_INT4_STATIC_SCALE)
    if float(ckpt_scale) > 0.0:
        return float(ckpt_scale)
    return float(_D32_INT4_DEFAULT_SCALE)


def _can_use_d16_cuda(
    ik_is_fp8: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    *,
    page_size: int = 0,
) -> bool:
    if page_size > 0 and int(page_size) != 64:
        return False
    return bool(
        _USE_D16_CUDA
        and ik_is_fp8
        and int(d_dim) == 16
        and int(g_local) == 1
        and int(k_groups) == 1
        and (not has_inkling)
        and int(act_mode) == 0
        and int(q_per_req) in (1, 4)
        and 1 <= int(r_heads) <= 32
    )


def _can_use_d32_int4(
    ik_is_d32_int4: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    *,
    page_size: int = 0,
) -> bool:
    """Eligibility guard for SM90 `d32_p64_cuda` D=32 INT4 scorer (`act_mode in (0=relu, 4=lse)`)."""
    if page_size > 0 and int(page_size) != 64:
        return False
    return bool(
        _USE_D32_INT4
        and ik_is_d32_int4
        and int(d_dim) == 32
        and int(g_local) == 1
        and int(k_groups) == 1
        and (not has_inkling)
        and int(act_mode) in (0, 4)
        and int(q_per_req) in (1, 4)
        and 1 <= int(r_heads) <= 16
    )


def _can_use_wgmma_v3_d16_fp8(
    ik_is_fp8: bool,
    ik_is_d32_int4: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    *,
    page_size: int = 0,
) -> bool:
    """Eligibility guard for Hopper SM90a zero-SMEM-K WGMMA v3 D=16 FP8 scorer."""
    if page_size > 0 and int(page_size) != 64:
        return False
    return bool(
        _USE_WGMMA_V3
        and ik_is_fp8
        and (not ik_is_d32_int4)
        and int(d_dim) == 16
        and int(g_local) == 1
        and int(k_groups) == 1
        and (not has_inkling)
        and int(act_mode) == 0
        and int(q_per_req) in (1, 4)
        and 1 <= int(r_heads) <= 16
    )


def _can_use_wgmma_v3_d32_fp8(
    ik_is_fp8: bool,
    ik_is_d32_int4: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    *,
    page_size: int = 0,
) -> bool:
    """Eligibility guard for Hopper SM90a zero-SMEM-K WGMMA v3 D=32 FP8 (`32 B/tok`) scorer."""
    if page_size > 0 and int(page_size) != 64:
        return False
    am = int(act_mode)
    if am not in (0, 6, 7):
        return False
    if am == 6 and (int(r_heads) < 2 or (int(r_heads) % 2) != 0):
        return False
    return bool(
        _USE_WGMMA_V3
        and ik_is_fp8
        and (not ik_is_d32_int4)
        and int(d_dim) == 32
        and int(g_local) == 1
        and int(k_groups) == 1
        and (not has_inkling)
        and int(q_per_req) in (1, 4)
        and 1 <= int(r_heads) <= 16
    )


def _can_use_wgmma_v3_d32_int4(
    ik_is_d32_int4: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    *,
    page_size: int = 0,
) -> bool:
    """Eligibility guard for Hopper SM90a zero-SMEM-K WGMMA v3 D=32 INT4 scorer."""
    return bool(
        _USE_WGMMA_V3
        and _can_use_d32_int4(
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling,
            act_mode,
            q_per_req,
            r_heads,
            page_size=page_size,
        )
    )


def _resolve_wgmma_v3_ctas(sliced: bool, slice_ctas: Optional[int] = None) -> int:
    if slice_ctas is not None:
        return max(1, int(slice_ctas))
    if _WGMMA_V3_CTAS_OVERRIDE > 0:
        return max(1, int(_WGMMA_V3_CTAS_OVERRIDE))
    if sliced:
        return max(1, int(_SYNC_SLICE_CTAS))
    return max(1, int(_WGMMA_V3_CUDA_CTAS))


def _compute_subpage_chunk_stride(score_stride: int, chunk_g: int) -> int:
    """Compute 16-byte-aligned (`float4`) chunk stride for `subpage_topk_cuda`."""
    if chunk_g not in (16, 64):
        raise ValueError(f"Unsupported chunk_g={chunk_g}; expected 16 or 64")
    if score_stride <= 0:
        return 0
    raw = (int(score_stride) + chunk_g - 1) // chunk_g
    return ((raw + 3) // 4) * 4


def _resolve_d16_cuda_ctas(sliced: bool, slice_ctas: Optional[int] = None) -> int:
    if slice_ctas is not None:
        return max(1, int(slice_ctas))
    if sliced:
        if _D16_P64_CTAS_OVERRIDE > 0:
            return max(1, int(_D16_P64_CTAS_OVERRIDE))
        return max(1, int(_SYNC_SLICE_CTAS))
    return max(1, int(_D16_CUDA_CTAS))


def _resolve_d32_cuda_ctas(sliced: bool, slice_ctas: Optional[int] = None) -> int:
    if slice_ctas is not None:
        return max(1, int(slice_ctas))
    if sliced:
        if _D32_P64_CTAS_OVERRIDE > 0:
            return max(1, int(_D32_P64_CTAS_OVERRIDE))
        return max(1, int(_SYNC_SLICE_CTAS))
    return max(1, int(_D32_CUDA_CTAS))


def _resolve_subpage_ctas(sliced: bool, slice_ctas: Optional[int] = None) -> int:
    if slice_ctas is not None:
        return max(1, int(slice_ctas))
    if _SUBPAGE_CTAS_OVERRIDE > 0:
        return max(1, int(_SUBPAGE_CTAS_OVERRIDE))
    if _D16_P64_CTAS_OVERRIDE > 0:
        return max(1, int(_D16_P64_CTAS_OVERRIDE))
    if sliced:
        return max(1, int(_SYNC_SLICE_CTAS))
    return max(1, int(_D16_CUDA_CTAS))


def _can_use_subpage_cuda(
    ik_is_fp8: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    k_budget: int,
    *,
    subpage_g: Optional[int] = None,
    page_size: int = 0,
) -> bool:
    cg = _SUBPAGE_G if subpage_g is None else int(subpage_g)
    if cg not in (16, 64):
        return False
    if page_size > 0 and int(page_size) != 64:
        return False
    k_val = int(k_budget)
    if k_val <= 0 or (k_val // cg) > 2048:
        return False
    return bool(
        ik_is_fp8
        and int(d_dim) == 16
        and int(g_local) == 1
        and int(k_groups) == 1
        and (not has_inkling)
        and int(act_mode) == 0
        and int(q_per_req) in (1, 4)
        and 1 <= int(r_heads) <= 32
    )


def _can_use_w7_c2f(
    d_dim: int,
    g_local: int,
    *,
    page_size: int = 0,
    ik_is_d32_int4: bool = False,
    ik_is_d128_int4: bool = False,
    use_dg_mqa: bool = False,
) -> bool:
    """True when Triton W7_BALANCED can emit G=16/64 `chunk_max` for lossless C2F TopK."""
    dd = int(d_dim)
    return (
        _USE_W7_BALANCED
        and (not ik_is_d32_int4)
        and (not ik_is_d128_int4)
        and (not use_dg_mqa)
        and int(page_size) == 64
        and int(g_local) == 1
        and dd > 0
        and (dd & (dd - 1)) == 0
    )


def _get_or_compute_w7_page_prefix(
    eff_rsl_i32: Tensor,
    tl_i32: Tensor,
    k_skip: int,
    precomputed_page_prefix: Optional[Tensor],
    precomputed_page_prefix_k: int,
) -> Tensor:
    """Return `[bs + 1]` int32 page-64 prefix sum for W7 compact_page_table building."""
    bs = int(tl_i32.shape[0])
    if (
        precomputed_page_prefix is not None
        and int(precomputed_page_prefix.shape[0]) >= (bs + 1)
        and int(precomputed_page_prefix_k) == int(k_skip)
    ):
        return precomputed_page_prefix[: bs + 1]
    active_m = (eff_rsl_i32 > 0) & (tl_i32 > int(k_skip))
    n_pages = torch.where(active_m, (tl_i32 + 63) // 64, 0)
    pp = torch.zeros((bs + 1,), dtype=torch.int32, device=tl_i32.device)
    pp[1:] = torch.cumsum(n_pages, dim=0, dtype=torch.int32)
    return pp


def _can_use_c2f_topk(
    ik_is_fp8: bool,
    d_dim: int,
    g_local: int,
    k_groups: int,
    has_inkling: bool,
    act_mode: int,
    q_per_req: int,
    r_heads: int,
    k_budget: int,
    *,
    c2f_enabled: Optional[bool] = None,
    c2f_g: Optional[int] = None,
    c2f_cand: Optional[int] = None,
    subpage_g: Optional[int] = None,
    page_size: int = 0,
    ik_is_d32_int4: bool = False,
    ik_is_d128_int4: bool = False,
    per_group_k: bool = False,
) -> bool:
    """Eligibility guard for lossless 2-stage C2F exact token TopK on CUDA (`d16`/`d32`/`d128_int4`) or Triton `W7_BALANCED` paths."""
    en = _C2F_TOPK if c2f_enabled is None else bool(c2f_enabled)
    if not en:
        return False
    sp_g = _SUBPAGE_G if subpage_g is None else int(subpage_g)
    if sp_g > 0:
        return False
    if int(page_size) != 64:
        return False
    cg = _C2F_G if c2f_g is None else int(c2f_g)
    if cg not in (16, 64):
        return False
    k_val = int(k_budget)
    cand = _C2F_CAND if c2f_cand is None else int(c2f_cand)
    if k_val <= 0 or cand < k_val:
        return False
    cand_chunks = (cand + cg - 1) // cg
    if cand_chunks <= 0 or cand_chunks > 3072:
        return False
    if ik_is_d128_int4:
        return bool(
            cg == 16
            and int(g_local) == 1
            and _can_use_d128_int4_had(
                ik_is_d128_int4,
                d_dim,
                g_local,
                k_groups,
                bool(per_group_k),
                has_inkling,
                act_mode,
                q_per_req,
                r_heads,
                page_size=int(page_size),
            )
        )
    if ik_is_d32_int4:
        return _can_use_d32_int4(
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling,
            act_mode,
            q_per_req,
            r_heads,
            page_size=int(page_size),
        )
    if cg == 16 and _can_use_wgmma_v3_d32_fp8(
        ik_is_fp8,
        ik_is_d32_int4,
        d_dim,
        g_local,
        k_groups,
        has_inkling,
        act_mode,
        q_per_req,
        r_heads,
        page_size=int(page_size),
    ):
        return True
    if cg == 16 and _can_use_wgmma_v3_d16_fp8(
        ik_is_fp8,
        ik_is_d32_int4,
        d_dim,
        g_local,
        k_groups,
        has_inkling,
        act_mode,
        q_per_req,
        r_heads,
        page_size=int(page_size),
    ):
        return True
    if _can_use_d16_cuda(
        ik_is_fp8,
        d_dim,
        g_local,
        k_groups,
        has_inkling,
        act_mode,
        q_per_req,
        r_heads,
        page_size=int(page_size),
    ):
        return True
    return _can_use_w7_c2f(
        d_dim,
        g_local,
        page_size=int(page_size),
        ik_is_d32_int4=ik_is_d32_int4,
        ik_is_d128_int4=ik_is_d128_int4,
        use_dg_mqa=bool(getattr(_STATE, "use_dg_mqa", False)),
    )


def _prep_d128_int4_inputs(
    iq: Tensor,
    iw: Tensor,
    req_pool_indices_i32: Tensor,
    eff_rsl_i32: Tensor,
    tl_i32: Tensor,
    req_to_token: Tensor,
    k_skip: int,
    q_per_req: int,
    score_stride: int,
    *,
    q_had_buf: Optional[Tensor] = None,
    precomputed_page_prefix: Optional[Tensor] = None,
    precomputed_page_prefix_k: int = 0,
    build_compact_pt: bool = True,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    """Transform `iq` via FWHT-128 into static FP16 buffer and prepare page_prefix + compact_page_table."""
    from sparseattn.decode.hopper_d128_int4_cuda import fwht128_transform_q

    n_tok = int(iq.shape[0])
    g_local = int(iq.shape[1])
    r_heads = int(iq.shape[2])
    bs = n_tok // int(q_per_req)
    dev = iq.device
    q_5d = iq.contiguous().view(bs, int(q_per_req), g_local, r_heads, 128)
    w_4d = (
        iw.contiguous() if iw.dtype == torch.float32 else iw.to(torch.float32).contiguous()
    ).view(bs, int(q_per_req), g_local, r_heads)
    need_q = bs * int(q_per_req) * g_local * r_heads * 128
    buf = q_had_buf if q_had_buf is not None else _STATE._d128_q_had_buf
    if (
        buf is not None
        and buf.numel() >= need_q
        and buf.dtype == torch.float16
        and buf.device == dev
    ):
        q_had = buf[:need_q].view(bs, int(q_per_req), g_local, r_heads, 128)
    else:
        q_had = torch.empty(
            (bs, int(q_per_req), g_local, r_heads, 128), dtype=torch.float16, device=dev
        )
    fwht128_transform_q(q_5d, out=q_had)
    pp = _get_or_compute_w7_page_prefix(
        eff_rsl_i32,
        tl_i32,
        int(k_skip),
        precomputed_page_prefix,
        int(precomputed_page_prefix_k),
    )
    cpt = None
    if build_compact_pt and int(getattr(_STATE, "page_size", 0)) == 64:
        cpt = _STATE.get_or_build_step_compact_page_table(
            req_pool_indices_i32,
            pp,
            req_to_token,
            (int(score_stride) + 63) // 64,
        )
    return q_had, w_4d, pp, cpt


def _prep_d16_qw_fp16_only(
    iq: Tensor,
    iw: Tensor,
    q_per_req: int,
    r_heads: int,
    *,
    q_mul: float = 1.0,
    q_h_buf: Optional[Tensor] = None,
    w_h_buf: Optional[Tensor] = None,
) -> Tuple[Tensor, Tensor, int]:
    """Convert IQ [N_TOK, 1, R, 16] bf16 + IW [N_TOK, 1, R] fp32 -> FP16 Q_H/W_H without rebuilding page_prefix."""
    if r_heads <= 0 or r_heads > 32:
        raise ValueError(f"Unsupported r_heads={r_heads} for CUDA D=16 scorer")
    r_pad = 8 if r_heads <= 8 else (16 if r_heads <= 16 else 32)
    iq_c = iq.contiguous()
    iw_c = iw.contiguous()
    n_tok = int(iq_c.shape[0])
    dev = iq_c.device
    need_q = n_tok * r_pad * 16
    need_w = n_tok * r_pad
    if (
        q_h_buf is not None
        and w_h_buf is not None
        and q_h_buf.numel() >= need_q
        and w_h_buf.numel() >= need_w
        and q_h_buf.device == dev
        and w_h_buf.device == dev
    ):
        q_h = q_h_buf[:need_q].view(n_tok, r_pad, 16)
        w_h = w_h_buf[:need_w].view(n_tok, r_pad)
    else:
        q_h = torch.empty((n_tok, r_pad, 16), dtype=torch.float16, device=dev)
        w_h = torch.empty((n_tok, r_pad), dtype=torch.float16, device=dev)
    if n_tok > 0:
        _sgl_prep_d16_qw_fp16_kernel[(n_tok,)](
            iq_c,
            iw_c,
            q_h,
            w_h,
            float(q_mul),
            R_ACT=int(r_heads),
            R_PAD=int(r_pad),
            num_warps=2 if r_pad <= 16 else 4,
        )
    return q_h, w_h, r_pad


def _prep_d16_cuda_inputs_cached(
    iq: Tensor,
    iw: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    k_eff: int,
    q_per_req: int,
    r_heads: int,
    *,
    q_mul: float = 1.0,
    q_h_buf: Optional[Tensor] = None,
    w_h_buf: Optional[Tensor] = None,
    precomputed_page_prefix: Optional[Tensor] = None,
    precomputed_page_prefix_k: int = 0,
) -> Tuple[Tensor, Tensor, Tensor, int]:
    """Prepare FP16 Q/W and 64-token page prefix for d16_p64_cuda, reusing once-per-step page_prefix when valid."""
    n_tok = int(iq.shape[0])
    bs = n_tok // q_per_req
    dev = iq.device
    if (
        precomputed_page_prefix is not None
        and precomputed_page_prefix.ndim == 1
        and int(precomputed_page_prefix.shape[0]) == (bs + 1)
        and precomputed_page_prefix.dtype == torch.int32
        and precomputed_page_prefix.is_contiguous()
        and precomputed_page_prefix.device == dev
        and (precomputed_page_prefix_k <= 0 or int(precomputed_page_prefix_k) == int(k_eff))
    ):
        q_h, w_h, r_pad = _prep_d16_qw_fp16_only(
            iq,
            iw,
            q_per_req,
            r_heads,
            q_mul=q_mul,
            q_h_buf=q_h_buf,
            w_h_buf=w_h_buf,
        )
        return q_h, w_h, precomputed_page_prefix, r_pad
    from sparseattn.decode.d16_p64_cuda import prep_d16_cuda_inputs

    return prep_d16_cuda_inputs(
        iq,
        iw,
        _as_i32_contig(raw_seq_lens),
        _as_i32_contig(total_lens),
        int(k_eff),
        q_per_req,
        r_heads,
        q_mul=q_mul,
    )


def _prep_d32_cuda_inputs_cached(
    iq: Tensor,
    iw: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    k_eff: int,
    q_per_req: int,
    r_heads: int,
    *,
    q_mul: float = 1.0,
    q_h_buf: Optional[Tensor] = None,
    w_f32_buf: Optional[Tensor] = None,
    precomputed_page_prefix: Optional[Tensor] = None,
    precomputed_page_prefix_k: int = 0,
) -> Tuple[Tensor, Tensor, Tensor, int]:
    """Prepare FP16 Q_H, FP32 W_F32, and 64-token page prefix for d32_p64_cuda, reusing static buffers & page_prefix."""
    from sparseattn.decode.d32_p64_cuda import (
        get_d32_cuda_lib,
        prep_d32_cuda_inputs,
        resolve_d32_r_pad,
    )

    n_tok = int(iq.shape[0])
    bs = n_tok // int(q_per_req)
    dev = iq.device
    has_cached_pp = bool(
        precomputed_page_prefix is not None
        and precomputed_page_prefix.ndim == 1
        and int(precomputed_page_prefix.shape[0]) == (bs + 1)
        and precomputed_page_prefix.dtype == torch.int32
        and precomputed_page_prefix.is_contiguous()
        and precomputed_page_prefix.device == dev
        and (precomputed_page_prefix_k <= 0 or int(precomputed_page_prefix_k) == int(k_eff))
    )
    if has_cached_pp:
        r_pad = resolve_d32_r_pad(int(r_heads))
        need_q = n_tok * r_pad * 32
        need_w = n_tok * r_pad
        if (
            q_h_buf is not None
            and w_f32_buf is not None
            and q_h_buf.numel() >= need_q
            and w_f32_buf.numel() >= need_w
            and q_h_buf.device == dev
            and w_f32_buf.device == dev
        ):
            q_h = q_h_buf[:need_q].view(n_tok, r_pad, 32)
            w_f32 = w_f32_buf[:need_w].view(n_tok, r_pad)
        else:
            q_h = torch.empty((n_tok, r_pad, 32), dtype=torch.float16, device=dev)
            w_f32 = torch.empty((n_tok, r_pad), dtype=torch.float32, device=dev)
        if bs > 0:
            lib = get_d32_cuda_lib()
            stream = torch.cuda.current_stream(dev).cuda_stream
            rc = lib.d32_prep_qw_and_prefix(
                iq.contiguous().data_ptr(),
                iw.contiguous().data_ptr(),
                q_h.data_ptr(),
                w_f32.data_ptr(),
                0,
                _as_i32_contig(total_lens).data_ptr(),
                0,  # skip build_d32_page_prefix_kernel; reuse precomputed_page_prefix
                int(bs),
                int(q_per_req),
                int(r_heads),
                int(r_pad),
                int(k_eff),
                float(q_mul),
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"d32_prep_qw_and_prefix (cached pp) failed with cudaError={rc}")
        return q_h, w_f32, precomputed_page_prefix, r_pad

    return prep_d32_cuda_inputs(
        iq,
        iw,
        _as_i32_contig(raw_seq_lens),
        _as_i32_contig(total_lens),
        int(bs),
        int(q_per_req),
        int(r_heads),
        int(k_eff),
        q_mul=float(q_mul),
    )


def _prep_subpage_inputs(
    iq: Tensor,
    iw: Tensor,
    raw_seq_lens: Optional[Tensor],
    total_lens: Tensor,
    k_eff: int,
    q_per_req: int,
    r_heads: int,
    *,
    q_mul: float = 1.0,
    q_h_buf: Optional[Tensor] = None,
    w_h_buf: Optional[Tensor] = None,
    page_prefix_buf: Optional[Tensor] = None,
    precomputed_page_prefix: Optional[Tensor] = None,
    precomputed_page_prefix_k: int = 0,
) -> Tuple[Tensor, Tensor, Tensor, int]:
    """Prepare FP16 Q/W and ragged 64-token page prefix using static buffers & once-per-step cache when available."""
    n_tok = int(iq.shape[0])
    bs = n_tok // q_per_req
    dev = iq.device
    if (
        precomputed_page_prefix is not None
        and precomputed_page_prefix.ndim == 1
        and int(precomputed_page_prefix.shape[0]) == (bs + 1)
        and precomputed_page_prefix.dtype == torch.int32
        and precomputed_page_prefix.is_contiguous()
        and precomputed_page_prefix.device == dev
        and (precomputed_page_prefix_k <= 0 or int(precomputed_page_prefix_k) == int(k_eff))
    ):
        q_h, w_h, r_pad = _prep_d16_qw_fp16_only(
            iq,
            iw,
            q_per_req,
            r_heads,
            q_mul=q_mul,
            q_h_buf=q_h_buf,
            w_h_buf=w_h_buf,
        )
        return q_h, w_h, precomputed_page_prefix, r_pad

    from sparseattn.decode.subpage_topk_cuda import (
        get_subpage_topk_cuda_lib,
        prep_subpage_cuda_inputs,
        resolve_d16_r_pad,
    )

    r_pad = resolve_d16_r_pad(r_heads)
    if r_pad <= 0:
        raise ValueError(f"Unsupported r_heads={r_heads} for CUDA D=16 subpage scorer")
    raw_i32 = (
        raw_seq_lens
        if (raw_seq_lens is None or raw_seq_lens.dtype == torch.int32)
        else raw_seq_lens.to(torch.int32)
    )
    tot_i32 = total_lens if total_lens.dtype == torch.int32 else total_lens.to(torch.int32)
    need_q = n_tok * r_pad * 16
    need_w = n_tok * r_pad
    if (
        q_h_buf is not None
        and w_h_buf is not None
        and page_prefix_buf is not None
        and q_h_buf.numel() >= need_q
        and w_h_buf.numel() >= need_w
        and page_prefix_buf.numel() >= (bs + 1)
        and q_h_buf.device == dev
        and w_h_buf.device == dev
        and page_prefix_buf.device == dev
    ):
        q_h = q_h_buf[:need_q].view(n_tok, r_pad, 16)
        w_h = w_h_buf[:need_w].view(n_tok, r_pad)
        page_prefix = page_prefix_buf[: bs + 1]
        lib = get_subpage_topk_cuda_lib()
        stream = torch.cuda.current_stream(dev).cuda_stream
        rc = lib.subpage_prep_qw_and_prefix(
            iq.data_ptr(),
            iw.data_ptr(),
            q_h.data_ptr(),
            w_h.data_ptr(),
            raw_i32.data_ptr() if raw_i32 is not None else 0,
            tot_i32.data_ptr(),
            page_prefix.data_ptr(),
            bs,
            q_per_req,
            r_heads,
            r_pad,
            int(k_eff),
            float(q_mul),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"subpage_prep_qw_and_prefix failed with cudaError={rc}")
        return q_h, w_h, page_prefix, r_pad
    return prep_subpage_cuda_inputs(
        iq,
        iw,
        raw_i32,
        tot_i32,
        int(k_eff),
        q_per_req,
        r_heads,
        q_mul=q_mul,
    )


def _build_sync_schedule_for_layer(
    sync_mode: str,
    layer_id: int,
    pred_layer_offset: int,
    attn_layers: Tuple[int, ...],
    leader_mod: object,
) -> Dict[Tuple[int, str], Tuple[object, str, int, int]]:
    """Build `(layer_id, hook_point) -> (leader_mod, action, slice_id, num_w7)` schedule entries."""
    out: Dict[Tuple[int, str], Tuple[object, str, int, int]] = {}
    if pred_layer_offset <= 0:
        return out
    start_l = max(0, int(layer_id) - int(pred_layer_offset))
    if layer_id <= start_l:
        return out
    mode = str(sync_mode).strip().lower() or "ar"
    attn_set = set(attn_layers)
    if mode in ("gdn_ar", "post_gdn"):
        num_w7 = layer_id - start_l - 1
        if start_l == 0 or start_l not in attn_set:
            out[(start_l, "post_in_proj")] = (leader_mod, "prep", 0, num_w7)
        else:
            out[(start_l, "pre_gqa")] = (leader_mod, "prep", 0, num_w7)
        for s_idx, mid_l in enumerate(range(start_l + 1, layer_id)):
            out[(mid_l, "post_in_proj")] = (leader_mod, "w7", s_idx, num_w7)
        out[(layer_id, "prepare_attn")] = (leader_mod, "topk", 0, num_w7)
    elif mode == "s1_ar":
        prep_stage = "pre_gqa" if start_l in attn_set else "post_in_proj"
        out[(start_l, prep_stage)] = (leader_mod, "prep", 0, 1)
        out[(start_l, "prepare_mlp")] = (leader_mod, "w7", 0, 1)
        out[(layer_id, "prepare_attn")] = (leader_mod, "topk", 0, 1)
    elif mode == "s2_ar":
        num_w7 = 2 * (layer_id - start_l - 1) + 1
        prep_stage = "pre_gqa" if start_l in attn_set else "post_in_proj"
        out[(start_l, prep_stage)] = (leader_mod, "prep", 0, num_w7)
        out[(start_l, "prepare_mlp")] = (leader_mod, "w7", 0, num_w7)
        s_idx = 1
        for mid_l in range(start_l + 1, layer_id):
            out[(mid_l, "prepare_attn")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
            out[(mid_l, "prepare_mlp")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
        out[(layer_id, "prepare_attn")] = (leader_mod, "topk", 0, num_w7)
    elif mode in ("s3_ar", "ar6"):
        # 6-AR GDN-only schedule (shift=3 -> prep at GDN (L-3, post_in_proj), 5 score slices across
        # (L-3, prepare_mlp), (L-2, prepare_attn/mlp), (L-1, prepare_attn/mlp), topk at (L, prepare_attn)).
        # When shift=4 lands on Full-Attn L-4 (`start_l in attn_set`), prep runs at (L-4, pre_gqa)
        # and skips (L-4, prepare_mlp) so Full-Attn L-4's `o_proj` AR stays 100% free for deferred K-scatter.
        if start_l in attn_set:
            num_w7 = 2 * (layer_id - start_l - 1)
            out[(start_l, "pre_gqa")] = (leader_mod, "prep", 0, num_w7)
            s_idx = 0
        else:
            num_w7 = 2 * (layer_id - start_l - 1) + 1
            out[(start_l, "post_in_proj")] = (leader_mod, "prep", 0, num_w7)
            out[(start_l, "prepare_mlp")] = (leader_mod, "w7", 0, num_w7)
            s_idx = 1
        for mid_l in range(start_l + 1, layer_id):
            out[(mid_l, "prepare_attn")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
            out[(mid_l, "prepare_mlp")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
        out[(layer_id, "prepare_attn")] = (leader_mod, "topk", 0, num_w7)
    elif mode == "s3_ar_early_topk":
        # Early-TopK 6-AR schedule (shift=3 -> prep at GDN (L-3, post_in_proj), 4 score slices across
        # (L-3, prepare_mlp), (L-2, prepare_attn/mlp), (L-1, prepare_attn), then TopK launched ONE FULL
        # AR WINDOW EARLIER at (L-1, prepare_mlp) so TopK overlaps across (L-1 MLP AR + L-1 MLP + L Attn AR)!).
        if start_l in attn_set:
            num_w7 = max(1, 2 * (layer_id - start_l - 1) - 1)
            out[(start_l, "pre_gqa")] = (leader_mod, "prep", 0, num_w7)
            s_idx = 0
        else:
            num_w7 = max(1, 2 * (layer_id - start_l - 1))
            out[(start_l, "post_in_proj")] = (leader_mod, "prep", 0, num_w7)
            out[(start_l, "prepare_mlp")] = (leader_mod, "w7", 0, num_w7)
            s_idx = 1
        placed_topk = False
        for mid_l in range(start_l + 1, layer_id):
            out[(mid_l, "prepare_attn")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
            if mid_l == layer_id - 1:
                out[(mid_l, "prepare_mlp")] = (leader_mod, "topk", 0, num_w7)
                placed_topk = True
            else:
                out[(mid_l, "prepare_mlp")] = (leader_mod, "w7", s_idx, num_w7)
                s_idx += 1
        if not placed_topk:
            out[(layer_id, "prepare_attn")] = (leader_mod, "topk", 0, num_w7)
    elif mode == "ar7":
        if start_l == 0:
            num_w7 = 2 * (layer_id - start_l - 1)
            out[(0, "prepare_mlp")] = (leader_mod, "prep", 0, num_w7)
            s_idx = 0
        else:
            num_w7 = 2 * (layer_id - start_l - 1) + 1
            prep_stage = "pre_gqa" if start_l in attn_set else "post_in_proj"
            out[(start_l, prep_stage)] = (leader_mod, "prep", 0, num_w7)
            out[(start_l, "prepare_mlp")] = (leader_mod, "w7", 0, num_w7)
            s_idx = 1
        for mid_l in range(start_l + 1, layer_id):
            out[(mid_l, "prepare_attn")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
            out[(mid_l, "prepare_mlp")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
        out[(layer_id, "prepare_attn")] = (leader_mod, "topk", 0, num_w7)
    else:
        num_w7 = 2 * (layer_id - start_l - 1)
        out[(start_l, "prepare_mlp")] = (leader_mod, "prep", 0, num_w7)
        s_idx = 0
        for mid_l in range(start_l + 1, layer_id):
            out[(mid_l, "prepare_attn")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
            out[(mid_l, "prepare_mlp")] = (leader_mod, "w7", s_idx, num_w7)
            s_idx += 1
        out[(layer_id, "prepare_attn")] = (leader_mod, "topk", 0, num_w7)
    w7_slices = sum(1 for _, act, _, _ in out.values() if act == "w7")
    declared_w7 = [int(nw7) for _, _, _, nw7 in out.values()]
    if not declared_w7 or min(declared_w7) < 1 or w7_slices < 1 or w7_slices != declared_w7[0]:
        raise ValueError(
            f"[sglang_qwen38_sparse] Invalid sync schedule for mode={mode!r}, layer_id={layer_id}, "
            f"pred_layer_offset={pred_layer_offset} (start_l={start_l}): num_w7={declared_w7}, "
            f"scheduled_w7_slices={w7_slices}; need >= 1 scoring slice (use sync_mode='s1_ar' or pred_layer_offset>=2)."
        )
    return out


def _record_stream_recursive(obj: object, stream: object) -> None:
    """Recursively invoke `.record_stream(stream)` on all leaf tensors in nested tuples/lists/dicts."""
    if isinstance(obj, torch.Tensor):
        obj.record_stream(stream)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            _record_stream_recursive(item, stream)
    elif isinstance(obj, dict):
        for item in obj.values():
            _record_stream_recursive(item, stream)


def _zero_valid_req_slots(
    valid_len_buf: Optional[torch.Tensor], req_pool_indices: Optional[torch.Tensor], bs: int
) -> None:
    """Zero `valid_len_buf[r]` only for in-bounds `0 <= r < cap_r`, never clobbering slot 0 on `-1` sentinels."""
    if valid_len_buf is None or req_pool_indices is None:
        return
    cap_r = int(valid_len_buf.shape[0])
    if cap_r <= 0 or bs <= 0:
        return
    r = req_pool_indices[:bs].long()
    if r.numel() == 0:
        return
    in_bounds = (r >= 0) & (r < cap_r)
    if r.is_cuda:
        safe_r = r.clamp(0, cap_r - 1)
        prev = valid_len_buf.index_select(0, safe_r)
        upd = torch.where(in_bounds, torch.zeros_like(prev), prev)
        valid_len_buf.scatter_reduce_(0, safe_r, upd, reduce="amin", include_self=True)
        return
    valid_r = r[in_bounds]
    if valid_r.numel() > 0:
        valid_len_buf.index_fill_(0, valid_r, 0)


_BREAKABLE_CG_IMPORT_TRIED: bool = False


def _is_in_breakable_cuda_graph() -> bool:
    """Return True iff SGLang's breakable Prefill CUDA-Graph mode is active."""
    global _BREAKABLE_CG_IMPORT_TRIED
    mod = sys.modules.get("sglang.srt.model_executor.runner_utils.capture_mode")
    if mod is None and not _BREAKABLE_CG_IMPORT_TRIED:
        _BREAKABLE_CG_IMPORT_TRIED = True
        try:
            mod = importlib.import_module(
                "sglang.srt.model_executor.runner_utils.capture_mode"
            )
        except Exception:
            mod = None
    if mod is None:
        return False
    fn = getattr(mod, "is_in_breakable_cuda_graph", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:
        return False


def _reset_extend_req_state(
    req_pool_indices: Optional[torch.Tensor],
    bs: int,
    *,
    slot_id: Optional[int] = None,
    reset_last_pair: bool = True,
) -> None:
    """Reset per-request induction cursor and MTP last-pair validity slots for EXTEND."""
    if req_pool_indices is None or int(bs) <= 0:
        return
    if _INDUCTION_CURSOR and _STATE._induction_cursor is not None:
        _STATE._induction_cursor.reset_req_slots(
            req_pool_indices,
            int(bs),
            slot_id=slot_id,
        )
    if (
        reset_last_pair
        and _SHARE_MTP_LAST_PAIR
        and _STATE.req_last_pair_valid_len is not None
    ):
        _zero_valid_req_slots(
            _STATE.req_last_pair_valid_len,
            req_pool_indices,
            int(bs),
        )


def _extract_max_running_requests_from_mr(mr: object) -> int:
    """Best-effort extraction of `max_running_requests` / `cuda_graph_max_bs` from a ModelRunner."""
    if mr is None:
        return 0
    best = 0
    for attr in ("max_running_requests", "cuda_graph_max_bs"):
        val = getattr(mr, attr, None)
        if isinstance(val, int) and val > best:
            best = val
    sargs = getattr(mr, "server_args", None)
    if sargs is not None:
        for attr in ("max_running_requests", "cuda_graph_max_bs"):
            val = getattr(sargs, attr, None)
            if isinstance(val, int) and val > best:
                best = val
    return best


def _record_max_running_requests_hint(mr: object) -> int:
    """Cache the largest observed `max_running_requests` / `cuda_graph_max_bs` on `_STATE`."""
    hint = _extract_max_running_requests_from_mr(mr)
    if hint > int(getattr(_STATE, "max_running_requests_hint", 0) or 0):
        _STATE.max_running_requests_hint = hint
    return hint


def _resolve_init_bs_cap(
    bs: int,
    fa_be: object = None,
    be: object = None,
    forward_batch: object = None,
    *,
    max_reqs_fb: int = 0,
    min_bs_cap: Optional[int] = None,
) -> int:
    """Compute initial static-pool `bs_cap` so prefill-before-decode PCG never freezes `bs_cap` below `max_running_requests`."""
    if min_bs_cap is None:
        min_bs_cap = int(os.environ.get("QWEN38_SPARSE_BS_CAP", "128"))
    best = max(
        int(min_bs_cap),
        int(bs or 0),
        int(getattr(fa_be, "max_bs", 0) or 0),
        int(getattr(be, "max_bs", 0) or 0),
        int(getattr(fa_be, "max_running_requests", 0) or 0),
        int(getattr(be, "max_running_requests", 0) or 0),
        int(max_reqs_fb or 0),
        int(getattr(_STATE, "max_running_requests_hint", 0) or 0),
    )
    for holder in (fa_be, be, forward_batch):
        if holder is None:
            continue
        mr = getattr(holder, "model_runner", None)
        if mr is not None:
            best = max(best, _record_max_running_requests_hint(mr))
    return best


def _has_early_topk_for_layer(
    sync_schedule: Dict[Tuple[int, str], tuple],
    layer_id: int,
) -> bool:
    """Return True iff `layer_id`'s `topk` is scheduled early at `(layer_id - 1, 'prepare_mlp')` (`s3_ar_early_topk`)."""
    lid = int(layer_id)
    if lid <= 0:
        return False
    prev_mlp = sync_schedule.get((lid - 1, "prepare_mlp"))
    if prev_mlp is None or len(prev_mlp) < 2 or prev_mlp[1] != "topk":
        return False
    return getattr(prev_mlp[0], "layer_id", lid) == lid


def _can_defer_k_scatter_for_layer(
    *,
    defer_enabled: bool,
    sync_only_slice: bool,
    pred_layer_offset: int,
    pred_needs_exact_ik: bool,
    n_tok: int,
    idx_stream: Optional[object],
    layer_id: int,
    sync_schedule: Dict[Tuple[int, str], tuple],
    deferred_hook_installed: bool,
) -> bool:
    """Return True iff Layer `L`'s exact K-only scatter can be safely deferred to `(L, prepare_mlp)` (`o_proj` AR).

    Safety invariants:
    - Opt-in only (`SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR=1`).
    - Strictly requires `shift >= 1` (`pred_layer_offset > 0` and `pred_needs_exact_ik`), so Layer `L`'s own
      step-`t` scoring already finished before Layer `L` began; `shift=0` MUST fall back to immediate scatter.
    - Requires sync-sliced mode with `_patched_attn_sync_forward` installed (`deferred_hook_installed`) and
      either `(layer_id, "prepare_attn")` present OR `(layer_id - 1, "prepare_mlp")` scheduled as `topk` for
      `layer_id` (`s3_ar_early_topk`), matching `_patched_attn_sync_forward`'s non-early-exit guard.
    - Requires `(layer_id, "prepare_mlp")` NOT already occupied in `sync_schedule` (zero collision with
      `w7`/`prep` slices; guaranteed free for `s1_ar`, `s2_ar`, `s3_ar`, `s3_ar_early_topk`, and `ar7` with `stride >= 2`).
    """
    if not (
        defer_enabled
        and sync_only_slice
        and int(pred_layer_offset) > 0
        and pred_needs_exact_ik
        and int(n_tok) > 0
        and idx_stream is not None
        and deferred_hook_installed
        and int(layer_id) >= 0
    ):
        return False
    lid = int(layer_id)
    if (lid, "prepare_attn") not in sync_schedule and not _has_early_topk_for_layer(sync_schedule, lid):
        return False
    if (lid, "prepare_mlp") in sync_schedule:
        return False
    return True


def _dispatch_deferred_k_scatter(
    deferred_k: tuple,
    ev_ar: object,
    idx_stream: Optional[torch.cuda.Stream],
    state: "_SglangSparseRuntimeState",
) -> Optional[object]:
    """Dispatch deferred exact K-only indexer scatter on `idx_stream` inside Full-Attn `o_proj` AR window."""
    mod, hs_snap, wk_view, pid, out_cache_loc, positions = deferred_k
    ik_scale = state.ik_scale_pools.get(pid)
    k_int4_sc = float(getattr(mod, "_idx_k_int4_scale", 0.0) or state.get_d32_int4_scale(pid))
    if idx_stream is None:
        run_k_only_indexer_scatter(
            hs_snap,
            wk_view,
            mod._idx_k_norm_w,
            mod._idx_k_norm_b,
            out_cache_loc,
            state.ik_pools[pid],
            k_groups=mod._sparse_k_groups,
            k_rms_norm=mod._sparse_k_rms_norm,
            positions=positions,
            rope_cos=state._rope_cos_cache,
            rope_sin=state._rope_sin_cache,
            rope_dim=mod._sparse_rope_dim,
            ik_scale_pool=ik_scale,
            k_int4_scale=k_int4_sc,
        )
        return None
    if ev_ar is not None:
        idx_stream.wait_event(ev_ar)
    hs_snap.record_stream(idx_stream)
    with torch.cuda.stream(idx_stream):
        run_k_only_indexer_scatter(
            hs_snap,
            wk_view,
            mod._idx_k_norm_w,
            mod._idx_k_norm_b,
            out_cache_loc,
            state.ik_pools[pid],
            k_groups=mod._sparse_k_groups,
            k_rms_norm=mod._sparse_k_rms_norm,
            positions=positions,
            rope_cos=state._rope_cos_cache,
            rope_sin=state._rope_sin_cache,
            rope_dim=mod._sparse_rope_dim,
            ik_scale_pool=ik_scale,
            k_int4_scale=k_int4_sc,
        )
        k_done_ev = torch.cuda.Event()
        k_done_ev.record(idx_stream)
    state.pending_deferred_k_scatter_ev = k_done_ev
    return k_done_ev


def _join_pending_deferred_k_scatter(state: "_SglangSparseRuntimeState") -> bool:
    """Join any pending deferred K-scatter event onto `current_stream` before CUDA Graph capture ends."""
    ev = state.pending_deferred_k_scatter_ev
    if ev is None:
        return False
    state.pending_deferred_k_scatter_ev = None
    torch.cuda.current_stream().wait_event(ev)
    return True


def _prequant_w7_q_fp8(iq: Tensor, iw: Tensor, act_mode: int) -> tuple[Tensor, Tensor, int]:
    """Quantize & transpose IQ [N, G, R, D] + IW [N, G, R] for _w7_inkling_score_qloop_fp8_kernel."""
    n_tok, g_local, r_heads, d_dim = iq.shape
    r_pad = max(16, triton.next_power_of_2(r_heads))
    q_fp8_t = torch.empty((n_tok, g_local, d_dim, r_pad), dtype=torch.float8_e4m3fn, device=iq.device)
    scw = torch.empty((n_tok, g_local, r_pad), dtype=torch.float32, device=iq.device)
    _w7_prequant_q_fp8_kernel[(n_tok * g_local,)](
        iq,
        iw,
        q_fp8_t,
        scw,
        R_HEADS=r_heads,
        R_PAD=r_pad,
        D=d_dim,
        FOLD_LOG2E=(act_mode == 4),
        num_warps=4,
    )
    return q_fp8_t, scw, r_pad
_USE_SR3_FAST_OUT = os.environ.get("SGLANG_SPARSE_SR3_FAST_OUT", "0").strip() == "1"
_SR3_PDL_INT = int(os.environ.get("SGLANG_SPARSE_SR3_PDL", "0").strip() == "1")
_SR3_NC8_MAX_BS = int(os.environ.get("SGLANG_SPARSE_SR3_NC8_MAX_BS", "20") or "20")
_INTRA_LAYER_OVERLAP = os.environ.get("SGLANG_SPARSE_INTRA_OVERLAP", "0").strip() == "1"
_PREDICTIVE_SHIFT = os.environ.get("SGLANG_SPARSE_PREDICTIVE_SHIFT", "0").strip()
_VALID_PRED_SHIFTS = {"0.5", "1", "1.0", "1.5", "2", "2.0", "2.5", "3", "3.0", "3.5", "4", "4.0"}
_PRED_SHIFT_VAL = float(_PREDICTIVE_SHIFT) if _PREDICTIVE_SHIFT in _VALID_PRED_SHIFTS else 0.0
_PRED_LAYER_OFFSET = int(math.ceil(_PRED_SHIFT_VAL)) if _PRED_SHIFT_VAL > 0.0 else 0
_PRED_LAUNCH_PRE_GDN = bool(_PRED_SHIFT_VAL > 0.0 and abs(_PRED_SHIFT_VAL - round(_PRED_SHIFT_VAL)) < 1e-6)
_PRED_SYNC_CLONE = os.environ.get(
    "SGLANG_SPARSE_PRED_SYNC_CLONE",
    "1" if _PRED_SHIFT_VAL >= 1.0 else "0",
).strip() == "1"
_PREFILL_K_OVERLAP = os.environ.get("SGLANG_SPARSE_PREFILL_K_OVERLAP", "0").strip() == "1"
_IDX_WALL_ALIGN = int(os.environ.get("SGLANG_SPARSE_IDX_WALL_ALIGN", "16") or "0")
_USE_IDX_QONLY = os.environ.get("SGLANG_SPARSE_IDX_QONLY", "1").strip() != "0"
_OVERLAP_K_SCATTER = os.environ.get("SGLANG_SPARSE_OVERLAP_K_SCATTER", "1").strip() != "0"
_PRE_WAIT_K_SCATTER = os.environ.get("SGLANG_SPARSE_PRE_WAIT_K_SCATTER", "0").strip() == "1"
_DEFER_K_SCATTER_TO_OPROJ_AR = (
    os.environ.get("SGLANG_SPARSE_DEFER_K_SCATTER_TO_OPROJ_AR", "0").strip() == "1"
)
_SHARE_MTP_LAST_PAIR = os.environ.get("SGLANG_SPARSE_MTP_SHARE_LAST_PAIR", "0").strip() == "1"
_SHARE_MTP_EXTEND = os.environ.get("SGLANG_SPARSE_MTP_EXTEND_SHARE", "0").strip() == "1"
_SPARSE_PREFILL_ENABLED = os.environ.get("SGLANG_SPARSE_PREFILL", "0").strip() == "1"
_SPARSE_PREFILL_MIN_LEN = int(os.environ.get("SGLANG_SPARSE_PREFILL_MIN_LEN", "0"))
_SPARSE_PREFILL_Q_BLOCK = int(os.environ.get("SGLANG_SPARSE_PREFILL_Q_BLOCK", "32"))
_SPARSE_PREFILL_P32 = os.environ.get("SGLANG_SPARSE_PREFILL_P32", "0").strip() == "1"
if (
    _SPARSE_PREFILL_P32
    and _PRED_SHIFT_VAL > 0.0
    and os.environ.get("SGLANG_SPARSE_PREFILL_P32_ALLOW_PRED_MISMATCH", "0").strip() != "1"
):
    print(
        f"[sglang_qwen38_sparse] WARNING: Disabling SGLANG_SPARSE_PREFILL_P32 because "
        f"SGLANG_SPARSE_PREDICTIVE_SHIFT={_PRED_SHIFT_VAL:.1f} > 0 (Page-32 prefill projects Q from layer L "
        f"which mismatches L-{_PRED_SHIFT_VAL:.1f} weights; set SGLANG_SPARSE_PREFILL_P32_ALLOW_PRED_MISMATCH=1 to override).",
        flush=True,
    )
    _SPARSE_PREFILL_P32 = False
_SPARSE_PREFILL_P32_K = int(os.environ.get("SGLANG_SPARSE_PREFILL_P32_K", "4096") or "4096")
_SPARSE_PREFILL_P32_MODE = os.environ.get("SGLANG_SPARSE_PREFILL_P32_MODE", "stridedq4").strip() or "stridedq4"
_SPARSE_PREFILL_P32_DENSE_LAYERS = int(os.environ.get("SGLANG_SPARSE_PREFILL_P32_DENSE_LAYERS", "1") or "1")
_SPARSE_PREFILL_P32_MIN_LEN = int(os.environ.get("SGLANG_SPARSE_PREFILL_P32_MIN_LEN", "8192") or "8192")
_SPARSE_PREFILL_P32_Q_BLOCK = int(os.environ.get("SGLANG_SPARSE_PREFILL_P32_Q_BLOCK", "64") or "64")


_DG_MOD = None


def _get_dg_mod_and_sms(dev: torch.device):
    global _DG_MOD
    if _DG_MOD is None:
        import deep_gemm as _dg
        import sgl_kernel  # noqa: F401 - registers torch.ops.sgl_kernel.fast_topk

        _DG_MOD = _dg
    sms = _DG_MOD.get_num_sms()
    if _DG_MQA_SMS > 0 and sms != _DG_MQA_SMS:
        raise ValueError(f"DG metadata must use DeepGEMM's configured SM count {sms}, got {_DG_MQA_SMS}")
    return _DG_MOD, sms


def _run_dg_mqa_score_and_select(
    iq: Tensor,                 # [BS * Q_PER_REQ, 1, R, D] bf16 contiguous
    iw: Tensor,                 # [BS * Q_PER_REQ, 1, R] fp32 contiguous
    ik_pool_packed: Tensor,     # [NUM_PAGES, 64, 1, D + 4] uint8 contiguous
    req_pool_indices: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    req_to_token: Tensor,
    scores_buf: Tensor,
    sel_pos_buf: Tensor,
    sel_packed_out: Tensor,
    *,
    q_per_req: int,
    score_stride: int,
    k_budget: int,
    sink_tokens: int,
    local_window: int,
    fast_selector: object,
    precomputed_active_pos: Optional[Tensor] = None,
    req_last_pair_packed: Optional[Tensor] = None,
    req_last_pair_valid_len: Optional[Tensor] = None,
    cursor_state: Optional[InductionCursorState] = None,
    cursor_slot_id: int = 0,
) -> Tensor:
    bs = int(total_lens.shape[0])
    r_heads = int(iq.shape[2])
    d_dim = int(iq.shape[3])
    k_eff = int(k_budget)
    if q_per_req * r_heads > 128:
        raise ValueError(f"Unsupported DG_MQA shape: q={q_per_req}, R={r_heads}")
    # SM90 accepts 32/64 heads and next_n=1/2. Keep each query's head sum
    # separate. Two next_n=2 work items share the same K pages for q=4.
    r_dg = 32 if r_heads <= 32 else 64
    head_splits = triton.cdiv(r_heads, r_dg)  # preserves the legacy wide-R decode path
    score_rows = q_per_req * head_splits
    next_n = 2 if score_rows % 2 == 0 else 1
    groups_per_req = score_rows // next_n
    dg_bs = bs * groups_per_req

    dev = iq.device
    dg_mod, sm_count = _get_dg_mod_and_sms(dev)
    max_blks = (score_stride + 63) // 64

    need_q = bs * score_rows * r_dg * d_dim
    need_w = bs * score_rows * r_dg
    need_bt = dg_bs * max_blks
    if (
        _STATE._dg_q_fp8_buf is not None
        and _STATE._dg_q_fp8_buf.numel() >= need_q
        and _STATE._dg_w_eff_buf.numel() >= need_w
        and _STATE._dg_bt_buf.numel() >= need_bt
        and _STATE._dg_cl2_buf.numel() >= bs * score_rows
        and _STATE._dg_q_fp8_buf.device == dev
    ):
        q_fp8_2d = _STATE._dg_q_fp8_buf[:need_q].view(bs * score_rows, r_dg, d_dim)
        w_eff = _STATE._dg_w_eff_buf[:need_w].view(bs * score_rows, r_dg)
        bt = _STATE._dg_bt_buf[:need_bt].view(dg_bs, max_blks)
        cl2 = _STATE._dg_cl2_buf[: bs * score_rows].view(dg_bs, next_n)
    else:
        q_fp8_2d = torch.empty((bs * score_rows, r_dg, d_dim), dtype=torch.float8_e4m3fn, device=dev)
        w_eff = torch.empty((bs * score_rows, r_dg), dtype=torch.float32, device=dev)
        bt = torch.zeros((dg_bs, max_blks), dtype=torch.int32, device=dev)
        cl2 = torch.ones((dg_bs, next_n), dtype=torch.int32, device=dev)

    _dg_mqa_prequant_q_kernel[(bs * score_rows,)](
        iq,
        iw,
        q_fp8_2d,
        w_eff,
        R_HEADS=r_heads,
        HEAD_SPLITS=head_splits,
        R_DG=r_dg,
        D=d_dim,
        num_warps=4,
    )

    k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
    _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
    cache_key = (
        int(precomputed_active_pos.data_ptr()) if precomputed_active_pos is not None else 0,
        int(total_lens.data_ptr()),
        bs,
        score_rows,
        sm_count,
        score_stride,
        _dense_above,
    )
    cached = _STATE._step_dg_cache
    if precomputed_active_pos is not None and cached is not None and cached[0] == cache_key:
        bt, cl2, sm_meta = cached[1], cached[2], cached[3]
    else:
        _dg_mqa_build_bt_cl_kernel[(triton.cdiv(max_blks, 256), dg_bs)](
            req_pool_indices,
            raw_seq_lens,
            total_lens,
            req_to_token,
            bt,
            cl2,
            req_to_token.stride(0),
            max_blks,
            k_skip,
            GROUPS_PER_REQ=groups_per_req,
            NEXT_N=next_n,
            BLOCK_B=256,
            DENSE_ABOVE_LEN=_dense_above,
            num_warps=4,
        )
        sm_meta = dg_mod.get_paged_mqa_logits_metadata(cl2, 64, sm_count)
        if precomputed_active_pos is not None:
            _STATE._step_dg_cache = (cache_key, bt, cl2, sm_meta)

    q_fp8_4d = q_fp8_2d.view(dg_bs, next_n, r_dg, d_dim)
    logits_raw = dg_mod.fp8_paged_mqa_logits(
        q_fp8_4d,
        ik_pool_packed,
        w_eff,
        cl2,
        bt,
        sm_meta,
        score_stride,
        clean_logits=False,
    )

    if score_rows == 1:
        block_w = max(32, triton.next_power_of_2(max(1, sink_tokens, local_window + q_per_req)))
        _dg_mqa_sink_local_inplace_kernel[(bs,)](
            logits_raw,
            raw_seq_lens,
            total_lens,
            logits_raw.stride(0),
            k_skip,
            Q_PER_REQ=q_per_req,
            SINK_TOKENS=sink_tokens,
            LOCAL_WINDOW=local_window,
            BLOCK_W=block_w,
            DENSE_ABOVE_LEN=_dense_above,
            num_warps=4,
        )
        logits_2d = logits_raw
    else:
        logits_2d = scores_buf[: bs * score_stride].view(bs, score_stride)
        _dg_mqa_max_sink_local_kernel[(triton.cdiv(score_stride, 256), bs)](
            logits_raw,
            logits_2d,
            raw_seq_lens,
            total_lens,
            score_stride,
            logits_raw.stride(0),
            score_rows,
            k_skip,
            Q_PER_REQ=q_per_req,
            SINK_TOKENS=sink_tokens,
            LOCAL_WINDOW=local_window,
            BLOCK_S=256,
            HEAD_SPLITS=head_splits,
            DENSE_ABOVE_LEN=_dense_above,
            num_warps=4,
        )

    if precomputed_active_pos is not None:
        active_pos = precomputed_active_pos
    else:
        _dg_am = (raw_seq_lens > 0) & (total_lens > k_skip)
        if _dense_above > 0:
            _dg_am = _dg_am & (total_lens < _dense_above)
        active_pos = torch.where(_dg_am, total_lens.to(torch.int64) - 1, -1).contiguous()
    _cursor_rsl = (
        torch.where(total_lens >= _dense_above, 0, raw_seq_lens).contiguous()
        if (cursor_state is not None and _dense_above > 0)
        else raw_seq_lens
    )
    if cursor_state is not None:
        cursor_state.apply_pre_topk_boost(
            logits_2d.view(bs, 1, score_stride),
            req_pool_indices,
            _cursor_rsl,
            total_lens,
            slot_id=cursor_slot_id,
            k_skip=k_skip,
            sink_tokens=sink_tokens,
            local_window=local_window,
            q_per_req=q_per_req,
        )
    sel_pos_out = sel_pos_buf[:bs]
    nc, th, cp = fast_selector.sr_config(bs, 1, k_eff)
    if score_stride > 131072 and nc < 2:
        nc = 2
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = fast_selector.lib.fast_paged_sr_launch(
        logits_2d.data_ptr(),
        active_pos.data_ptr(),
        0,
        sel_pos_out.data_ptr(),
        bs,
        1,
        logits_2d.stride(0),
        score_stride,
        k_eff,
        score_stride,
        nc,
        th,
        cp,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"fast_paged_sr_launch (DG_MQA) failed with cudaError={rc}")

    save_req_pool = (req_last_pair_packed is not None) and (req_last_pair_valid_len is not None)
    req_pack_t = req_last_pair_packed if save_req_pool else sel_packed_out
    req_vlen_t = req_last_pair_valid_len if save_req_pool else total_lens
    max_reqs_cap = int(req_last_pair_packed.shape[0]) if save_req_pool else 0
    _map_sgl_pos_to_packed_slot_pos_kernel[(triton.cdiv(k_eff, 256), bs)](
        sel_pos_out,
        req_pool_indices,
        raw_seq_lens,
        total_lens,
        req_to_token,
        sel_packed_out,
        req_pack_t,
        req_vlen_t,
        req_to_token.stride(0),
        max_reqs_cap,
        1,
        k_eff,
        RTT_MAX_REQS=int(req_to_token.shape[0]),
        RTT_COLS=int(req_to_token.shape[1]),
        KV_POOL_SLOTS=int(ik_pool_packed.shape[0]) * 64,
        SAVE_REQ_POOL=save_req_pool,
        BLOCK_K=256,
        K_SKIP=k_skip if k_skip > k_eff else 0,
        DENSE_ABOVE_LEN=_dense_above,
        num_warps=4,
    )
    if cursor_state is not None:
        cursor_state.restore_and_extract_seeds(
            logits_2d.view(bs, 1, score_stride),
            sel_packed_out,
            req_pool_indices,
            _cursor_rsl,
            total_lens,
            slot_id=cursor_slot_id,
            k_skip=k_skip,
            sink_tokens=sink_tokens,
            local_window=local_window,
            q_per_req=q_per_req,
        )
    return sel_packed_out


def select_sgl_packed_slots_multi_q(
    iq: Tensor,                 # [BS * Q_PER_REQ, G_LOCAL, R, D] bf16 contiguous
    iw: Tensor,                 # [BS * Q_PER_REQ, G_LOCAL, R] fp32 contiguous
    ir: Optional[Tensor],       # [BS * Q_PER_REQ, G_LOCAL, RANK] fp32 or bf16 contiguous
    rel_table: Optional[Tensor],# [G_LOCAL, RANK, EXTENT] fp32 contiguous
    ik_pool: Tensor,            # [POOL_SLOTS, K_GROUPS, D] or [POOL_SLOTS, D] bf16/fp8 contiguous
    req_pool_indices: Tensor,   # [BS] int32/int64
    raw_seq_lens: Tensor,       # [BS] int32/int64 (>0 real, <=0 padded)
    total_lens: Tensor,         # [BS] int32 (`cache_seqlens_int32`)
    req_to_token: Tensor,       # [MAX_REQS, MAX_CTX] int32
    scores_buf: Tensor,         # [>= BS * G_LOCAL * SCORE_STRIDE] fp32
    sel_pos_buf: Tensor,        # [>= BS, G_LOCAL, K_EFF] int64
    sel_packed_out: Tensor,     # [BS, G_LOCAL, K_EFF] int64
    *,
    q_per_req: int,
    score_stride: int,
    k_budget: int,
    sink_tokens: int,
    local_window: int,
    fast_selector: object,
    scores_bf16_buf: Optional[Tensor] = None,
    sample_f32_buf: Optional[Tensor] = None,
    rel_table_bf16: Optional[Tensor] = None,
    rel_table_bf16_t: Optional[Tensor] = None,
    precomputed_active_pos: Optional[Tensor] = None,
    precomputed_tile_prefix: Optional[Tensor] = None,
    precomputed_page_prefix: Optional[Tensor] = None,
    precomputed_page_prefix_k: int = 0,
    sel_pos_i32_buf: Optional[Tensor] = None,
    use_w5: Optional[bool] = None,
    req_last_pair_packed: Optional[Tensor] = None,
    req_last_pair_valid_len: Optional[Tensor] = None,
    act_mode: int = 0,
    per_group_k: bool = False,
    k_groups: int = 1,
    ik_scale_pool: Optional[Tensor] = None,
    subpage_scores_buf: Optional[Tensor] = None,
    subpage_q_h_buf: Optional[Tensor] = None,
    subpage_w_h_buf: Optional[Tensor] = None,
    subpage_page_prefix_buf: Optional[Tensor] = None,
    subpage_g: Optional[int] = None,
    c2f_chunk_max_buf: Optional[Tensor] = None,
    c2f_enabled: Optional[bool] = None,
    c2f_g: Optional[int] = None,
    c2f_cand: Optional[int] = None,
    c2f_pdl: Optional[bool] = None,
    k_int4_scale: float = 0.0,
    cursor_state: Optional[InductionCursorState] = None,
    cursor_slot_id: int = 0,
) -> Tensor:
    if ik_pool.dtype == torch.uint8 and ik_pool.ndim == 4 and int(ik_pool.shape[1]) == 64:
        return _run_dg_mqa_score_and_select(
            iq,
            iw,
            ik_pool,
            req_pool_indices,
            raw_seq_lens,
            total_lens,
            req_to_token,
            scores_buf,
            sel_pos_buf,
            sel_packed_out,
            q_per_req=q_per_req,
            score_stride=score_stride,
            k_budget=k_budget,
            sink_tokens=sink_tokens,
            local_window=local_window,
            fast_selector=fast_selector,
            precomputed_active_pos=precomputed_active_pos,
            req_last_pair_packed=req_last_pair_packed,
            req_last_pair_valid_len=req_last_pair_valid_len,
            cursor_state=cursor_state,
            cursor_slot_id=cursor_slot_id,
        )
    bs = int(total_lens.shape[0])
    g_local = int(iq.shape[1])
    r_heads = int(iq.shape[2])
    d_dim = int(iq.shape[3])
    k_eff = int(k_budget)
    block_s = 128
    m_qr = q_per_req * r_heads
    ik_is_d32_int4 = _is_d32_int4_pool(ik_pool)
    ik_is_d128_int4 = _is_d128_int4_had_pool(ik_pool)
    if ik_is_d128_int4 and (ik_scale_pool is None or not _is_d128_int4_had_pool(ik_pool, ik_scale_pool)):
        raise ValueError(
            f"D=128 INT4 Hadamard pool requires matching float16 ik_scale_pool of shape "
            f"{tuple(ik_pool.shape[:2])}, got "
            f"{None if ik_scale_pool is None else (tuple(ik_scale_pool.shape), ik_scale_pool.dtype)}"
        )
    ik_is_fp8 = ik_pool.dtype == torch.float8_e4m3fn
    ik_sc_t = ik_scale_pool if (ik_is_fp8 and ik_scale_pool is not None) else iw
    save_req_pool = (req_last_pair_packed is not None) and (req_last_pair_valid_len is not None)
    req_pack_t = req_last_pair_packed if save_req_pool else sel_packed_out
    req_vlen_t = req_last_pair_valid_len if save_req_pool else total_lens
    max_reqs_cap = int(req_last_pair_packed.shape[0]) if save_req_pool else 0

    has_inkling_any = (ir is not None) and (rel_table is not None or rel_table_bf16 is not None)
    eff_subpage_g = _SUBPAGE_G if subpage_g is None else int(subpage_g)
    if _can_use_subpage_cuda(
        ik_is_fp8,
        d_dim,
        g_local,
        k_groups,
        has_inkling_any,
        int(act_mode),
        q_per_req,
        r_heads,
        k_eff,
        subpage_g=eff_subpage_g,
        page_size=int(getattr(_STATE, "page_size", 0)),
    ):
        from sparseattn.decode.subpage_topk_cuda import (
            launch_d16_subpage_score,
            launch_subpage_topk_gather,
        )

        if (
            sel_packed_out.dtype != torch.int64
            or not sel_packed_out.is_contiguous()
            or tuple(sel_packed_out.shape) != (bs, 1, k_eff)
        ):
            raise ValueError(
                f"Subpage topk gather requires contiguous int64 sel_packed_out of shape ({bs}, 1, {k_eff}), "
                f"got shape={tuple(sel_packed_out.shape)} dtype={sel_packed_out.dtype}"
            )
        sp_chunk_stride = _compute_subpage_chunk_stride(score_stride, eff_subpage_g)
        need_sp = bs * sp_chunk_stride
        sp_buf = subpage_scores_buf if subpage_scores_buf is not None else _STATE._subpage_scores_buf
        if sp_buf is not None and sp_buf.numel() >= need_sp and sp_buf.device == iq.device:
            sp_chunk_scores = sp_buf[:need_sp].view(bs, sp_chunk_stride)
        else:
            sp_chunk_scores = torch.full(
                (bs, sp_chunk_stride), -float("inf"), dtype=torch.float32, device=iq.device
            )
        _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
        _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
        _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
        rpi_i32 = _as_i32_contig(req_pool_indices)
        rsl_i32 = _as_i32_contig(raw_seq_lens)
        tl_i32 = _as_i32_contig(total_lens)
        eff_rsl_i32 = _mask_dense_bypass_rsl_i32(rsl_i32, tl_i32, k_eff, _k_skip, _dense_above)
        _q_h, _w_h, _pp, _r_pad = _prep_subpage_inputs(
            iq,
            iw,
            eff_rsl_i32,
            tl_i32,
            _k_skip,
            q_per_req,
            r_heads,
            q_mul=_q_mul,
            q_h_buf=subpage_q_h_buf if subpage_q_h_buf is not None else _STATE._subpage_q_h_buf,
            w_h_buf=subpage_w_h_buf if subpage_w_h_buf is not None else _STATE._subpage_w_h_buf,
            page_prefix_buf=(
                subpage_page_prefix_buf
                if subpage_page_prefix_buf is not None
                else _STATE._subpage_page_prefix_buf
            ),
            precomputed_page_prefix=precomputed_page_prefix,
            precomputed_page_prefix_k=precomputed_page_prefix_k,
        )
        launch_d16_subpage_score(
            _q_h,
            _w_h,
            ik_pool,
            ik_sc_t,
            rpi_i32,
            tl_i32,
            _pp,
            req_to_token,
            sp_chunk_scores,
            bs,
            sp_chunk_stride,
            sink_tokens,
            local_window,
            _r_pad,
            q_per_req,
            chunk_g=eff_subpage_g,
            use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
            slice_id=0,
            num_slices=1,
            grid_ctas=_resolve_subpage_ctas(sliced=False),
        )
        launch_subpage_topk_gather(
            sp_chunk_scores,
            rpi_i32,
            tl_i32,
            req_to_token,
            None,
            k_eff,
            chunk_g=eff_subpage_g,
            raw_seq_lens=eff_rsl_i32,
            sel_packed=sel_packed_out,
        )
        if save_req_pool:
            block_k = 512 if k_eff >= 512 else 128
            _save_sel_packed_to_req_pool_kernel[(triton.cdiv(k_eff, block_k), bs)](
                sel_packed_out,
                rpi_i32,
                rsl_i32,
                tl_i32,
                req_last_pair_packed,
                req_last_pair_valid_len,
                max_reqs_cap,
                k_eff,
                BLOCK_K=block_k,
                K_SKIP=_k_skip if _k_skip > k_eff else 0,
                DENSE_ABOVE_LEN=_dense_above,
                num_warps=4,
            )
        return sel_packed_out

    eff_c2f_enabled = _C2F_TOPK if c2f_enabled is None else bool(c2f_enabled)
    eff_c2f_g = _C2F_G if c2f_g is None else int(c2f_g)
    eff_c2f_cand = _C2F_CAND if c2f_cand is None else int(c2f_cand)
    eff_c2f_pdl = _C2F_PDL if c2f_pdl is None else bool(c2f_pdl)
    if _can_use_c2f_topk(
        ik_is_fp8,
        d_dim,
        g_local,
        k_groups,
        has_inkling_any,
        int(act_mode),
        q_per_req,
        r_heads,
        k_eff,
        c2f_enabled=eff_c2f_enabled,
        c2f_g=eff_c2f_g,
        c2f_cand=eff_c2f_cand,
        subpage_g=eff_subpage_g,
        page_size=int(getattr(_STATE, "page_size", 0)),
        ik_is_d32_int4=ik_is_d32_int4,
        ik_is_d128_int4=ik_is_d128_int4,
        per_group_k=bool(per_group_k),
    ):
        from sparseattn.decode.c2f_topk_cuda import (
            compute_c2f_chunk_stride,
            launch_c2f_topk_gather,
        )

        _ps_c2f = int(getattr(_STATE, "page_size", 0))
        use_d128_int4_c2f = (eff_c2f_g == 16) and _can_use_d128_int4_had(
            ik_is_d128_int4,
            d_dim,
            g_local,
            k_groups,
            bool(per_group_k),
            has_inkling_any,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps_c2f,
        )
        use_d32_c2f = (not use_d128_int4_c2f) and _can_use_d32_int4(
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling_any,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps_c2f,
        )
        use_wgmma_d32_fp8_c2f = (not use_d128_int4_c2f) and (not use_d32_c2f) and (eff_c2f_g == 16) and _can_use_wgmma_v3_d32_fp8(
            ik_is_fp8,
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling_any,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps_c2f,
        )
        if (
            sel_packed_out.dtype != torch.int64
            or not sel_packed_out.is_contiguous()
            or tuple(sel_packed_out.shape) != (bs, 1, k_eff)
        ):
            raise ValueError(
                f"C2F topk gather requires contiguous int64 sel_packed_out of shape ({bs}, 1, {k_eff}), "
                f"got shape={tuple(sel_packed_out.shape)} dtype={sel_packed_out.dtype}"
            )
        need_sc = bs * score_stride
        sc_buf = scores_bf16_buf if scores_bf16_buf is not None else _STATE._score_bf16_buf
        if sc_buf is not None and sc_buf.numel() >= need_sc and sc_buf.device == iq.device:
            sc_bf16 = sc_buf[:need_sc].view(bs, 1, score_stride)
        else:
            sc_bf16 = torch.full(
                (bs, 1, score_stride), -float("inf"), dtype=torch.bfloat16, device=iq.device
            )
        c2f_chunk_stride = compute_c2f_chunk_stride(score_stride, eff_c2f_g)
        need_c2f = bs * c2f_chunk_stride
        cm_buf = c2f_chunk_max_buf if c2f_chunk_max_buf is not None else _STATE._c2f_chunk_max_buf
        if cm_buf is not None and cm_buf.numel() >= need_c2f and cm_buf.device == iq.device:
            c2f_chunk_max = cm_buf[:need_c2f].view(bs, c2f_chunk_stride)
        else:
            c2f_chunk_max = torch.full(
                (bs, c2f_chunk_stride), -float("inf"), dtype=torch.float32, device=iq.device
            )
        _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
        _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
        rpi_i32 = _as_i32_contig(req_pool_indices)
        rsl_i32 = _as_i32_contig(raw_seq_lens)
        tl_i32 = _as_i32_contig(total_lens)
        eff_rsl_i32 = _mask_dense_bypass_rsl_i32(rsl_i32, tl_i32, k_eff, _k_skip, _dense_above)
        _c2f_cpt = None
        if use_d128_int4_c2f:
            from sparseattn.decode.hopper_d128_int4_cuda import launch_d128_r2_int4_p64_score

            _d128_q_had, _d128_w_f32, _d128_pp, _c2f_cpt = _prep_d128_int4_inputs(
                iq,
                iw,
                rpi_i32,
                eff_rsl_i32,
                tl_i32,
                req_to_token,
                _k_skip,
                q_per_req,
                score_stride,
                q_had_buf=_STATE._d128_q_had_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
                build_compact_pt=True,
            )
            launch_d128_r2_int4_p64_score(
                _d128_q_had,
                _d128_w_f32,
                ik_pool,
                ik_scale_pool,
                tl_i32,
                _d128_pp,
                _c2f_cpt,
                sc_bf16,
                chunk_max_f32=c2f_chunk_max.view(bs, 1, c2f_chunk_stride),
                req_pool_indices=rpi_i32,
                req_to_token=req_to_token,
                per_group_k=bool(per_group_k),
                sink_tokens=int(sink_tokens),
                local_window=int(local_window),
                act_mode=int(act_mode),
                slice_id=0,
                num_slices=1,
                max_ctas=_resolve_d128_int4_ctas(sliced=False),
            )
        elif use_d32_c2f:
            _q_mul = _resolve_d32_int4_scale(k_int4_scale)
            _q_h, _w_f32, _pp, _r_pad = _prep_d32_cuda_inputs_cached(
                iq,
                iw,
                eff_rsl_i32,
                tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d32_q_h_buf,
                w_f32_buf=_STATE._d32_w_f32_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            if eff_c2f_g == 16 and _can_use_wgmma_v3_d32_int4(
                ik_is_d32_int4,
                d_dim,
                g_local,
                k_groups,
                has_inkling_any,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps_c2f,
            ):
                from sparseattn.decode.wgmma_p64_cuda import launch_wgmma_v3_score

                _c2f_cpt = _STATE.get_or_build_step_compact_page_table(
                    rpi_i32, _pp, req_to_token, (score_stride + 63) // 64
                )
                launch_wgmma_v3_score(
                    _q_h,
                    _w_f32,
                    ik_pool,
                    None,
                    rpi_i32,
                    tl_i32,
                    _pp,
                    req_to_token,
                    sc_bf16.view(bs, score_stride),
                    None,
                    bs,
                    score_stride,
                    0,
                    sink_tokens,
                    local_window,
                    0,
                    1,
                    _r_pad,
                    q_per_req,
                    d_dim=32,
                    is_int4=True,
                    use_k_scale=False,
                    act_lse=(int(act_mode) == 4),
                    r_act=r_heads,
                    grid_ctas=_resolve_wgmma_v3_ctas(sliced=False),
                    compact_page_table=_c2f_cpt,
                    chunk_max_out=c2f_chunk_max,
                    chunk_max_stride=c2f_chunk_stride,
                    chunk_max_g=eff_c2f_g,
                )
            else:
                from sparseattn.decode.d32_p64_cuda import launch_d32_cuda_score

                launch_d32_cuda_score(
                    _q_h,
                    _w_f32,
                    ik_pool,
                    None,
                    rpi_i32,
                    tl_i32,
                    _pp,
                    req_to_token,
                    sc_bf16.view(bs, score_stride),
                    None,
                    bs,
                    score_stride,
                    0,
                    sink_tokens,
                    local_window,
                    0,
                    1,
                    _r_pad,
                    q_per_req,
                    is_int4=True,
                    use_k_scale=False,
                    grid_ctas=_resolve_d32_cuda_ctas(sliced=False),
                    subpage_g=0,
                    use_f16_acc=_D32_ACC_FP16,
                    chunk_max_out=c2f_chunk_max,
                    chunk_max_stride=c2f_chunk_stride,
                    chunk_max_g=eff_c2f_g,
                    act_lse=(int(act_mode) == 4),
                    r_act=r_heads,
                )
        elif use_wgmma_d32_fp8_c2f:
            from sparseattn.decode.wgmma_p64_cuda import launch_wgmma_v3_score

            _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
            _q_h, _w_f32, _pp, _r_pad = _prep_d32_cuda_inputs_cached(
                iq,
                iw,
                eff_rsl_i32,
                tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d32_q_h_buf,
                w_f32_buf=_STATE._d32_w_f32_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            _c2f_cpt = _STATE.get_or_build_step_compact_page_table(
                rpi_i32, _pp, req_to_token, (score_stride + 63) // 64
            )
            launch_wgmma_v3_score(
                _q_h,
                _w_f32,
                ik_pool,
                ik_sc_t,
                rpi_i32,
                tl_i32,
                _pp,
                req_to_token,
                sc_bf16.view(bs, score_stride),
                None,
                bs,
                score_stride,
                0,
                sink_tokens,
                local_window,
                0,
                1,
                _r_pad,
                q_per_req,
                d_dim=32,
                is_int4=False,
                use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                act_mode=_sgl_act_mode_to_wgmma_fp8_act(act_mode),
                grid_ctas=_resolve_wgmma_v3_ctas(sliced=False),
                compact_page_table=_c2f_cpt,
                chunk_max_out=c2f_chunk_max,
                chunk_max_stride=c2f_chunk_stride,
                chunk_max_g=eff_c2f_g,
            )
        elif (
            (eff_c2f_g == 16 and _can_use_wgmma_v3_d16_fp8(
                ik_is_fp8,
                ik_is_d32_int4,
                d_dim,
                g_local,
                k_groups,
                has_inkling_any,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps_c2f,
            ))
            or _can_use_d16_cuda(
                ik_is_fp8,
                d_dim,
                g_local,
                k_groups,
                has_inkling_any,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps_c2f,
            )
        ):
            _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
            _q_h, _w_h, _pp, _r_pad = _prep_d16_cuda_inputs_cached(
                iq,
                iw,
                eff_rsl_i32,
                tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d16_q_h_buf,
                w_h_buf=_STATE._d16_w_h_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            if eff_c2f_g == 16 and _can_use_wgmma_v3_d16_fp8(
                ik_is_fp8,
                ik_is_d32_int4,
                d_dim,
                g_local,
                k_groups,
                has_inkling_any,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps_c2f,
            ):
                from sparseattn.decode.wgmma_p64_cuda import launch_wgmma_v3_score

                _c2f_cpt = _STATE.get_or_build_step_compact_page_table(
                    rpi_i32, _pp, req_to_token, (score_stride + 63) // 64
                )
                launch_wgmma_v3_score(
                    _q_h,
                    _w_h,
                    ik_pool,
                    ik_sc_t,
                    rpi_i32,
                    tl_i32,
                    _pp,
                    req_to_token,
                    sc_bf16.view(bs, score_stride),
                    None,
                    bs,
                    score_stride,
                    0,
                    sink_tokens,
                    local_window,
                    0,
                    1,
                    _r_pad,
                    q_per_req,
                    d_dim=16,
                    is_int4=False,
                    use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                    grid_ctas=_resolve_wgmma_v3_ctas(sliced=False),
                    compact_page_table=_c2f_cpt,
                    chunk_max_out=c2f_chunk_max,
                    chunk_max_stride=c2f_chunk_stride,
                    chunk_max_g=eff_c2f_g,
                )
            else:
                from sparseattn.decode.d16_p64_cuda import launch_d16_cuda_score

                launch_d16_cuda_score(
                    _q_h,
                    _w_h,
                    ik_pool,
                    ik_sc_t,
                    rpi_i32,
                    tl_i32,
                    _pp,
                    req_to_token,
                    sc_bf16,
                    None,
                    bs,
                    score_stride,
                    0,
                    sink_tokens,
                    local_window,
                    0,
                    1,
                    _r_pad,
                    q_per_req,
                    use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                    grid_ctas=_resolve_d16_cuda_ctas(sliced=False),
                    chunk_max_out=c2f_chunk_max,
                    chunk_g=eff_c2f_g,
                    chunk_stride=c2f_chunk_stride,
                )
        else:
            # W7_BALANCED Triton scorer emitting G=16/64 chunk_max directly for lossless C2F TopK
            w7_block_s = _resolve_w7_block_s(d_dim)
            if (score_stride % w7_block_s) != 0 or (w7_block_s % eff_c2f_g) != 0:
                w7_block_s = 128
            w7_stages = _resolve_w7_num_stages(w7_block_s)
            m_qr = q_per_req * r_heads
            block_qr = max(16, triton.next_power_of_2(m_qr))
            if has_inkling_any:
                ir_bf16 = ir if ir.dtype == torch.bfloat16 else ir.to(torch.bfloat16)
                rel_rank = int(ir_bf16.shape[-1])
                if g_local == 1 and rel_table_bf16_t is not None:
                    extent_c2f = int(rel_table_bf16_t.shape[0])
                    ink_bias_c2f = F.linear(ir_bf16.view(-1, rel_rank), rel_table_bf16_t).view(
                        bs * q_per_req, 1, extent_c2f
                    )
                else:
                    rt_bf16 = (
                        rel_table_bf16
                        if rel_table_bf16 is not None
                        else rel_table.to(dtype=torch.bfloat16).contiguous()
                    )
                    extent_c2f = int(rt_bf16.shape[2])
                    ink_bias_c2f = (
                        torch.bmm(
                            ir_bf16.view(bs * q_per_req, g_local, rel_rank).transpose(0, 1),
                            rt_bf16,
                        )
                        .transpose(0, 1)
                        .contiguous()
                    )
            else:
                extent_c2f = 1
                ink_bias_c2f = ik_pool
            if (
                precomputed_tile_prefix is not None
                and int(precomputed_tile_prefix.shape[0]) >= (bs + 1)
                and w7_block_s == _resolve_w7_block_s(_STATE.key_dim)
            ):
                tile_prefix_c2f = precomputed_tile_prefix[: bs + 1]
            else:
                active_m_c2f = (eff_rsl_i32 > 0) & (tl_i32 > _k_skip)
                nt_v_c2f = torch.where(active_m_c2f, (tl_i32 + (w7_block_s - 1)) // w7_block_s, 0)
                tile_prefix_c2f = torch.zeros((bs + 1,), dtype=torch.int32, device=iq.device)
                tile_prefix_c2f[1:] = torch.cumsum(nt_v_c2f, dim=0, dtype=torch.int32)
            if _ps_c2f == 64 and _dense_above <= 0:
                _w7_pp = _get_or_compute_w7_page_prefix(
                    eff_rsl_i32, tl_i32, _k_skip, precomputed_page_prefix, precomputed_page_prefix_k
                )
                _c2f_cpt = _STATE.get_or_build_step_compact_page_table(
                    rpi_i32, _w7_pp, req_to_token, (score_stride + 63) // 64
                )
            _use_w7_cpt = bool(_W7_COMPACT_PT and _c2f_cpt is not None)
            _w7_cpt_arg = _c2f_cpt if _use_w7_cpt else req_to_token
            _w7_pt_stride = int(_c2f_cpt.stride(0)) if _use_w7_cpt else 0
            w7_ctas = max(1, _W7_TARGET_CTAS // max(1, g_local))
            if _should_use_w7_qloop(ik_is_fp8, q_per_req, r_heads, int(act_mode), d_dim):
                q_fp8_t, scw, r_pad = _prequant_w7_q_fp8(iq, iw, int(act_mode))
                _w7_inkling_score_qloop_fp8_kernel[(w7_ctas, g_local)](
                    q_fp8_t,
                    scw,
                    ink_bias_c2f,
                    ik_pool,
                    ik_sc_t,
                    req_pool_indices,
                    total_lens,
                    tile_prefix_c2f,
                    req_to_token,
                    sc_bf16,
                    c2f_chunk_max,
                    req_to_token.stride(0),
                    score_stride,
                    0,
                    bs,
                    0,
                    1,
                    SINK_TOKENS=sink_tokens,
                    LOCAL_WINDOW=local_window,
                    EXTENT=extent_c2f,
                    HAS_INKLING=has_inkling_any,
                    ACT_MODE=int(act_mode),
                    PER_GROUP_K=bool(per_group_k),
                    K_GROUPS=int(k_groups),
                    Q_PER_REQ=q_per_req,
                    G_LOCAL=g_local,
                    R_HEADS=r_heads,
                    R_PAD=r_pad,
                    D=d_dim,
                    BLOCK_S=w7_block_s,
                    NUM_CTAS=w7_ctas,
                    CHUNK_MAX_OUT=c2f_chunk_max,
                    COMPACT_PT=_w7_cpt_arg,
                    CHUNK_STRIDE=c2f_chunk_stride,
                    PT_STRIDE=_w7_pt_stride,
                    HAS_CHUNK_MAX=True,
                    CHUNK_G=eff_c2f_g,
                    USE_COMPACT_PT=_use_w7_cpt,
                    num_warps=4,
                    num_stages=w7_stages,
                )
            else:
                _w7_inkling_score_balanced_fp8_kernel[(w7_ctas, g_local)](
                    iq,
                    iw,
                    ink_bias_c2f,
                    ik_pool,
                    ik_sc_t,
                    req_pool_indices,
                    total_lens,
                    tile_prefix_c2f,
                    req_to_token,
                    sc_bf16,
                    c2f_chunk_max,
                    req_to_token.stride(0),
                    score_stride,
                    0,
                    bs,
                    0,
                    1,
                    SINK_TOKENS=sink_tokens,
                    LOCAL_WINDOW=local_window,
                    EXTENT=extent_c2f,
                    HAS_INKLING=has_inkling_any,
                    ACT_MODE=int(act_mode),
                    PER_GROUP_K=bool(per_group_k),
                    K_GROUPS=int(k_groups),
                    IK_FP8=ik_is_fp8,
                    USE_FP8_TC=bool(_USE_W6_FP8_TC and int(d_dim) >= 32),
                    Q_PER_REQ=q_per_req,
                    G_LOCAL=g_local,
                    R_HEADS=r_heads,
                    D=d_dim,
                    BLOCK_S=w7_block_s,
                    NUM_CTAS=w7_ctas,
                    BLOCK_QR=block_qr,
                    CHUNK_MAX_OUT=c2f_chunk_max,
                    COMPACT_PT=_w7_cpt_arg,
                    CHUNK_STRIDE=c2f_chunk_stride,
                    PT_STRIDE=_w7_pt_stride,
                    HAS_CHUNK_MAX=True,
                    CHUNK_G=eff_c2f_g,
                    USE_COMPACT_PT=_use_w7_cpt,
                    num_warps=_W6_NUM_WARPS,
                    num_stages=w7_stages,
                )
        eff_local_window = max(0, int(local_window) + int(q_per_req) - 1)
        if cursor_state is not None:
            cursor_state.apply_pre_topk_boost(
                sc_bf16,
                rpi_i32,
                eff_rsl_i32,
                tl_i32,
                slot_id=cursor_slot_id,
                k_skip=_k_skip,
                sink_tokens=int(sink_tokens),
                local_window=int(local_window),
                q_per_req=int(q_per_req),
                c2f_chunk_max=c2f_chunk_max,
                c2f_g=eff_c2f_g,
            )
        launch_c2f_topk_gather(
            sc_bf16,
            c2f_chunk_max,
            tl_i32,
            req_to_token,
            rpi_i32,
            sel_packed=sel_packed_out,
            raw_seq_lens=eff_rsl_i32,
            compact_page_table=_c2f_cpt,
            k_budget=k_eff,
            cand_tokens=eff_c2f_cand,
            chunk_g=eff_c2f_g,
            local_window=eff_local_window,
            sink_tokens=int(sink_tokens),
            q_per_req=int(q_per_req),
            use_pdl=eff_c2f_pdl,
        )
        if cursor_state is not None:
            cursor_state.restore_and_extract_seeds(
                sc_bf16,
                sel_packed_out,
                rpi_i32,
                eff_rsl_i32,
                tl_i32,
                slot_id=cursor_slot_id,
                k_skip=_k_skip,
                sink_tokens=int(sink_tokens),
                local_window=int(local_window),
                q_per_req=int(q_per_req),
            )
        if save_req_pool:
            block_k = 512 if k_eff >= 512 else 128
            _save_sel_packed_to_req_pool_kernel[(triton.cdiv(k_eff, block_k), bs)](
                sel_packed_out,
                rpi_i32,
                rsl_i32,
                tl_i32,
                req_last_pair_packed,
                req_last_pair_valid_len,
                max_reqs_cap,
                k_eff,
                BLOCK_K=block_k,
                K_SKIP=_k_skip if _k_skip > k_eff else 0,
                DENSE_ABOVE_LEN=_dense_above,
                num_warps=4,
            )
        return sel_packed_out

    _ps = int(getattr(_STATE, "page_size", 0))
    use_d128_int4_serial = _can_use_d128_int4_had(
        ik_is_d128_int4,
        d_dim,
        g_local,
        k_groups,
        bool(per_group_k),
        has_inkling_any,
        int(act_mode),
        q_per_req,
        r_heads,
        page_size=_ps,
    )
    use_d32_serial = (not use_d128_int4_serial) and _can_use_d32_int4(
        ik_is_d32_int4,
        d_dim,
        g_local,
        k_groups,
        has_inkling_any,
        int(act_mode),
        q_per_req,
        r_heads,
        page_size=_ps,
    )
    use_wgmma_d32_fp8_serial = (not use_d128_int4_serial) and (not use_d32_serial) and _can_use_wgmma_v3_d32_fp8(
        ik_is_fp8,
        ik_is_d32_int4,
        d_dim,
        g_local,
        k_groups,
        has_inkling_any,
        int(act_mode),
        q_per_req,
        r_heads,
        page_size=_ps,
    )
    want_w5 = _USE_W5_INDEXER if use_w5 is None else bool(use_w5)
    can_w5 = (
        (
            want_w5
            and _USE_TC_SCORE
            and (not ik_is_d128_int4)
            and scores_bf16_buf is not None
            and sample_f32_buf is not None
            and getattr(fast_selector, "has_sr_bf16", False)
            and d_dim >= 16
            and (r_heads & (r_heads - 1)) == 0
            and (
                m_qr <= 64
                or (_USE_W7_BALANCED and _should_use_w7_qloop(ik_is_fp8, q_per_req, r_heads, int(act_mode)))
            )
            and (score_stride % block_s) == 0
        )
        or (
            (use_d32_serial or use_wgmma_d32_fp8_serial)
            and scores_bf16_buf is not None
            and sample_f32_buf is not None
            and getattr(fast_selector, "has_sr_bf16", False)
            and (score_stride % 2) == 0
        )
        or (
            use_d128_int4_serial
            and scores_bf16_buf is not None
            and getattr(fast_selector, "has_sr_bf16", False)
            and (score_stride % 4) == 0
        )
    )
    if ik_is_d128_int4 and not (use_d128_int4_serial and can_w5):
        raise ValueError(
            f"Packed D=128 INT4 Hadamard pool cannot fall back to Triton BF16/FP8 scorer "
            f"(ik_int4_had={_USE_IK_INT4_HAD or _parse_ik_int4_had_env()}, d_dim={d_dim}, g_local={g_local}, "
            f"k_groups={k_groups}, per_group_k={per_group_k}, act_mode={act_mode}, q_per_req={q_per_req}, "
            f"r_heads={r_heads}, page_size={getattr(_STATE, 'page_size', 0)})"
        )
    if ik_is_d32_int4 and not (use_d32_serial and can_w5):
        raise ValueError(
            f"Packed D=32 INT4 pool cannot fall back to Triton BF16/FP8 scorer "
            f"(use_d32_int4={_USE_D32_INT4}, d_dim={d_dim}, g_local={g_local}, k_groups={k_groups}, "
            f"act_mode={act_mode}, q_per_req={q_per_req}, r_heads={r_heads}, page_size={getattr(_STATE, 'page_size', 0)})"
        )

    if can_w5:
        has_inkling = (ir is not None) and (rel_table is not None or rel_table_bf16 is not None)
        if has_inkling:
            ir_bf16 = ir if ir.dtype == torch.bfloat16 else ir.to(torch.bfloat16)
            rel_rank = int(ir_bf16.shape[-1])
            if g_local == 1 and rel_table_bf16_t is not None:
                extent = int(rel_table_bf16_t.shape[0])
                ink_bias = F.linear(ir_bf16.view(-1, rel_rank), rel_table_bf16_t).view(
                    bs * q_per_req, 1, extent
                )
            else:
                rt_bf16 = (
                    rel_table_bf16
                    if rel_table_bf16 is not None
                    else rel_table.to(dtype=torch.bfloat16).contiguous()
                )
                extent = int(rt_bf16.shape[2])
                ink_bias = (
                    torch.bmm(
                        ir_bf16.view(bs * q_per_req, g_local, rel_rank).transpose(0, 1),
                        rt_bf16,
                    )
                    .transpose(0, 1)
                    .contiguous()
                )
        else:
            extent = 1
            ink_bias = ik_pool

        sample_stride = 0 if use_d128_int4_serial else (score_stride // 128) * 8
        sc_bf16 = scores_bf16_buf[: bs * g_local * score_stride].view(bs, g_local, score_stride)
        sm_f32 = (
            None
            if (use_d128_int4_serial or sample_f32_buf is None)
            else sample_f32_buf[: bs * g_local * sample_stride].view(bs, g_local, sample_stride)
        )
        block_qr = max(16, triton.next_power_of_2(m_qr))
        _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
        _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
        if use_d128_int4_serial:
            from sparseattn.decode.hopper_d128_int4_cuda import launch_d128_r2_int4_p64_score

            _rpi_i32 = _as_i32_contig(req_pool_indices)
            _rsl_i32 = _as_i32_contig(raw_seq_lens)
            _tl_i32 = _as_i32_contig(total_lens)
            _eff_rsl_i32 = _mask_dense_bypass_rsl_i32(_rsl_i32, _tl_i32, k_eff, _k_skip, _dense_above)
            _d128_q_had, _d128_w_f32, _d128_pp, _d128_cpt = _prep_d128_int4_inputs(
                iq,
                iw,
                _rpi_i32,
                _eff_rsl_i32,
                _tl_i32,
                req_to_token,
                _k_skip,
                q_per_req,
                score_stride,
                q_had_buf=_STATE._d128_q_had_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
                build_compact_pt=True,
            )
            launch_d128_r2_int4_p64_score(
                _d128_q_had,
                _d128_w_f32,
                ik_pool,
                ik_scale_pool,
                _tl_i32,
                _d128_pp,
                _d128_cpt,
                sc_bf16,
                chunk_max_f32=None,
                req_pool_indices=_rpi_i32,
                req_to_token=req_to_token,
                per_group_k=bool(per_group_k),
                sink_tokens=int(sink_tokens),
                local_window=int(local_window),
                act_mode=int(act_mode),
                slice_id=0,
                num_slices=1,
                max_ctas=_resolve_d128_int4_ctas(sliced=False),
            )
        elif use_d32_serial:
            _q_mul = _resolve_d32_int4_scale(k_int4_scale)
            _rpi_i32 = _as_i32_contig(req_pool_indices)
            _rsl_i32 = _as_i32_contig(raw_seq_lens)
            _tl_i32 = _as_i32_contig(total_lens)
            _eff_rsl_i32 = _mask_dense_bypass_rsl_i32(_rsl_i32, _tl_i32, k_eff, _k_skip, _dense_above)
            _q_h, _w_f32, _pp, _r_pad = _prep_d32_cuda_inputs_cached(
                iq,
                iw,
                _eff_rsl_i32,
                _tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d32_q_h_buf,
                w_f32_buf=_STATE._d32_w_f32_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            if _can_use_wgmma_v3_d32_int4(
                ik_is_d32_int4,
                d_dim,
                g_local,
                k_groups,
                has_inkling,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps,
            ):
                from sparseattn.decode.wgmma_p64_cuda import launch_wgmma_v3_score

                _cpt = _STATE.get_or_build_step_compact_page_table(
                    _rpi_i32, _pp, req_to_token, (score_stride + 63) // 64
                )
                launch_wgmma_v3_score(
                    _q_h,
                    _w_f32,
                    ik_pool,
                    None,
                    _rpi_i32,
                    _tl_i32,
                    _pp,
                    req_to_token,
                    sc_bf16.view(bs, score_stride),
                    sm_f32.view(bs, sample_stride),
                    bs,
                    score_stride,
                    sample_stride,
                    sink_tokens,
                    local_window,
                    0,
                    1,
                    _r_pad,
                    q_per_req,
                    d_dim=32,
                    is_int4=True,
                    use_k_scale=False,
                    act_lse=(int(act_mode) == 4),
                    r_act=r_heads,
                    grid_ctas=_resolve_wgmma_v3_ctas(sliced=False),
                    compact_page_table=_cpt,
                )
            else:
                from sparseattn.decode.d32_p64_cuda import launch_d32_cuda_score

                launch_d32_cuda_score(
                    _q_h,
                    _w_f32,
                    ik_pool,
                    None,
                    _rpi_i32,
                    _tl_i32,
                    _pp,
                    req_to_token,
                    sc_bf16.view(bs, score_stride),
                    sm_f32.view(bs, sample_stride),
                    bs,
                    score_stride,
                    sample_stride,
                    sink_tokens,
                    local_window,
                    0,
                    1,
                    _r_pad,
                    q_per_req,
                    is_int4=True,
                    use_k_scale=False,
                    grid_ctas=_resolve_d32_cuda_ctas(sliced=False),
                    subpage_g=0,
                    use_f16_acc=_D32_ACC_FP16,
                    act_lse=(int(act_mode) == 4),
                    r_act=r_heads,
                )
        elif use_wgmma_d32_fp8_serial:
            from sparseattn.decode.wgmma_p64_cuda import launch_wgmma_v3_score

            _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
            _rpi_i32 = _as_i32_contig(req_pool_indices)
            _rsl_i32 = _as_i32_contig(raw_seq_lens)
            _tl_i32 = _as_i32_contig(total_lens)
            _eff_rsl_i32 = _mask_dense_bypass_rsl_i32(_rsl_i32, _tl_i32, k_eff, _k_skip, _dense_above)
            _q_h, _w_f32, _pp, _r_pad = _prep_d32_cuda_inputs_cached(
                iq,
                iw,
                _eff_rsl_i32,
                _tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d32_q_h_buf,
                w_f32_buf=_STATE._d32_w_f32_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            _cpt = _STATE.get_or_build_step_compact_page_table(
                _rpi_i32, _pp, req_to_token, (score_stride + 63) // 64
            )
            launch_wgmma_v3_score(
                _q_h,
                _w_f32,
                ik_pool,
                ik_sc_t,
                _rpi_i32,
                _tl_i32,
                _pp,
                req_to_token,
                sc_bf16.view(bs, score_stride),
                sm_f32.view(bs, sample_stride),
                bs,
                score_stride,
                sample_stride,
                sink_tokens,
                local_window,
                0,
                1,
                _r_pad,
                q_per_req,
                d_dim=32,
                is_int4=False,
                use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                act_mode=_sgl_act_mode_to_wgmma_fp8_act(act_mode),
                grid_ctas=_resolve_wgmma_v3_ctas(sliced=False),
                compact_page_table=_cpt,
            )
        elif _USE_W7_BALANCED:
            w7_block_s = _resolve_w7_block_s(d_dim)
            if (score_stride % w7_block_s) != 0:
                w7_block_s = 128
            w7_stages = _resolve_w7_num_stages(w7_block_s)
            if precomputed_tile_prefix is not None and int(precomputed_tile_prefix.shape[0]) >= (bs + 1) and w7_block_s == _resolve_w7_block_s(_STATE.key_dim):
                tile_prefix = precomputed_tile_prefix[: bs + 1]
            else:
                active_m = (raw_seq_lens > 0) & (total_lens > _k_skip)
                if _dense_above > 0:
                    active_m = active_m & (total_lens < _dense_above)
                nt_v = torch.where(active_m, (total_lens.to(torch.int32) + (w7_block_s - 1)) // w7_block_s, 0)
                tile_prefix = torch.zeros((bs + 1,), dtype=torch.int32, device=iq.device)
                tile_prefix[1:] = torch.cumsum(nt_v, dim=0, dtype=torch.int32)
            w7_ctas = max(1, _W7_TARGET_CTAS // max(1, g_local))
            if _can_use_wgmma_v3_d16_fp8(
                ik_is_fp8,
                ik_is_d32_int4,
                d_dim,
                g_local,
                k_groups,
                has_inkling,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps,
            ):
                from sparseattn.decode.wgmma_p64_cuda import launch_wgmma_v3_score

                _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
                _rpi_i32 = _as_i32_contig(req_pool_indices)
                _rsl_i32 = _as_i32_contig(raw_seq_lens)
                _tl_i32 = _as_i32_contig(total_lens)
                _eff_rsl_i32 = _mask_dense_bypass_rsl_i32(_rsl_i32, _tl_i32, k_eff, _k_skip, _dense_above)
                _q_h, _w_h, _pp, _r_pad = _prep_d16_cuda_inputs_cached(
                    iq,
                    iw,
                    _eff_rsl_i32,
                    _tl_i32,
                    _k_skip,
                    q_per_req,
                    r_heads,
                    q_mul=_q_mul,
                    q_h_buf=_STATE._d16_q_h_buf,
                    w_h_buf=_STATE._d16_w_h_buf,
                    precomputed_page_prefix=precomputed_page_prefix,
                    precomputed_page_prefix_k=precomputed_page_prefix_k,
                )
                _cpt = _STATE.get_or_build_step_compact_page_table(
                    _rpi_i32, _pp, req_to_token, (score_stride + 63) // 64
                )
                launch_wgmma_v3_score(
                    _q_h,
                    _w_h,
                    ik_pool,
                    ik_sc_t,
                    _rpi_i32,
                    _tl_i32,
                    _pp,
                    req_to_token,
                    sc_bf16.view(bs, score_stride),
                    sm_f32.view(bs, sample_stride),
                    bs,
                    score_stride,
                    sample_stride,
                    sink_tokens,
                    local_window,
                    0,
                    1,
                    _r_pad,
                    q_per_req,
                    d_dim=16,
                    is_int4=False,
                    use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                    grid_ctas=_resolve_wgmma_v3_ctas(sliced=False),
                    compact_page_table=_cpt,
                )
            elif _can_use_d16_cuda(
                ik_is_fp8,
                d_dim,
                g_local,
                k_groups,
                has_inkling,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps,
            ):
                from sparseattn.decode.d16_p64_cuda import launch_d16_cuda_score

                _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
                _rpi_i32 = _as_i32_contig(req_pool_indices)
                _rsl_i32 = _as_i32_contig(raw_seq_lens)
                _tl_i32 = _as_i32_contig(total_lens)
                _eff_rsl_i32 = _mask_dense_bypass_rsl_i32(_rsl_i32, _tl_i32, k_eff, _k_skip, _dense_above)
                _q_h, _w_h, _pp, _r_pad = _prep_d16_cuda_inputs_cached(
                    iq,
                    iw,
                    _eff_rsl_i32,
                    _tl_i32,
                    _k_skip,
                    q_per_req,
                    r_heads,
                    q_mul=_q_mul,
                    q_h_buf=_STATE._d16_q_h_buf,
                    w_h_buf=_STATE._d16_w_h_buf,
                    precomputed_page_prefix=precomputed_page_prefix,
                    precomputed_page_prefix_k=precomputed_page_prefix_k,
                )
                launch_d16_cuda_score(
                    _q_h, _w_h, ik_pool, ik_sc_t, _rpi_i32, _tl_i32, _pp,
                    req_to_token, sc_bf16, sm_f32, bs, score_stride, sample_stride,
                    sink_tokens, local_window, 0, 1, _r_pad, q_per_req,
                    use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                    grid_ctas=_resolve_d16_cuda_ctas(sliced=False),
                )
            elif _should_use_w7_qloop(ik_is_fp8, q_per_req, r_heads, int(act_mode), d_dim):
                _w7_cpt = None
                if _ps == 64 and _dense_above <= 0 and (_FAST_MAP_POS or _W7_COMPACT_PT):
                    _rpi_i32 = _as_i32_contig(req_pool_indices)
                    _rsl_i32 = _as_i32_contig(raw_seq_lens)
                    _tl_i32 = _as_i32_contig(total_lens)
                    _eff_rsl_i32 = _mask_dense_bypass_rsl_i32(_rsl_i32, _tl_i32, k_eff, _k_skip, _dense_above)
                    _w7_pp = _get_or_compute_w7_page_prefix(
                        _eff_rsl_i32, _tl_i32, _k_skip, precomputed_page_prefix, precomputed_page_prefix_k
                    )
                    _w7_cpt = _STATE.get_or_build_step_compact_page_table(
                        _rpi_i32, _w7_pp, req_to_token, (score_stride + 63) // 64
                    )
                _use_w7_cpt = bool(_W7_COMPACT_PT and _w7_cpt is not None)
                q_fp8_t, scw, r_pad = _prequant_w7_q_fp8(iq, iw, int(act_mode))
                _w7_inkling_score_qloop_fp8_kernel[(w7_ctas, g_local)](
                    q_fp8_t,
                    scw,
                    ink_bias,
                    ik_pool,
                    ik_sc_t,
                    req_pool_indices,
                    total_lens,
                    tile_prefix,
                    req_to_token,
                    sc_bf16,
                    sm_f32,
                    req_to_token.stride(0),
                    score_stride,
                    sample_stride,
                    bs,
                    0,
                    1,
                    SINK_TOKENS=sink_tokens,
                    LOCAL_WINDOW=local_window,
                    EXTENT=extent,
                    HAS_INKLING=has_inkling,
                    ACT_MODE=int(act_mode),
                    PER_GROUP_K=bool(per_group_k),
                    K_GROUPS=int(k_groups),
                    Q_PER_REQ=q_per_req,
                    G_LOCAL=g_local,
                    R_HEADS=r_heads,
                    R_PAD=r_pad,
                    D=d_dim,
                    BLOCK_S=w7_block_s,
                    NUM_CTAS=w7_ctas,
                    CHUNK_MAX_OUT=sm_f32,
                    COMPACT_PT=(_w7_cpt if _use_w7_cpt else req_to_token),
                    CHUNK_STRIDE=0,
                    PT_STRIDE=(int(_w7_cpt.stride(0)) if _use_w7_cpt else 0),
                    HAS_CHUNK_MAX=False,
                    CHUNK_G=16,
                    USE_COMPACT_PT=_use_w7_cpt,
                    num_warps=4,
                    num_stages=w7_stages,
                )
            else:
                _w7_cpt = None
                if _ps == 64 and _dense_above <= 0 and (_FAST_MAP_POS or _W7_COMPACT_PT):
                    _rpi_i32 = _as_i32_contig(req_pool_indices)
                    _rsl_i32 = _as_i32_contig(raw_seq_lens)
                    _tl_i32 = _as_i32_contig(total_lens)
                    _eff_rsl_i32 = _mask_dense_bypass_rsl_i32(_rsl_i32, _tl_i32, k_eff, _k_skip, _dense_above)
                    _w7_pp = _get_or_compute_w7_page_prefix(
                        _eff_rsl_i32, _tl_i32, _k_skip, precomputed_page_prefix, precomputed_page_prefix_k
                    )
                    _w7_cpt = _STATE.get_or_build_step_compact_page_table(
                        _rpi_i32, _w7_pp, req_to_token, (score_stride + 63) // 64
                    )
                _use_w7_cpt = bool(_W7_COMPACT_PT and _w7_cpt is not None)
                _w7_inkling_score_balanced_fp8_kernel[(w7_ctas, g_local)](
                    iq,
                    iw,
                    ink_bias,
                    ik_pool,
                    ik_sc_t,
                    req_pool_indices,
                    total_lens,
                    tile_prefix,
                    req_to_token,
                    sc_bf16,
                    sm_f32,
                    req_to_token.stride(0),
                    score_stride,
                    sample_stride,
                    bs,
                    0,
                    1,
                    SINK_TOKENS=sink_tokens,
                    LOCAL_WINDOW=local_window,
                    EXTENT=extent,
                    HAS_INKLING=has_inkling,
                    ACT_MODE=int(act_mode),
                    PER_GROUP_K=bool(per_group_k),
                    K_GROUPS=int(k_groups),
                    IK_FP8=ik_is_fp8,
                    USE_FP8_TC=bool(_USE_W6_FP8_TC and int(d_dim) >= 32),
                    Q_PER_REQ=q_per_req,
                    G_LOCAL=g_local,
                    R_HEADS=r_heads,
                    D=d_dim,
                    BLOCK_S=w7_block_s,
                    NUM_CTAS=w7_ctas,
                    BLOCK_QR=block_qr,
                    CHUNK_MAX_OUT=sm_f32,
                    COMPACT_PT=(_w7_cpt if _use_w7_cpt else req_to_token),
                    CHUNK_STRIDE=0,
                    PT_STRIDE=(int(_w7_cpt.stride(0)) if _use_w7_cpt else 0),
                    HAS_CHUNK_MAX=False,
                    CHUNK_G=16,
                    USE_COMPACT_PT=_use_w7_cpt,
                    num_warps=_W6_NUM_WARPS,
                    num_stages=w7_stages,
                )
        elif _USE_W6_PERSISTENT:
            n_split = max(4, min(128, triton.cdiv(_W6_TARGET_CTAS, max(1, bs * g_local))))
            _w6_inkling_score_persistent_fp8_kernel[(n_split, bs * g_local)](
                iq,
                iw,
                ink_bias,
                ik_pool,
                ik_sc_t,
                req_pool_indices,
                raw_seq_lens,
                total_lens,
                req_to_token,
                sc_bf16,
                sm_f32,
                req_to_token.stride(0),
                score_stride,
                sample_stride,
                k_eff,
                SINK_TOKENS=sink_tokens,
                LOCAL_WINDOW=local_window,
                EXTENT=extent,
                HAS_INKLING=has_inkling,
                ACT_MODE=int(act_mode),
                PER_GROUP_K=bool(per_group_k),
                K_GROUPS=int(k_groups),
                IK_FP8=ik_is_fp8,
                USE_FP8_TC=bool(_USE_W6_FP8_TC and int(d_dim) >= 32),
                Q_PER_REQ=q_per_req,
                G_LOCAL=g_local,
                R_HEADS=r_heads,
                D=d_dim,
                BLOCK_S=block_s,
                N_SPLIT=n_split,
                BLOCK_QR=block_qr,
                num_warps=_W6_NUM_WARPS,
                num_stages=3,
            )
        else:
            tiles_per_cta = 2
            _w5_inkling_score_tc_bf16_multitile_kernel[
                (triton.cdiv(score_stride, block_s * tiles_per_cta), bs * g_local)
            ](
                iq,
                iw,
                ink_bias,
                ik_pool,
                ik_sc_t,
                req_pool_indices,
                raw_seq_lens,
                total_lens,
                req_to_token,
                sc_bf16,
                sm_f32,
                req_to_token.stride(0),
                score_stride,
                sample_stride,
                k_eff,
                SINK_TOKENS=sink_tokens,
                LOCAL_WINDOW=local_window,
                EXTENT=extent,
                HAS_INKLING=has_inkling,
                ACT_MODE=int(act_mode),
                PER_GROUP_K=bool(per_group_k),
                K_GROUPS=int(k_groups),
                IK_FP8=ik_is_fp8,
                Q_PER_REQ=q_per_req,
                G_LOCAL=g_local,
                R_HEADS=r_heads,
                D=d_dim,
                BLOCK_S=block_s,
                TILES_PER_CTA=tiles_per_cta,
                BLOCK_QR=block_qr,
                num_warps=4,
                num_stages=2,
            )

        if precomputed_active_pos is not None:
            active_pos = precomputed_active_pos
        else:
            _w5_am = (raw_seq_lens > 0) & (total_lens > _k_skip)
            if _dense_above > 0:
                _w5_am = _w5_am & (total_lens < _dense_above)
            active_pos = torch.where(_w5_am, total_lens.to(torch.int64) - 1, -1).contiguous()
        _cursor_rsl = (
            torch.where(total_lens >= _dense_above, 0, raw_seq_lens).contiguous()
            if (cursor_state is not None and _dense_above > 0)
            else raw_seq_lens
        )
        if cursor_state is not None:
            cursor_state.apply_pre_topk_boost(
                sc_bf16,
                req_pool_indices,
                _cursor_rsl,
                total_lens,
                slot_id=cursor_slot_id,
                k_skip=_k_skip,
                sink_tokens=int(sink_tokens),
                local_window=int(local_window),
                q_per_req=int(q_per_req),
            )
        rows = bs * g_local
        nc, th, cp = fast_selector.sr_config(rows, g_local, k_eff)
        if score_stride > 131072 and nc < 2:
            nc = 2
        stream = torch.cuda.current_stream(iq.device).cuda_stream
        use_fast_smem_out = bool(
            _USE_SR3_FAST_OUT and g_local == 1 and sel_pos_i32_buf is not None and k_eff <= 65536
        )
        sm_ptr = 0 if (sm_f32 is None or use_d128_int4_serial) else sm_f32.data_ptr()
        sm_stride = 0 if sm_ptr == 0 else sample_stride
        if use_fast_smem_out:
            sel_pos_out = sel_pos_i32_buf[:bs]
            if _SR3_NC_OVERRIDE > 0:
                nc = _SR3_NC_OVERRIDE
                th = _SR3_TH_OVERRIDE if _SR3_TH_OVERRIDE > 0 else (1024 if nc == 1 else 512)
                cp = _SR3_CAP_OVERRIDE if _SR3_CAP_OVERRIDE > 0 else (6144 if nc == 1 else min(cp, 4096))
            elif score_stride >= 131072:
                nc = 8 if bs <= _SR3_NC8_MAX_BS else 4
                th = 512
                cp = min(cp, 4096)
            rc = fast_selector.lib.fast_paged_sr_dtype_launch(
                sc_bf16.data_ptr(),
                1,
                sm_ptr,
                active_pos.data_ptr(),
                sel_pos_out.data_ptr(),  # paged_out != 0, ids_out == 0, kv_cap == 0 -> fast_smem_out!
                0,
                rows,
                1,
                score_stride,
                sm_stride,
                score_stride,
                k_eff,
                0,
                nc,
                th,
                cp,
                _SR3_PDL_INT,
                ctypes.c_void_p(stream),
            )
        else:
            sel_pos_out = sel_pos_buf[:bs]
            rc = fast_selector.lib.fast_paged_sr_dtype_launch(
                sc_bf16.data_ptr(),
                1,
                sm_ptr,
                active_pos.data_ptr(),
                0,
                sel_pos_out.data_ptr(),
                rows,
                g_local,
                score_stride,
                sm_stride,
                score_stride,
                k_eff,
                score_stride,
                nc,
                th,
                cp,
                _SR3_PDL_INT,
                ctypes.c_void_p(stream),
            )
        if rc != 0:
            raise RuntimeError(f"fast_paged_sr_dtype_launch failed with cudaError={rc}")

        block_k = 512 if k_eff >= 512 else 128
        _fast_cpt = (
            getattr(_STATE, "_step_compact_page_table", None)
            if (_FAST_MAP_POS and _dense_above <= 0 and g_local == 1 and int(getattr(_STATE, "page_size", 0)) == 64)
            else None
        )
        if _fast_cpt is not None:
            from sparseattn.decode.wgmma_p64_cuda import launch_map_pos_compact_pt

            launch_map_pos_compact_pt(
                sel_pos_out,
                req_pool_indices,
                raw_seq_lens,
                total_lens,
                req_to_token,
                _fast_cpt,
                sel_packed_out,
                req_pack_t,
                req_vlen_t,
                bs=bs,
                k_eff=k_eff,
                kv_pool_slots=int(ik_pool.shape[0]),
                max_reqs_cap=max_reqs_cap,
                save_req_pool=save_req_pool,
                k_skip=_k_skip if _k_skip > k_eff else 0,
            )
            if cursor_state is not None:
                cursor_state.restore_and_extract_seeds(
                    sc_bf16,
                    sel_packed_out,
                    req_pool_indices,
                    _cursor_rsl,
                    total_lens,
                    slot_id=cursor_slot_id,
                    k_skip=_k_skip,
                    sink_tokens=int(sink_tokens),
                    local_window=int(local_window),
                    q_per_req=int(q_per_req),
                )
            return sel_packed_out
        _map_sgl_pos_to_packed_slot_pos_kernel[(triton.cdiv(k_eff, block_k), bs * g_local)](
            sel_pos_out,
            req_pool_indices,
            raw_seq_lens,
            total_lens,
            req_to_token,
            sel_packed_out,
            req_pack_t,
            req_vlen_t,
            req_to_token.stride(0),
            max_reqs_cap,
            g_local,
            k_eff,
            RTT_MAX_REQS=int(req_to_token.shape[0]),
            RTT_COLS=int(req_to_token.shape[1]),
            KV_POOL_SLOTS=int(ik_pool.shape[0]),
            SAVE_REQ_POOL=save_req_pool,
            BLOCK_K=block_k,
            K_SKIP=_k_skip if _k_skip > k_eff else 0,
            DENSE_ABOVE_LEN=_dense_above,
            num_warps=4,
        )
        if cursor_state is not None:
            cursor_state.restore_and_extract_seeds(
                sc_bf16,
                sel_packed_out,
                req_pool_indices,
                _cursor_rsl,
                total_lens,
                slot_id=cursor_slot_id,
                k_skip=_k_skip,
                sink_tokens=int(sink_tokens),
                local_window=int(local_window),
                q_per_req=int(q_per_req),
            )
        return sel_packed_out

    has_inkling = (ir is not None) and (rel_table is not None)
    if has_inkling:
        extent = int(rel_table.shape[2])
        ir_f32 = ir if ir.dtype == torch.float32 else ir.float()
        ink_bias = torch.einsum("tqgr,gre->tqge", ir_f32.view(bs, q_per_req, g_local, -1), rel_table).reshape(
            bs * q_per_req, g_local, extent
        ).contiguous()
    else:
        extent = 1
        ink_bias = ik_pool

    _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
    _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
    scores = scores_buf[: bs * g_local * score_stride].view(bs, g_local, score_stride)
    if _USE_TC_SCORE and d_dim >= 16 and (r_heads & (r_heads - 1)) == 0 and m_qr <= 64:
        block_qr = max(16, triton.next_power_of_2(m_qr))
        _sgl_inkling_score_tc_multi_q_kernel[(score_stride // block_s, bs * g_local)](
            iq,
            iw,
            ink_bias,
            ik_pool,
            ik_sc_t,
            req_pool_indices,
            raw_seq_lens,
            total_lens,
            req_to_token,
            scores,
            req_to_token.stride(0),
            score_stride,
            k_eff,
            SINK_TOKENS=sink_tokens,
            LOCAL_WINDOW=local_window,
            EXTENT=extent,
            HAS_INKLING=has_inkling,
            ACT_MODE=int(act_mode),
            PER_GROUP_K=bool(per_group_k),
            K_GROUPS=int(k_groups),
            IK_FP8=ik_is_fp8,
            Q_PER_REQ=q_per_req,
            G_LOCAL=g_local,
            R_HEADS=r_heads,
            D=d_dim,
            BLOCK_S=block_s,
            BLOCK_QR=block_qr,
            num_warps=4,
        )
    else:
        _sgl_inkling_score_multi_q_kernel[(score_stride // block_s, bs * g_local)](
            iq,
            iw,
            ink_bias,
            ik_pool,
            ik_sc_t,
            req_pool_indices,
            raw_seq_lens,
            total_lens,
            req_to_token,
            scores,
            req_to_token.stride(0),
            score_stride,
            k_eff,
            SINK_TOKENS=sink_tokens,
            LOCAL_WINDOW=local_window,
            EXTENT=extent,
            HAS_INKLING=has_inkling,
            ACT_MODE=int(act_mode),
            PER_GROUP_K=bool(per_group_k),
            K_GROUPS=int(k_groups),
            IK_FP8=ik_is_fp8,
            Q_PER_REQ=q_per_req,
            G_LOCAL=g_local,
            R_HEADS=r_heads,
            D=d_dim,
            BLOCK_S=block_s,
            num_warps=4,
        )

    if precomputed_active_pos is not None:
        active_pos = precomputed_active_pos
    else:
        _leg_am = (raw_seq_lens > 0) & (total_lens > _k_skip)
        if _dense_above > 0:
            _leg_am = _leg_am & (total_lens < _dense_above)
        active_pos = torch.where(_leg_am, total_lens.to(torch.int64) - 1, -1).contiguous()
    _cursor_rsl = (
        torch.where(total_lens >= _dense_above, 0, raw_seq_lens).contiguous()
        if (cursor_state is not None and _dense_above > 0)
        else raw_seq_lens
    )
    if cursor_state is not None:
        cursor_state.apply_pre_topk_boost(
            scores,
            req_pool_indices,
            _cursor_rsl,
            total_lens,
            slot_id=cursor_slot_id,
            k_skip=_k_skip,
            sink_tokens=int(sink_tokens),
            local_window=int(local_window),
            q_per_req=int(q_per_req),
        )
    sel_pos = sel_pos_buf[:bs]

    rows = bs * g_local
    nc, th, cp = fast_selector.sr_config(rows, g_local, k_eff)
    if score_stride > 131072 and nc < 2:
        nc = 2
    stream = torch.cuda.current_stream(iq.device).cuda_stream
    rc = fast_selector.lib.fast_paged_sr_launch(
        scores.data_ptr(),
        active_pos.data_ptr(),
        0,
        sel_pos.data_ptr(),
        rows,
        g_local,
        score_stride,
        score_stride,
        k_eff,
        score_stride,
        nc,
        th,
        cp,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"fast_paged_sr_launch failed with cudaError={rc}")

    block_k = 128
    _map_sgl_pos_to_packed_slot_pos_kernel[(triton.cdiv(k_eff, block_k), bs * g_local)](
        sel_pos,
        req_pool_indices,
        raw_seq_lens,
        total_lens,
        req_to_token,
        sel_packed_out,
        req_pack_t,
        req_vlen_t,
        req_to_token.stride(0),
        max_reqs_cap,
        g_local,
        k_eff,
        RTT_MAX_REQS=int(req_to_token.shape[0]),
        RTT_COLS=int(req_to_token.shape[1]),
        KV_POOL_SLOTS=int(ik_pool.shape[0]),
        SAVE_REQ_POOL=save_req_pool,
        BLOCK_K=block_k,
        K_SKIP=_k_skip if _k_skip > k_eff else 0,
        DENSE_ABOVE_LEN=_dense_above,
        num_warps=4,
    )
    if cursor_state is not None:
        cursor_state.restore_and_extract_seeds(
            scores,
            sel_packed_out,
            req_pool_indices,
            _cursor_rsl,
            total_lens,
            slot_id=cursor_slot_id,
            k_skip=_k_skip,
            sink_tokens=int(sink_tokens),
            local_window=int(local_window),
            q_per_req=int(q_per_req),
        )
    return sel_packed_out


def prepare_sync_w7_job(
    iq: Tensor,
    iw: Tensor,
    ir: Optional[Tensor],
    rel_table: Optional[Tensor],
    ik_pool: Tensor,
    req_pool_indices: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    req_to_token: Tensor,
    sel_pos_buf: Optional[Tensor],
    sel_packed_out: Tensor,
    *,
    q_per_req: int,
    score_stride: int,
    k_budget: int,
    sink_tokens: int,
    local_window: int,
    fast_selector: Optional[object],
    scores_bf16_buf: Optional[Tensor],
    sample_f32_buf: Optional[Tensor],
    rel_table_bf16: Optional[Tensor] = None,
    rel_table_bf16_t: Optional[Tensor] = None,
    precomputed_active_pos: Optional[Tensor] = None,
    precomputed_tile_prefix: Optional[Tensor] = None,
    precomputed_page_prefix: Optional[Tensor] = None,
    precomputed_page_prefix_k: int = 0,
    sel_pos_i32_buf: Optional[Tensor] = None,
    req_last_pair_packed: Optional[Tensor] = None,
    req_last_pair_valid_len: Optional[Tensor] = None,
    act_mode: int = 0,
    per_group_k: bool = False,
    k_groups: int = 1,
    ik_scale_pool: Optional[Tensor] = None,
    subpage_scores_buf: Optional[Tensor] = None,
    subpage_q_h_buf: Optional[Tensor] = None,
    subpage_w_h_buf: Optional[Tensor] = None,
    subpage_page_prefix_buf: Optional[Tensor] = None,
    subpage_g: Optional[int] = None,
    c2f_chunk_max_buf: Optional[Tensor] = None,
    c2f_enabled: Optional[bool] = None,
    c2f_g: Optional[int] = None,
    c2f_cand: Optional[int] = None,
    c2f_pdl: Optional[bool] = None,
    k_int4_scale: float = 0.0,
    cursor_state: Optional[InductionCursorState] = None,
    cursor_slot_id: int = 0,
) -> dict:
    """Stage 0 (Prep) of P4_0 Sync-Only Sliced W7 / Subpage / C2F / D32-INT4 Indexer."""
    bs = int(total_lens.shape[0])
    g_local = int(iq.shape[1])
    r_heads = int(iq.shape[2])
    d_dim = int(iq.shape[3])
    k_eff = int(k_budget)
    ik_is_fp8 = ik_pool.dtype == torch.float8_e4m3fn
    ik_is_d32_int4 = _is_d32_int4_pool(ik_pool)
    ik_is_d128_int4 = _is_d128_int4_had_pool(ik_pool)
    if ik_is_d128_int4 and (ik_scale_pool is None or not _is_d128_int4_had_pool(ik_pool, ik_scale_pool)):
        raise ValueError(
            f"D=128 INT4 Hadamard pool requires matching float16 ik_scale_pool of shape "
            f"{tuple(ik_pool.shape[:2])}, got "
            f"{None if ik_scale_pool is None else (tuple(ik_scale_pool.shape), ik_scale_pool.dtype)}"
        )
    ik_sc_t = ik_scale_pool if (ik_is_fp8 and ik_scale_pool is not None) else iw
    has_inkling = (ir is not None) and (rel_table is not None or rel_table_bf16 is not None)

    eff_subpage_g = _SUBPAGE_G if subpage_g is None else int(subpage_g)
    use_subpage_cuda = _can_use_subpage_cuda(
        ik_is_fp8,
        d_dim,
        g_local,
        k_groups,
        has_inkling,
        int(act_mode),
        q_per_req,
        r_heads,
        k_eff,
        subpage_g=eff_subpage_g,
        page_size=int(getattr(_STATE, "page_size", 0)),
    )
    if use_subpage_cuda:
        if (
            sel_packed_out.dtype != torch.int64
            or not sel_packed_out.is_contiguous()
            or tuple(sel_packed_out.shape) != (bs, 1, k_eff)
        ):
            raise ValueError(
                f"Subpage topk gather requires contiguous int64 sel_packed_out of shape ({bs}, 1, {k_eff}), "
                f"got shape={tuple(sel_packed_out.shape)} dtype={sel_packed_out.dtype}"
            )
        sp_chunk_stride = _compute_subpage_chunk_stride(score_stride, eff_subpage_g)
        need_sp = bs * sp_chunk_stride
        sp_buf = subpage_scores_buf if subpage_scores_buf is not None else _STATE._subpage_scores_buf
        if sp_buf is not None and sp_buf.numel() >= need_sp and sp_buf.device == iq.device:
            sp_chunk_scores = sp_buf[:need_sp].view(bs, sp_chunk_stride)
        else:
            sp_chunk_scores = torch.full(
                (bs, sp_chunk_stride), -float("inf"), dtype=torch.float32, device=iq.device
            )
        _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
        _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
        _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
        rpi_i32 = _as_i32_contig(req_pool_indices)
        rsl_i32 = _as_i32_contig(raw_seq_lens)
        tl_i32 = _as_i32_contig(total_lens)
        eff_rsl_i32 = _mask_dense_bypass_rsl_i32(rsl_i32, tl_i32, k_eff, _k_skip, _dense_above)
        sp_q_h, sp_w_h, sp_page_prefix, sp_r_pad = _prep_subpage_inputs(
            iq,
            iw,
            eff_rsl_i32,
            tl_i32,
            _k_skip,
            q_per_req,
            r_heads,
            q_mul=_q_mul,
            q_h_buf=subpage_q_h_buf if subpage_q_h_buf is not None else _STATE._subpage_q_h_buf,
            w_h_buf=subpage_w_h_buf if subpage_w_h_buf is not None else _STATE._subpage_w_h_buf,
            page_prefix_buf=(
                subpage_page_prefix_buf
                if subpage_page_prefix_buf is not None
                else _STATE._subpage_page_prefix_buf
            ),
            precomputed_page_prefix=precomputed_page_prefix,
            precomputed_page_prefix_k=precomputed_page_prefix_k,
        )
        return {
            "iq": iq,
            "iw": iw,
            "use_subpage_cuda": True,
            "use_c2f_topk": False,
            "use_d32_int4": False,
            "use_d128_int4": False,
            "subpage_g": eff_subpage_g,
            "sp_chunk_scores": sp_chunk_scores,
            "sp_chunk_stride": sp_chunk_stride,
            "sp_q_h": sp_q_h,
            "sp_w_h": sp_w_h,
            "sp_page_prefix": sp_page_prefix,
            "sp_r_pad": sp_r_pad,
            "sp_rpi_i32": rpi_i32,
            "sp_rsl_i32": rsl_i32,
            "sp_eff_rsl_i32": eff_rsl_i32,
            "sp_tl_i32": tl_i32,
            "use_d16_cuda": False,
            "use_qloop": False,
            "ik_pool": ik_pool,
            "ik_sc_t": ik_sc_t,
            "req_pool_indices": req_pool_indices,
            "raw_seq_lens": raw_seq_lens,
            "total_lens": total_lens,
            "req_to_token": req_to_token,
            "sel_pos_buf": sel_pos_buf,
            "sel_pos_i32_buf": sel_pos_i32_buf,
            "sel_packed_out": sel_packed_out,
            "req_last_pair_packed": req_last_pair_packed,
            "req_last_pair_valid_len": req_last_pair_valid_len,
            "fast_selector": fast_selector,
            "bs": bs,
            "g_local": g_local,
            "r_heads": r_heads,
            "d_dim": d_dim,
            "q_per_req": q_per_req,
            "score_stride": score_stride,
            "sample_stride": 0,
            "k_eff": k_eff,
            "sink_tokens": sink_tokens,
            "local_window": local_window,
            "extent": 1,
            "has_inkling": False,
            "act_mode": int(act_mode),
            "per_group_k": bool(per_group_k),
            "k_groups": int(k_groups),
            "ik_is_fp8": ik_is_fp8,
            "ik_is_d32_int4": ik_is_d32_int4,
            "ik_is_d128_int4": ik_is_d128_int4,
        }

    eff_c2f_enabled = _C2F_TOPK if c2f_enabled is None else bool(c2f_enabled)
    eff_c2f_g = _C2F_G if c2f_g is None else int(c2f_g)
    eff_c2f_cand = _C2F_CAND if c2f_cand is None else int(c2f_cand)
    eff_c2f_pdl = _C2F_PDL if c2f_pdl is None else bool(c2f_pdl)
    use_c2f_topk = _can_use_c2f_topk(
        ik_is_fp8,
        d_dim,
        g_local,
        k_groups,
        has_inkling,
        int(act_mode),
        q_per_req,
        r_heads,
        k_eff,
        c2f_enabled=eff_c2f_enabled,
        c2f_g=eff_c2f_g,
        c2f_cand=eff_c2f_cand,
        subpage_g=eff_subpage_g,
        page_size=int(getattr(_STATE, "page_size", 0)),
        ik_is_d32_int4=ik_is_d32_int4,
        ik_is_d128_int4=ik_is_d128_int4,
        per_group_k=bool(per_group_k),
    )
    if use_c2f_topk:
        from sparseattn.decode.c2f_topk_cuda import compute_c2f_chunk_stride

        _ps_c2f = int(getattr(_STATE, "page_size", 0))
        use_d128_int4_c2f = (eff_c2f_g == 16) and _can_use_d128_int4_had(
            ik_is_d128_int4,
            d_dim,
            g_local,
            k_groups,
            bool(per_group_k),
            has_inkling,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps_c2f,
        )
        use_d32_c2f = (not use_d128_int4_c2f) and _can_use_d32_int4(
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps_c2f,
        )
        use_wgmma_d32_fp8_c2f = (not use_d128_int4_c2f) and (not use_d32_c2f) and (eff_c2f_g == 16) and _can_use_wgmma_v3_d32_fp8(
            ik_is_fp8,
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps_c2f,
        )
        if (
            sel_packed_out.dtype != torch.int64
            or not sel_packed_out.is_contiguous()
            or tuple(sel_packed_out.shape) != (bs, 1, k_eff)
        ):
            raise ValueError(
                f"C2F topk gather requires contiguous int64 sel_packed_out of shape ({bs}, 1, {k_eff}), "
                f"got shape={tuple(sel_packed_out.shape)} dtype={sel_packed_out.dtype}"
            )
        need_sc = bs * score_stride
        sc_buf = scores_bf16_buf if scores_bf16_buf is not None else _STATE._score_bf16_buf
        if sc_buf is not None and sc_buf.numel() >= need_sc and sc_buf.device == iq.device:
            sc_bf16 = sc_buf[:need_sc].view(bs, 1, score_stride)
        else:
            sc_bf16 = torch.full(
                (bs, 1, score_stride), -float("inf"), dtype=torch.bfloat16, device=iq.device
            )
        c2f_chunk_stride = compute_c2f_chunk_stride(score_stride, eff_c2f_g)
        need_c2f = bs * c2f_chunk_stride
        cm_buf = c2f_chunk_max_buf if c2f_chunk_max_buf is not None else _STATE._c2f_chunk_max_buf
        if cm_buf is not None and cm_buf.numel() >= need_c2f and cm_buf.device == iq.device:
            c2f_chunk_max = cm_buf[:need_c2f].view(bs, c2f_chunk_stride)
        else:
            c2f_chunk_max = torch.full(
                (bs, c2f_chunk_stride), -float("inf"), dtype=torch.float32, device=iq.device
            )
        _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
        _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
        rpi_i32 = _as_i32_contig(req_pool_indices)
        rsl_i32 = _as_i32_contig(raw_seq_lens)
        tl_i32 = _as_i32_contig(total_lens)
        eff_rsl_i32 = _mask_dense_bypass_rsl_i32(rsl_i32, tl_i32, k_eff, _k_skip, _dense_above)
        if use_d128_int4_c2f:
            d128_q_had, d128_w_f32, d128_page_prefix, wgmma_compact_pt = _prep_d128_int4_inputs(
                iq,
                iw,
                rpi_i32,
                eff_rsl_i32,
                tl_i32,
                req_to_token,
                _k_skip,
                q_per_req,
                score_stride,
                q_had_buf=_STATE._d128_q_had_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
                build_compact_pt=True,
            )
            return {
                "iq": iq,
                "iw": iw,
                "use_subpage_cuda": False,
                "use_c2f_topk": True,
                "use_w7_c2f": False,
                "use_wgmma_v3": False,
                "wgmma_mode": "",
                "wgmma_compact_pt": wgmma_compact_pt,
                "use_d32_int4": False,
                "use_d128_int4": True,
                "use_d16_cuda": False,
                "c2f_chunk_max": c2f_chunk_max,
                "c2f_chunk_stride": c2f_chunk_stride,
                "c2f_g": eff_c2f_g,
                "c2f_cand": eff_c2f_cand,
                "c2f_pdl": eff_c2f_pdl,
                "c2f_rpi_i32": rpi_i32,
                "c2f_rsl_i32": rsl_i32,
                "c2f_eff_rsl_i32": eff_rsl_i32,
                "c2f_tl_i32": tl_i32,
                "d128_q_had": d128_q_had,
                "d128_w_f32": d128_w_f32,
                "d128_page_prefix": d128_page_prefix,
                "d128_rpi_i32": rpi_i32,
                "d128_tl_i32": tl_i32,
                "use_qloop": False,
                "ik_pool": ik_pool,
                "ik_scale_pool": ik_scale_pool,
                "ik_sc_t": ik_sc_t,
                "req_pool_indices": req_pool_indices,
                "raw_seq_lens": raw_seq_lens,
                "total_lens": total_lens,
                "req_to_token": req_to_token,
                "sc_bf16": sc_bf16,
                "sm_f32": None,
                "sel_pos_buf": sel_pos_buf,
                "sel_pos_i32_buf": sel_pos_i32_buf,
                "sel_packed_out": sel_packed_out,
                "req_last_pair_packed": req_last_pair_packed,
                "req_last_pair_valid_len": req_last_pair_valid_len,
                "fast_selector": fast_selector,
                "bs": bs,
                "g_local": g_local,
                "r_heads": r_heads,
                "d_dim": d_dim,
                "q_per_req": q_per_req,
                "score_stride": score_stride,
                "sample_stride": 0,
                "k_eff": k_eff,
                "sink_tokens": sink_tokens,
                "local_window": local_window,
                "extent": 1,
                "has_inkling": False,
                "act_mode": int(act_mode),
                "per_group_k": bool(per_group_k),
                "k_groups": int(k_groups),
                "ik_is_fp8": ik_is_fp8,
                "ik_is_d32_int4": False,
                "ik_is_d128_int4": True,
                "cursor_state": cursor_state,
                "cursor_slot_id": int(cursor_slot_id),
            }
        elif use_d32_c2f or use_wgmma_d32_fp8_c2f:
            _q_mul = (
                _resolve_d32_int4_scale(k_int4_scale)
                if use_d32_c2f
                else (float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0)
            )
            d32_q_h, d32_w_f32, d32_page_prefix, d32_r_pad = _prep_d32_cuda_inputs_cached(
                iq,
                iw,
                eff_rsl_i32,
                tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d32_q_h_buf,
                w_f32_buf=_STATE._d32_w_f32_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            use_wgmma_v3 = False
            wgmma_mode = ""
            wgmma_compact_pt = None
            if use_wgmma_d32_fp8_c2f:
                use_wgmma_v3 = True
                wgmma_mode = "d32_fp8"
                wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
                    rpi_i32, d32_page_prefix, req_to_token, (score_stride + 63) // 64
                )
            elif eff_c2f_g == 16 and _can_use_wgmma_v3_d32_int4(
                ik_is_d32_int4,
                d_dim,
                g_local,
                k_groups,
                has_inkling,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps_c2f,
            ):
                use_wgmma_v3 = True
                wgmma_mode = "d32_int4"
                wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
                    rpi_i32, d32_page_prefix, req_to_token, (score_stride + 63) // 64
                )
            return {
                "iq": iq,
                "iw": iw,
                "use_subpage_cuda": False,
                "use_c2f_topk": True,
                "use_wgmma_v3": use_wgmma_v3,
                "wgmma_mode": wgmma_mode,
                "wgmma_compact_pt": wgmma_compact_pt,
                "use_d32_int4": use_d32_c2f,
                "use_d16_cuda": False,
                "c2f_chunk_max": c2f_chunk_max,
                "c2f_chunk_stride": c2f_chunk_stride,
                "c2f_g": eff_c2f_g,
                "c2f_cand": eff_c2f_cand,
                "c2f_pdl": eff_c2f_pdl,
                "d32_q_h": d32_q_h,
                "d32_w_f32": d32_w_f32,
                "d32_page_prefix": d32_page_prefix,
                "d32_r_pad": d32_r_pad,
                "d32_rpi_i32": rpi_i32,
                "d32_rsl_i32": rsl_i32,
                "d32_eff_rsl_i32": eff_rsl_i32,
                "d32_tl_i32": tl_i32,
                "use_qloop": False,
                "ik_pool": ik_pool,
                "ik_sc_t": ik_sc_t,
                "req_pool_indices": req_pool_indices,
                "raw_seq_lens": raw_seq_lens,
                "total_lens": total_lens,
                "req_to_token": req_to_token,
                "sc_bf16": sc_bf16,
                "sm_f32": None,
                "sel_pos_buf": sel_pos_buf,
                "sel_pos_i32_buf": sel_pos_i32_buf,
                "sel_packed_out": sel_packed_out,
                "req_last_pair_packed": req_last_pair_packed,
                "req_last_pair_valid_len": req_last_pair_valid_len,
                "fast_selector": fast_selector,
                "bs": bs,
                "g_local": g_local,
                "r_heads": r_heads,
                "d_dim": d_dim,
                "q_per_req": q_per_req,
                "score_stride": score_stride,
                "sample_stride": 0,
                "k_eff": k_eff,
                "sink_tokens": sink_tokens,
                "local_window": local_window,
                "extent": 1,
                "has_inkling": False,
                "act_mode": int(act_mode),
                "per_group_k": bool(per_group_k),
                "k_groups": int(k_groups),
                "ik_is_fp8": ik_is_fp8,
                "ik_is_d32_int4": use_d32_c2f,
                "cursor_state": cursor_state,
                "cursor_slot_id": int(cursor_slot_id),
            }
        elif (
            (
                eff_c2f_g == 16
                and _can_use_wgmma_v3_d16_fp8(
                    ik_is_fp8,
                    ik_is_d32_int4,
                    d_dim,
                    g_local,
                    k_groups,
                    has_inkling,
                    int(act_mode),
                    q_per_req,
                    r_heads,
                    page_size=_ps_c2f,
                )
            )
            or _can_use_d16_cuda(
                ik_is_fp8,
                d_dim,
                g_local,
                k_groups,
                has_inkling,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps_c2f,
            )
        ):
            _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
            d16_q_h, d16_w_h, d16_page_prefix, d16_r_pad = _prep_d16_cuda_inputs_cached(
                iq,
                iw,
                eff_rsl_i32,
                tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d16_q_h_buf,
                w_h_buf=_STATE._d16_w_h_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            use_wgmma_v3 = False
            wgmma_mode = ""
            wgmma_compact_pt = None
            if eff_c2f_g == 16 and _can_use_wgmma_v3_d16_fp8(
                ik_is_fp8,
                ik_is_d32_int4,
                d_dim,
                g_local,
                k_groups,
                has_inkling,
                int(act_mode),
                q_per_req,
                r_heads,
                page_size=_ps_c2f,
            ):
                use_wgmma_v3 = True
                wgmma_mode = "d16_fp8"
                wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
                    rpi_i32, d16_page_prefix, req_to_token, (score_stride + 63) // 64
                )
            return {
                "iq": iq,
                "iw": iw,
                "use_subpage_cuda": False,
                "use_c2f_topk": True,
                "use_wgmma_v3": use_wgmma_v3,
                "wgmma_mode": wgmma_mode,
                "wgmma_compact_pt": wgmma_compact_pt,
                "use_d32_int4": False,
                "use_d16_cuda": True,
                "c2f_chunk_max": c2f_chunk_max,
                "c2f_chunk_stride": c2f_chunk_stride,
                "c2f_g": eff_c2f_g,
                "c2f_cand": eff_c2f_cand,
                "c2f_pdl": eff_c2f_pdl,
                "d16_q_h": d16_q_h,
                "d16_w_h": d16_w_h,
                "d16_page_prefix": d16_page_prefix,
                "d16_r_pad": d16_r_pad,
                "d16_rpi_i32": rpi_i32,
                "d16_rsl_i32": rsl_i32,
                "d16_eff_rsl_i32": eff_rsl_i32,
                "d16_tl_i32": tl_i32,
                "use_qloop": False,
                "ik_pool": ik_pool,
                "ik_sc_t": ik_sc_t,
                "req_pool_indices": req_pool_indices,
                "raw_seq_lens": raw_seq_lens,
                "total_lens": total_lens,
                "req_to_token": req_to_token,
                "sc_bf16": sc_bf16,
                "sm_f32": None,
                "sel_pos_buf": sel_pos_buf,
                "sel_pos_i32_buf": sel_pos_i32_buf,
                "sel_packed_out": sel_packed_out,
                "req_last_pair_packed": req_last_pair_packed,
                "req_last_pair_valid_len": req_last_pair_valid_len,
                "fast_selector": fast_selector,
                "bs": bs,
                "g_local": g_local,
                "r_heads": r_heads,
                "d_dim": d_dim,
                "q_per_req": q_per_req,
                "score_stride": score_stride,
                "sample_stride": 0,
                "k_eff": k_eff,
                "sink_tokens": sink_tokens,
                "local_window": local_window,
                "extent": 1,
                "has_inkling": False,
                "act_mode": int(act_mode),
                "per_group_k": bool(per_group_k),
                "k_groups": int(k_groups),
                "ik_is_fp8": ik_is_fp8,
                "ik_is_d32_int4": False,
                "cursor_state": cursor_state,
                "cursor_slot_id": int(cursor_slot_id),
            }
        else:
            block_s = _resolve_w7_block_s(d_dim)
            if (score_stride % block_s) != 0 or (block_s % eff_c2f_g) != 0:
                block_s = 128
            m_qr = q_per_req * r_heads
            if has_inkling:
                ir_bf16 = ir if ir.dtype == torch.bfloat16 else ir.to(torch.bfloat16)
                rel_rank = int(ir_bf16.shape[-1])
                if g_local == 1 and rel_table_bf16_t is not None:
                    extent = int(rel_table_bf16_t.shape[0])
                    ink_bias = F.linear(ir_bf16.view(-1, rel_rank), rel_table_bf16_t).view(
                        bs * q_per_req, 1, extent
                    )
                else:
                    rt_bf16 = (
                        rel_table_bf16
                        if rel_table_bf16 is not None
                        else rel_table.to(dtype=torch.bfloat16).contiguous()
                    )
                    extent = int(rt_bf16.shape[2])
                    ink_bias = (
                        torch.bmm(
                            ir_bf16.view(bs * q_per_req, g_local, rel_rank).transpose(0, 1),
                            rt_bf16,
                        )
                        .transpose(0, 1)
                        .contiguous()
                    )
            else:
                extent = 1
                ink_bias = ik_pool
            block_qr = max(16, triton.next_power_of_2(m_qr))
            if (
                precomputed_tile_prefix is not None
                and int(precomputed_tile_prefix.shape[0]) >= (bs + 1)
                and block_s == _resolve_w7_block_s(_STATE.key_dim)
            ):
                tile_prefix = precomputed_tile_prefix[: bs + 1]
            else:
                active_m = (raw_seq_lens > 0) & (total_lens > _k_skip)
                if _dense_above > 0:
                    active_m = active_m & (total_lens < _dense_above)
                nt_v = torch.where(active_m, (total_lens.to(torch.int32) + (block_s - 1)) // block_s, 0)
                tile_prefix = torch.zeros((bs + 1,), dtype=torch.int32, device=iq.device)
                tile_prefix[1:] = torch.cumsum(nt_v, dim=0, dtype=torch.int32)
            use_qloop = _should_use_w7_qloop(ik_is_fp8, q_per_req, r_heads, int(act_mode), d_dim)
            if use_qloop:
                q_fp8_t, scw, r_pad = _prequant_w7_q_fp8(iq, iw, int(act_mode))
            else:
                q_fp8_t, scw, r_pad = None, None, 0
            wgmma_compact_pt = None
            if _ps_c2f == 64 and _dense_above <= 0:
                w7_pp = _get_or_compute_w7_page_prefix(
                    eff_rsl_i32,
                    tl_i32,
                    _k_skip,
                    precomputed_page_prefix=precomputed_page_prefix,
                    precomputed_page_prefix_k=precomputed_page_prefix_k,
                )
                wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
                    rpi_i32, w7_pp, req_to_token, (score_stride + 63) // 64
                )
            return {
                "iq": iq,
                "iw": iw,
                "use_subpage_cuda": False,
                "use_c2f_topk": True,
                "use_w7_c2f": True,
                "use_wgmma_v3": False,
                "wgmma_mode": "",
                "wgmma_compact_pt": wgmma_compact_pt,
                "use_d32_int4": False,
                "use_d16_cuda": False,
                "c2f_chunk_max": c2f_chunk_max,
                "c2f_chunk_stride": c2f_chunk_stride,
                "c2f_g": eff_c2f_g,
                "c2f_cand": eff_c2f_cand,
                "c2f_pdl": eff_c2f_pdl,
                "c2f_rpi_i32": rpi_i32,
                "c2f_rsl_i32": rsl_i32,
                "c2f_eff_rsl_i32": eff_rsl_i32,
                "c2f_tl_i32": tl_i32,
                "use_qloop": use_qloop,
                "q_fp8_t": q_fp8_t,
                "scw": scw,
                "r_pad": r_pad,
                "ink_bias": ink_bias,
                "ik_pool": ik_pool,
                "ik_sc_t": ik_sc_t,
                "req_pool_indices": req_pool_indices,
                "raw_seq_lens": raw_seq_lens,
                "total_lens": total_lens,
                "tile_prefix": tile_prefix,
                "req_to_token": req_to_token,
                "sc_bf16": sc_bf16,
                "sm_f32": None,
                "sel_pos_buf": sel_pos_buf,
                "sel_pos_i32_buf": sel_pos_i32_buf,
                "sel_packed_out": sel_packed_out,
                "req_last_pair_packed": req_last_pair_packed,
                "req_last_pair_valid_len": req_last_pair_valid_len,
                "fast_selector": fast_selector,
                "bs": bs,
                "g_local": g_local,
                "r_heads": r_heads,
                "d_dim": d_dim,
                "q_per_req": q_per_req,
                "score_stride": score_stride,
                "sample_stride": 0,
                "k_eff": k_eff,
                "sink_tokens": sink_tokens,
                "local_window": local_window,
                "extent": extent,
                "has_inkling": has_inkling,
                "act_mode": int(act_mode),
                "per_group_k": bool(per_group_k),
                "k_groups": int(k_groups),
                "ik_is_fp8": ik_is_fp8,
                "ik_is_d32_int4": False,
                "block_s": block_s,
                "num_stages": _resolve_w7_num_stages(block_s),
                "block_qr": block_qr,
                "cursor_state": cursor_state,
                "cursor_slot_id": int(cursor_slot_id),
            }

    block_s = _resolve_w7_block_s(d_dim)
    if (score_stride % block_s) != 0:
        block_s = 128
    m_qr = q_per_req * r_heads

    if has_inkling:
        ir_bf16 = ir if ir.dtype == torch.bfloat16 else ir.to(torch.bfloat16)
        rel_rank = int(ir_bf16.shape[-1])
        if g_local == 1 and rel_table_bf16_t is not None:
            extent = int(rel_table_bf16_t.shape[0])
            ink_bias = F.linear(ir_bf16.view(-1, rel_rank), rel_table_bf16_t).view(
                bs * q_per_req, 1, extent
            )
        else:
            rt_bf16 = (
                rel_table_bf16
                if rel_table_bf16 is not None
                else rel_table.to(dtype=torch.bfloat16).contiguous()
            )
            extent = int(rt_bf16.shape[2])
            ink_bias = (
                torch.bmm(
                    ir_bf16.view(bs * q_per_req, g_local, rel_rank).transpose(0, 1),
                    rt_bf16,
                )
                .transpose(0, 1)
                .contiguous()
            )
    else:
        extent = 1
        ink_bias = ik_pool

    _ps = int(getattr(_STATE, "page_size", 0))
    use_d128_int4 = _can_use_d128_int4_had(
        ik_is_d128_int4,
        d_dim,
        g_local,
        k_groups,
        bool(per_group_k),
        has_inkling,
        int(act_mode),
        q_per_req,
        r_heads,
        page_size=_ps,
    )
    if ik_is_d128_int4 and not use_d128_int4:
        raise ValueError(
            f"Packed D=128 INT4 Hadamard pool cannot fall back to Triton/D16 scorer in prepare_sync_w7_job "
            f"(ik_int4_had={_USE_IK_INT4_HAD or _parse_ik_int4_had_env()}, d_dim={d_dim}, g_local={g_local}, "
            f"k_groups={k_groups}, per_group_k={per_group_k}, act_mode={act_mode}, q_per_req={q_per_req}, "
            f"r_heads={r_heads}, page_size={_ps})"
        )

    sample_stride = 0 if use_d128_int4 else (score_stride // 128) * 8
    sc_bf16 = scores_bf16_buf[: bs * g_local * score_stride].view(bs, g_local, score_stride)
    sm_f32 = (
        None
        if (use_d128_int4 or sample_f32_buf is None)
        else sample_f32_buf[: bs * g_local * sample_stride].view(bs, g_local, sample_stride)
    )
    block_qr = max(16, triton.next_power_of_2(m_qr))

    _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
    _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
    if precomputed_tile_prefix is not None and int(precomputed_tile_prefix.shape[0]) >= (bs + 1) and block_s == _resolve_w7_block_s(_STATE.key_dim):
        tile_prefix = precomputed_tile_prefix[: bs + 1]
    else:
        active_m = (raw_seq_lens > 0) & (total_lens > _k_skip)
        if _dense_above > 0:
            active_m = active_m & (total_lens < _dense_above)
        nt_v = torch.where(active_m, (total_lens.to(torch.int32) + (block_s - 1)) // block_s, 0)
        tile_prefix = torch.zeros((bs + 1,), dtype=torch.int32, device=iq.device)
        tile_prefix[1:] = torch.cumsum(nt_v, dim=0, dtype=torch.int32)

    if precomputed_active_pos is not None:
        active_pos = precomputed_active_pos
    else:
        _sync_am = (raw_seq_lens > 0) & (total_lens > _k_skip)
        if _dense_above > 0:
            _sync_am = _sync_am & (total_lens < _dense_above)
        active_pos = torch.where(_sync_am, total_lens.to(torch.int64) - 1, -1).contiguous()
    use_d32_int4 = (not use_d128_int4) and _can_use_d32_int4(
        ik_is_d32_int4,
        d_dim,
        g_local,
        k_groups,
        has_inkling,
        int(act_mode),
        q_per_req,
        r_heads,
        page_size=_ps,
    )
    if ik_is_d32_int4 and not use_d32_int4:
        raise ValueError(
            f"Packed D=32 INT4 pool cannot fall back to Triton/D16 scorer in prepare_sync_w7_job "
            f"(use_d32_int4={_USE_D32_INT4}, d_dim={d_dim}, g_local={g_local}, k_groups={k_groups}, "
            f"act_mode={act_mode}, q_per_req={q_per_req}, r_heads={r_heads}, page_size={_ps})"
        )
    use_wgmma_v3 = False
    wgmma_mode = ""
    wgmma_compact_pt = None
    d128_q_had, d128_w_f32, d128_page_prefix = None, None, None
    d128_rpi_i32, d128_tl_i32 = None, None
    if use_d128_int4:
        d128_rpi_i32 = _as_i32_contig(req_pool_indices)
        d128_rsl_i32 = _as_i32_contig(raw_seq_lens)
        d128_tl_i32 = _as_i32_contig(total_lens)
        d128_eff_rsl_i32 = _mask_dense_bypass_rsl_i32(d128_rsl_i32, d128_tl_i32, k_eff, _k_skip, _dense_above)
        d128_q_had, d128_w_f32, d128_page_prefix, wgmma_compact_pt = _prep_d128_int4_inputs(
            iq,
            iw,
            d128_rpi_i32,
            d128_eff_rsl_i32,
            d128_tl_i32,
            req_to_token,
            _k_skip,
            q_per_req,
            score_stride,
            q_had_buf=_STATE._d128_q_had_buf,
            precomputed_page_prefix=precomputed_page_prefix,
            precomputed_page_prefix_k=precomputed_page_prefix_k,
            build_compact_pt=True,
        )
        d32_q_h, d32_w_f32, d32_page_prefix, d32_r_pad = None, None, None, 0
        d32_rpi_i32, d32_tl_i32 = None, None
        use_d16_cuda = False
        d16_q_h, d16_w_h, d16_page_prefix, d16_r_pad = None, None, None, 0
        d16_rpi_i32, d16_tl_i32 = None, None
        use_qloop = False
        q_fp8_t, scw, r_pad = None, None, 0
    elif use_d32_int4:
        _q_mul = _resolve_d32_int4_scale(k_int4_scale)
        d32_rpi_i32 = _as_i32_contig(req_pool_indices)
        d32_rsl_i32 = _as_i32_contig(raw_seq_lens)
        d32_tl_i32 = _as_i32_contig(total_lens)
        d32_eff_rsl_i32 = _mask_dense_bypass_rsl_i32(d32_rsl_i32, d32_tl_i32, k_eff, _k_skip, _dense_above)
        d32_q_h, d32_w_f32, d32_page_prefix, d32_r_pad = _prep_d32_cuda_inputs_cached(
            iq,
            iw,
            d32_eff_rsl_i32,
            d32_tl_i32,
            _k_skip,
            q_per_req,
            r_heads,
            q_mul=_q_mul,
            q_h_buf=_STATE._d32_q_h_buf,
            w_f32_buf=_STATE._d32_w_f32_buf,
            precomputed_page_prefix=precomputed_page_prefix,
            precomputed_page_prefix_k=precomputed_page_prefix_k,
        )
        if _can_use_wgmma_v3_d32_int4(
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps,
        ):
            use_wgmma_v3 = True
            wgmma_mode = "d32_int4"
            wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
                d32_rpi_i32, d32_page_prefix, req_to_token, (score_stride + 63) // 64
            )
        use_d16_cuda = False
        d16_q_h, d16_w_h, d16_page_prefix, d16_r_pad = None, None, None, 0
        d16_rpi_i32, d16_tl_i32 = None, None
        use_qloop = False
        q_fp8_t, scw, r_pad = None, None, 0
    elif _can_use_wgmma_v3_d32_fp8(
        ik_is_fp8,
        ik_is_d32_int4,
        d_dim,
        g_local,
        k_groups,
        has_inkling,
        int(act_mode),
        q_per_req,
        r_heads,
        page_size=_ps,
    ):
        _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
        d32_rpi_i32 = _as_i32_contig(req_pool_indices)
        d32_rsl_i32 = _as_i32_contig(raw_seq_lens)
        d32_tl_i32 = _as_i32_contig(total_lens)
        d32_eff_rsl_i32 = _mask_dense_bypass_rsl_i32(d32_rsl_i32, d32_tl_i32, k_eff, _k_skip, _dense_above)
        d32_q_h, d32_w_f32, d32_page_prefix, d32_r_pad = _prep_d32_cuda_inputs_cached(
            iq,
            iw,
            d32_eff_rsl_i32,
            d32_tl_i32,
            _k_skip,
            q_per_req,
            r_heads,
            q_mul=_q_mul,
            q_h_buf=_STATE._d32_q_h_buf,
            w_f32_buf=_STATE._d32_w_f32_buf,
            precomputed_page_prefix=precomputed_page_prefix,
            precomputed_page_prefix_k=precomputed_page_prefix_k,
        )
        use_wgmma_v3 = True
        wgmma_mode = "d32_fp8"
        wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
            d32_rpi_i32, d32_page_prefix, req_to_token, (score_stride + 63) // 64
        )
        use_d16_cuda = False
        d16_q_h, d16_w_h, d16_page_prefix, d16_r_pad = None, None, None, 0
        d16_rpi_i32, d16_tl_i32 = None, None
        use_qloop = False
        q_fp8_t, scw, r_pad = None, None, 0
    else:
        d32_q_h, d32_w_f32, d32_page_prefix, d32_r_pad = None, None, None, 0
        d32_rpi_i32, d32_tl_i32 = None, None
        use_wgmma_d16 = _can_use_wgmma_v3_d16_fp8(
            ik_is_fp8,
            ik_is_d32_int4,
            d_dim,
            g_local,
            k_groups,
            has_inkling,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps,
        )
        use_d16_cuda = use_wgmma_d16 or _can_use_d16_cuda(
            ik_is_fp8,
            d_dim,
            g_local,
            k_groups,
            has_inkling,
            int(act_mode),
            q_per_req,
            r_heads,
            page_size=_ps,
        )
        if use_d16_cuda:
            _q_mul = float(_IK_FP8_STATIC_SCALE) if _IK_FP8_STATIC_SCALE > 0.0 else 1.0
            d16_rpi_i32 = _as_i32_contig(req_pool_indices)
            d16_rsl_i32 = _as_i32_contig(raw_seq_lens)
            d16_tl_i32 = _as_i32_contig(total_lens)
            d16_eff_rsl_i32 = _mask_dense_bypass_rsl_i32(d16_rsl_i32, d16_tl_i32, k_eff, _k_skip, _dense_above)
            d16_q_h, d16_w_h, d16_page_prefix, d16_r_pad = _prep_d16_cuda_inputs_cached(
                iq,
                iw,
                d16_eff_rsl_i32,
                d16_tl_i32,
                _k_skip,
                q_per_req,
                r_heads,
                q_mul=_q_mul,
                q_h_buf=_STATE._d16_q_h_buf,
                w_h_buf=_STATE._d16_w_h_buf,
                precomputed_page_prefix=precomputed_page_prefix,
                precomputed_page_prefix_k=precomputed_page_prefix_k,
            )
            if use_wgmma_d16:
                use_wgmma_v3 = True
                wgmma_mode = "d16_fp8"
                wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
                    d16_rpi_i32, d16_page_prefix, req_to_token, (score_stride + 63) // 64
                )
            use_qloop = False
            q_fp8_t, scw, r_pad = None, None, 0
        else:
            d16_q_h, d16_w_h, d16_page_prefix, d16_r_pad = None, None, None, 0
            d16_rpi_i32, d16_tl_i32 = None, None
            use_qloop = _should_use_w7_qloop(ik_is_fp8, q_per_req, r_heads, int(act_mode), d_dim)
            if use_qloop:
                q_fp8_t, scw, r_pad = _prequant_w7_q_fp8(iq, iw, int(act_mode))
            else:
                q_fp8_t, scw, r_pad = None, None, 0
            if _ps == 64 and _dense_above <= 0 and (_FAST_MAP_POS or _W7_COMPACT_PT):
                w7_rpi_i32 = _as_i32_contig(req_pool_indices)
                w7_rsl_i32 = _as_i32_contig(raw_seq_lens)
                w7_tl_i32 = _as_i32_contig(total_lens)
                w7_eff_rsl_i32 = _mask_dense_bypass_rsl_i32(
                    w7_rsl_i32, w7_tl_i32, k_eff, _k_skip, _dense_above
                )
                w7_pp = _get_or_compute_w7_page_prefix(
                    w7_eff_rsl_i32,
                    w7_tl_i32,
                    _k_skip,
                    precomputed_page_prefix=precomputed_page_prefix,
                    precomputed_page_prefix_k=precomputed_page_prefix_k,
                )
                wgmma_compact_pt = _STATE.get_or_build_step_compact_page_table(
                    w7_rpi_i32, w7_pp, req_to_token, (score_stride + 63) // 64
                )
    return {
        "iq": iq,
        "iw": iw,
        "use_subpage_cuda": False,
        "use_c2f_topk": False,
        "use_wgmma_v3": use_wgmma_v3,
        "wgmma_mode": wgmma_mode,
        "wgmma_compact_pt": wgmma_compact_pt,
        "use_d32_int4": use_d32_int4,
        "use_d128_int4": use_d128_int4,
        "d128_q_had": d128_q_had,
        "d128_w_f32": d128_w_f32,
        "d128_page_prefix": d128_page_prefix,
        "d128_rpi_i32": d128_rpi_i32,
        "d128_tl_i32": d128_tl_i32,
        "d32_q_h": d32_q_h,
        "d32_w_f32": d32_w_f32,
        "d32_page_prefix": d32_page_prefix,
        "d32_r_pad": d32_r_pad,
        "d32_rpi_i32": d32_rpi_i32,
        "d32_tl_i32": d32_tl_i32,
        "use_d16_cuda": use_d16_cuda,
        "d16_q_h": d16_q_h,
        "d16_w_h": d16_w_h,
        "d16_page_prefix": d16_page_prefix,
        "d16_r_pad": d16_r_pad,
        "d16_rpi_i32": d16_rpi_i32,
        "d16_tl_i32": d16_tl_i32,
        "use_qloop": use_qloop,
        "q_fp8_t": q_fp8_t,
        "scw": scw,
        "r_pad": r_pad,
        "ink_bias": ink_bias,
        "ik_pool": ik_pool,
        "ik_scale_pool": ik_scale_pool,
        "ik_sc_t": ik_sc_t,
        "req_pool_indices": req_pool_indices,
        "raw_seq_lens": raw_seq_lens,
        "total_lens": total_lens,
        "tile_prefix": tile_prefix,
        "active_pos": active_pos,
        "req_to_token": req_to_token,
        "sc_bf16": sc_bf16,
        "sm_f32": sm_f32,
        "sel_pos_buf": sel_pos_buf,
        "sel_pos_i32_buf": sel_pos_i32_buf,
        "sel_packed_out": sel_packed_out,
        "req_last_pair_packed": req_last_pair_packed,
        "req_last_pair_valid_len": req_last_pair_valid_len,
        "fast_selector": fast_selector,
        "bs": bs,
        "g_local": g_local,
        "r_heads": r_heads,
        "d_dim": d_dim,
        "q_per_req": q_per_req,
        "score_stride": score_stride,
        "sample_stride": sample_stride,
        "k_eff": k_eff,
        "sink_tokens": sink_tokens,
        "local_window": local_window,
        "extent": extent,
        "has_inkling": has_inkling,
        "act_mode": int(act_mode),
        "per_group_k": bool(per_group_k),
        "k_groups": int(k_groups),
        "ik_is_fp8": ik_is_fp8,
        "ik_is_d32_int4": ik_is_d32_int4,
        "ik_is_d128_int4": ik_is_d128_int4,
        "block_s": block_s,
        "num_stages": _resolve_w7_num_stages(block_s),
        "block_qr": block_qr,
        "cursor_state": cursor_state,
        "cursor_slot_id": int(cursor_slot_id),
    }


def run_w7_score_slice(
    job: dict,
    slice_id: int,
    num_slices: int,
    slice_ctas: Optional[int] = None,
) -> None:
    """Execute one contiguous tile slice `[slice_id / num_slices]` of W7 / Subpage / C2F / WGMMA-v3 / D32-INT4 / D128-INT4 scoring."""
    if job.get("use_d128_int4"):
        from sparseattn.decode.hopper_d128_int4_cuda import launch_d128_r2_int4_p64_score

        is_c2f = bool(job.get("use_c2f_topk"))
        cm_t = (
            job["c2f_chunk_max"].view(int(job["bs"]), int(job["g_local"]), int(job["c2f_chunk_stride"]))
            if is_c2f
            else None
        )
        launch_d128_r2_int4_p64_score(
            job["d128_q_had"],
            job["d128_w_f32"],
            job["ik_pool"],
            job["ik_scale_pool"],
            job.get("d128_tl_i32", job["total_lens"]),
            job["d128_page_prefix"],
            job.get("wgmma_compact_pt"),
            job["sc_bf16"],
            chunk_max_f32=cm_t,
            req_pool_indices=job.get("d128_rpi_i32", job["req_pool_indices"]),
            req_to_token=job["req_to_token"],
            per_group_k=bool(job["per_group_k"]),
            sink_tokens=int(job["sink_tokens"]),
            local_window=int(job["local_window"]),
            act_mode=int(job["act_mode"]),
            slice_id=int(slice_id),
            num_slices=int(num_slices),
            max_ctas=_resolve_d128_int4_ctas(sliced=True, slice_ctas=slice_ctas),
        )
        return
    if job.get("use_subpage_cuda"):
        from sparseattn.decode.subpage_topk_cuda import launch_d16_subpage_score

        launch_d16_subpage_score(
            job["sp_q_h"],
            job["sp_w_h"],
            job["ik_pool"],
            job["ik_sc_t"],
            job["sp_rpi_i32"],
            job["sp_tl_i32"],
            job["sp_page_prefix"],
            job["req_to_token"],
            job["sp_chunk_scores"],
            job["bs"],
            job["sp_chunk_stride"],
            job["sink_tokens"],
            job["local_window"],
            job["sp_r_pad"],
            job["q_per_req"],
            chunk_g=int(job["subpage_g"]),
            use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
            slice_id=int(slice_id),
            num_slices=int(num_slices),
            grid_ctas=_resolve_subpage_ctas(sliced=True, slice_ctas=slice_ctas),
        )
        return
    if job.get("use_wgmma_v3"):
        from sparseattn.decode.wgmma_p64_cuda import launch_wgmma_v3_score

        bs = int(job["bs"])
        score_stride = int(job["score_stride"])
        is_c2f = bool(job.get("use_c2f_topk"))
        sample_stride = 0 if is_c2f else int(job["sample_stride"])
        sm_t = None if is_c2f else job["sm_f32"].view(bs, sample_stride)
        cm_t = job.get("c2f_chunk_max") if is_c2f else None
        cm_stride = int(job.get("c2f_chunk_stride", 0)) if is_c2f else 0
        cm_g = int(job.get("c2f_g", 16))
        wmode = str(job.get("wgmma_mode") or "")
        grid_ctas = _resolve_wgmma_v3_ctas(sliced=True, slice_ctas=slice_ctas)
        cpt = job.get("wgmma_compact_pt")
        _idx_sms = int(getattr(_STATE, "_idx_green_sms", 0)) or None
        if wmode == "d32_int4":
            launch_wgmma_v3_score(
                job["d32_q_h"],
                job["d32_w_f32"],
                job["ik_pool"],
                None,
                job.get("d32_rpi_i32", job["req_pool_indices"]),
                job.get("d32_tl_i32", job["total_lens"]),
                job["d32_page_prefix"],
                job["req_to_token"],
                job["sc_bf16"].view(bs, score_stride),
                sm_t,
                bs,
                score_stride,
                sample_stride,
                job["sink_tokens"],
                job["local_window"],
                int(slice_id),
                int(num_slices),
                job["d32_r_pad"],
                job["q_per_req"],
                d_dim=32,
                is_int4=True,
                use_k_scale=False,
                act_lse=(int(job["act_mode"]) == 4),
                r_act=int(job["r_heads"]),
                grid_ctas=grid_ctas,
                compact_page_table=cpt,
                num_sms=_idx_sms,
                chunk_max_out=cm_t,
                chunk_max_stride=cm_stride,
                chunk_max_g=cm_g,
            )
            return
        if wmode == "d32_fp8":
            launch_wgmma_v3_score(
                job["d32_q_h"],
                job["d32_w_f32"],
                job["ik_pool"],
                job["ik_sc_t"],
                job.get("d32_rpi_i32", job["req_pool_indices"]),
                job.get("d32_tl_i32", job["total_lens"]),
                job["d32_page_prefix"],
                job["req_to_token"],
                job["sc_bf16"].view(bs, score_stride),
                sm_t,
                bs,
                score_stride,
                sample_stride,
                job["sink_tokens"],
                job["local_window"],
                int(slice_id),
                int(num_slices),
                job["d32_r_pad"],
                job["q_per_req"],
                d_dim=32,
                is_int4=False,
                use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                act_mode=_sgl_act_mode_to_wgmma_fp8_act(job.get("act_mode", 0)),
                grid_ctas=grid_ctas,
                compact_page_table=cpt,
                num_sms=_idx_sms,
                chunk_max_out=cm_t,
                chunk_max_stride=cm_stride,
                chunk_max_g=cm_g,
            )
            return
        if wmode == "d16_fp8":
            launch_wgmma_v3_score(
                job["d16_q_h"],
                job["d16_w_h"],
                job["ik_pool"],
                job["ik_sc_t"],
                job.get("d16_rpi_i32", job["req_pool_indices"]),
                job.get("d16_tl_i32", job["total_lens"]),
                job["d16_page_prefix"],
                job["req_to_token"],
                job["sc_bf16"].view(bs, score_stride),
                sm_t,
                bs,
                score_stride,
                sample_stride,
                job["sink_tokens"],
                job["local_window"],
                int(slice_id),
                int(num_slices),
                job["d16_r_pad"],
                job["q_per_req"],
                d_dim=16,
                is_int4=False,
                use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                grid_ctas=grid_ctas,
                compact_page_table=cpt,
                num_sms=_idx_sms,
                chunk_max_out=cm_t,
                chunk_max_stride=cm_stride,
                chunk_max_g=cm_g,
            )
            return
    if job.get("use_d32_int4"):
        from sparseattn.decode.d32_p64_cuda import launch_d32_cuda_score

        bs = int(job["bs"])
        score_stride = int(job["score_stride"])
        act_lse = int(job["act_mode"]) == 4
        r_act = int(job["r_heads"])
        if job.get("use_c2f_topk"):
            launch_d32_cuda_score(
                job["d32_q_h"],
                job["d32_w_f32"],
                job["ik_pool"],
                None,
                job.get("d32_rpi_i32", job["req_pool_indices"]),
                job.get("d32_tl_i32", job["total_lens"]),
                job["d32_page_prefix"],
                job["req_to_token"],
                job["sc_bf16"].view(bs, score_stride),
                None,
                bs,
                score_stride,
                0,
                job["sink_tokens"],
                job["local_window"],
                int(slice_id),
                int(num_slices),
                job["d32_r_pad"],
                job["q_per_req"],
                is_int4=True,
                use_k_scale=False,
                grid_ctas=_resolve_d32_cuda_ctas(sliced=True, slice_ctas=slice_ctas),
                subpage_g=0,
                use_f16_acc=_D32_ACC_FP16,
                chunk_max_out=job["c2f_chunk_max"],
                chunk_max_stride=int(job["c2f_chunk_stride"]),
                chunk_max_g=int(job["c2f_g"]),
                act_lse=act_lse,
                r_act=r_act,
            )
        else:
            sample_stride = int(job["sample_stride"])
            launch_d32_cuda_score(
                job["d32_q_h"],
                job["d32_w_f32"],
                job["ik_pool"],
                None,
                job.get("d32_rpi_i32", job["req_pool_indices"]),
                job.get("d32_tl_i32", job["total_lens"]),
                job["d32_page_prefix"],
                job["req_to_token"],
                job["sc_bf16"].view(bs, score_stride),
                job["sm_f32"].view(bs, sample_stride),
                bs,
                score_stride,
                sample_stride,
                job["sink_tokens"],
                job["local_window"],
                int(slice_id),
                int(num_slices),
                job["d32_r_pad"],
                job["q_per_req"],
                is_int4=True,
                use_k_scale=False,
                grid_ctas=_resolve_d32_cuda_ctas(sliced=True, slice_ctas=slice_ctas),
                subpage_g=0,
                use_f16_acc=_D32_ACC_FP16,
                act_lse=act_lse,
                r_act=r_act,
            )
        return
    g_local = job["g_local"]
    target_ctas = _SYNC_SLICE_CTAS if slice_ctas is None else int(slice_ctas)
    w7_ctas = max(1, target_ctas // max(1, g_local))
    if job.get("use_d16_cuda"):
        from sparseattn.decode.d16_p64_cuda import launch_d16_cuda_score

        if job.get("use_c2f_topk"):
            launch_d16_cuda_score(
                job["d16_q_h"],
                job["d16_w_h"],
                job["ik_pool"],
                job["ik_sc_t"],
                job.get("d16_rpi_i32", job["req_pool_indices"]),
                job.get("d16_tl_i32", job["total_lens"]),
                job["d16_page_prefix"],
                job["req_to_token"],
                job["sc_bf16"],
                None,
                job["bs"],
                job["score_stride"],
                0,
                job["sink_tokens"],
                job["local_window"],
                int(slice_id),
                int(num_slices),
                job["d16_r_pad"],
                job["q_per_req"],
                use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                grid_ctas=_resolve_d16_cuda_ctas(sliced=True, slice_ctas=slice_ctas),
                chunk_max_out=job["c2f_chunk_max"],
                chunk_g=int(job["c2f_g"]),
                chunk_stride=int(job["c2f_chunk_stride"]),
            )
        else:
            launch_d16_cuda_score(
                job["d16_q_h"],
                job["d16_w_h"],
                job["ik_pool"],
                job["ik_sc_t"],
                job.get("d16_rpi_i32", job["req_pool_indices"]),
                job.get("d16_tl_i32", job["total_lens"]),
                job["d16_page_prefix"],
                job["req_to_token"],
                job["sc_bf16"],
                job["sm_f32"],
                job["bs"],
                job["score_stride"],
                job["sample_stride"],
                job["sink_tokens"],
                job["local_window"],
                int(slice_id),
                int(num_slices),
                job["d16_r_pad"],
                job["q_per_req"],
                use_k_scale=(_IK_FP8_STATIC_SCALE <= 0.0),
                grid_ctas=_resolve_d16_cuda_ctas(sliced=True, slice_ctas=slice_ctas),
            )
        return
    w7_stages = int(job.get("num_stages") or _resolve_w7_num_stages(job["block_s"]))
    _has_cm = bool(job.get("use_c2f_topk"))
    _c2f_cm = job["c2f_chunk_max"] if _has_cm else job["sm_f32"]
    _c2f_cs = int(job.get("c2f_chunk_stride", 0)) if _has_cm else 0
    _c2f_g = int(job.get("c2f_g", 16))
    _sm_arg = _c2f_cm if job["sm_f32"] is None else job["sm_f32"]
    _cpt = job.get("wgmma_compact_pt")
    _use_cpt = bool(_W7_COMPACT_PT and _cpt is not None)
    if job.get("use_qloop"):
        r_pad = job["r_pad"]
        _w7_inkling_score_qloop_fp8_kernel[(w7_ctas, g_local)](
            job["q_fp8_t"],
            job["scw"],
            job["ink_bias"],
            job["ik_pool"],
            job["ik_sc_t"],
            job["req_pool_indices"],
            job["total_lens"],
            job["tile_prefix"],
            job["req_to_token"],
            job["sc_bf16"],
            _sm_arg,
            job["req_to_token"].stride(0),
            job["score_stride"],
            job["sample_stride"],
            job["bs"],
            int(slice_id),
            int(num_slices),
            SINK_TOKENS=job["sink_tokens"],
            LOCAL_WINDOW=job["local_window"],
            EXTENT=job["extent"],
            HAS_INKLING=job["has_inkling"],
            ACT_MODE=job["act_mode"],
            PER_GROUP_K=job["per_group_k"],
            K_GROUPS=job["k_groups"],
            Q_PER_REQ=job["q_per_req"],
            G_LOCAL=g_local,
            R_HEADS=job["r_heads"],
            R_PAD=r_pad,
            D=job["d_dim"],
            BLOCK_S=job["block_s"],
            NUM_CTAS=w7_ctas,
            CHUNK_MAX_OUT=_c2f_cm,
            COMPACT_PT=(_cpt if _use_cpt else job["req_to_token"]),
            CHUNK_STRIDE=_c2f_cs,
            PT_STRIDE=(int(_cpt.stride(0)) if _use_cpt else 0),
            HAS_CHUNK_MAX=_has_cm,
            CHUNK_G=_c2f_g,
            USE_COMPACT_PT=_use_cpt,
            num_warps=4,
            num_stages=w7_stages,
        )
        return
    _w7_inkling_score_balanced_fp8_kernel[(w7_ctas, g_local)](
        job["iq"],
        job["iw"],
        job["ink_bias"],
        job["ik_pool"],
        job["ik_sc_t"],
        job["req_pool_indices"],
        job["total_lens"],
        job["tile_prefix"],
        job["req_to_token"],
        job["sc_bf16"],
        _sm_arg,
        job["req_to_token"].stride(0),
        job["score_stride"],
        job["sample_stride"],
        job["bs"],
        int(slice_id),
        int(num_slices),
        SINK_TOKENS=job["sink_tokens"],
        LOCAL_WINDOW=job["local_window"],
        EXTENT=job["extent"],
        HAS_INKLING=job["has_inkling"],
        ACT_MODE=job["act_mode"],
        PER_GROUP_K=job["per_group_k"],
        K_GROUPS=job["k_groups"],
        IK_FP8=job["ik_is_fp8"],
        USE_FP8_TC=bool(_USE_W6_FP8_TC and int(job["d_dim"]) >= 32),
        Q_PER_REQ=job["q_per_req"],
        G_LOCAL=g_local,
        R_HEADS=job["r_heads"],
        D=job["d_dim"],
        BLOCK_S=job["block_s"],
        NUM_CTAS=w7_ctas,
        BLOCK_QR=job["block_qr"],
        CHUNK_MAX_OUT=_c2f_cm,
        COMPACT_PT=(_cpt if _use_cpt else job["req_to_token"]),
        CHUNK_STRIDE=_c2f_cs,
        PT_STRIDE=(int(_cpt.stride(0)) if _use_cpt else 0),
        HAS_CHUNK_MAX=_has_cm,
        CHUNK_G=_c2f_g,
        USE_COMPACT_PT=_use_cpt,
        num_warps=_W6_NUM_WARPS,
        num_stages=w7_stages,
    )


def run_sr3_topk_and_map(job: dict) -> Tensor:
    """Final stage of P4_0 Sync-Only Sliced Indexer: Subpage TopK+Gather, C2F TopK+Gather, or Hopper SR3 TopK + slot mapping."""
    bs = job["bs"]
    g_local = job["g_local"]
    k_eff = job["k_eff"]
    sel_packed_out = job["sel_packed_out"]
    req_last_pair_packed = job["req_last_pair_packed"]
    req_last_pair_valid_len = job["req_last_pair_valid_len"]

    save_req_pool = (req_last_pair_packed is not None) and (req_last_pair_valid_len is not None)
    max_reqs_cap = int(req_last_pair_packed.shape[0]) if save_req_pool else 0
    _dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))

    if job.get("use_subpage_cuda"):
        from sparseattn.decode.subpage_topk_cuda import launch_subpage_topk_gather

        launch_subpage_topk_gather(
            job["sp_chunk_scores"],
            job["sp_rpi_i32"],
            job["sp_tl_i32"],
            job["req_to_token"],
            None,
            k_eff,
            chunk_g=int(job["subpage_g"]),
            raw_seq_lens=job.get("sp_eff_rsl_i32", job["sp_rsl_i32"]),
            sel_packed=sel_packed_out,
        )
        if save_req_pool:
            block_k = 512 if k_eff >= 512 else 128
            _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
            _save_sel_packed_to_req_pool_kernel[(triton.cdiv(k_eff, block_k), bs)](
                sel_packed_out,
                job["sp_rpi_i32"],
                job["sp_rsl_i32"],
                job["sp_tl_i32"],
                req_last_pair_packed,
                req_last_pair_valid_len,
                max_reqs_cap,
                k_eff,
                BLOCK_K=block_k,
                K_SKIP=_k_skip if _k_skip > k_eff else 0,
                DENSE_ABOVE_LEN=_dense_above,
                num_warps=4,
            )
        return sel_packed_out

    if job.get("use_c2f_topk"):
        from sparseattn.decode.c2f_topk_cuda import launch_c2f_topk_gather

        if job.get("use_w7_c2f") or job.get("use_d128_int4"):
            c2f_prefix = "c2f"
        elif job.get("use_d32_int4") or job.get("wgmma_mode") == "d32_fp8":
            c2f_prefix = "d32"
        else:
            c2f_prefix = "d16"
        c2f_rpi = job[f"{c2f_prefix}_rpi_i32"]
        c2f_rsl = job[f"{c2f_prefix}_rsl_i32"]
        c2f_eff_rsl = job.get(f"{c2f_prefix}_eff_rsl_i32", c2f_rsl)
        c2f_tl = job[f"{c2f_prefix}_tl_i32"]
        eff_local_window = max(0, int(job["local_window"]) + int(job["q_per_req"]) - 1)
        _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
        cursor_state = job.get("cursor_state")
        cursor_slot_id = int(job.get("cursor_slot_id", 0))
        if cursor_state is not None:
            cursor_state.apply_pre_topk_boost(
                job["sc_bf16"],
                c2f_rpi,
                c2f_eff_rsl,
                c2f_tl,
                slot_id=cursor_slot_id,
                k_skip=_k_skip,
                sink_tokens=int(job["sink_tokens"]),
                local_window=int(job["local_window"]),
                q_per_req=int(job["q_per_req"]),
                c2f_chunk_max=job["c2f_chunk_max"],
                c2f_g=int(job["c2f_g"]),
            )
        launch_c2f_topk_gather(
            job["sc_bf16"],
            job["c2f_chunk_max"],
            c2f_tl,
            job["req_to_token"],
            c2f_rpi,
            sel_packed=sel_packed_out,
            raw_seq_lens=c2f_eff_rsl,
            compact_page_table=job.get("wgmma_compact_pt"),
            k_budget=k_eff,
            cand_tokens=int(job["c2f_cand"]),
            chunk_g=int(job["c2f_g"]),
            local_window=eff_local_window,
            sink_tokens=int(job["sink_tokens"]),
            q_per_req=int(job["q_per_req"]),
            use_pdl=bool(job.get("c2f_pdl", False)),
        )
        if cursor_state is not None:
            cursor_state.restore_and_extract_seeds(
                job["sc_bf16"],
                sel_packed_out,
                c2f_rpi,
                c2f_eff_rsl,
                c2f_tl,
                slot_id=cursor_slot_id,
                k_skip=_k_skip,
                sink_tokens=int(job["sink_tokens"]),
                local_window=int(job["local_window"]),
                q_per_req=int(job["q_per_req"]),
            )
        if save_req_pool:
            block_k = 512 if k_eff >= 512 else 128
            _save_sel_packed_to_req_pool_kernel[(triton.cdiv(k_eff, block_k), bs)](
                sel_packed_out,
                c2f_rpi,
                c2f_rsl,
                c2f_tl,
                req_last_pair_packed,
                req_last_pair_valid_len,
                max_reqs_cap,
                k_eff,
                BLOCK_K=block_k,
                K_SKIP=_k_skip if _k_skip > k_eff else 0,
                DENSE_ABOVE_LEN=_dense_above,
                num_warps=4,
            )
        return sel_packed_out

    score_stride = job["score_stride"]
    sample_stride = job["sample_stride"]
    sc_bf16 = job["sc_bf16"]
    sm_f32 = job["sm_f32"]
    active_pos = job["active_pos"]
    fast_selector = job["fast_selector"]
    sel_pos_i32_buf = job["sel_pos_i32_buf"]
    sel_pos_buf = job["sel_pos_buf"]
    _k_skip = max(k_eff, int(getattr(_STATE, "sparse_min_len", k_eff)))
    cursor_state = job.get("cursor_state")
    cursor_slot_id = int(job.get("cursor_slot_id", 0))
    _cursor_rsl = (
        torch.where(job["total_lens"] >= _dense_above, 0, job["raw_seq_lens"]).contiguous()
        if (cursor_state is not None and _dense_above > 0)
        else job["raw_seq_lens"]
    )
    if cursor_state is not None:
        cursor_state.apply_pre_topk_boost(
            sc_bf16,
            job["req_pool_indices"],
            _cursor_rsl,
            job["total_lens"],
            slot_id=cursor_slot_id,
            k_skip=_k_skip,
            sink_tokens=int(job["sink_tokens"]),
            local_window=int(job["local_window"]),
            q_per_req=int(job["q_per_req"]),
        )

    req_pack_t = req_last_pair_packed if save_req_pool else sel_packed_out
    req_vlen_t = req_last_pair_valid_len if save_req_pool else job["total_lens"]

    rows = bs * g_local
    nc, th, cp = fast_selector.sr_config(rows, g_local, k_eff)
    if score_stride > 131072 and nc < 2:
        nc = 2
    stream = torch.cuda.current_stream(job["iq"].device).cuda_stream
    use_fast_smem_out = bool(
        _USE_SR3_FAST_OUT and g_local == 1 and sel_pos_i32_buf is not None and k_eff <= 65536
    )
    sm_ptr = 0 if (sm_f32 is None or job.get("use_d128_int4")) else sm_f32.data_ptr()
    sm_stride = 0 if sm_ptr == 0 else sample_stride
    if use_fast_smem_out:
        sel_pos_out = sel_pos_i32_buf[:bs]
        if _SR3_NC_OVERRIDE > 0:
            nc = _SR3_NC_OVERRIDE
            th = _SR3_TH_OVERRIDE if _SR3_TH_OVERRIDE > 0 else (1024 if nc == 1 else 512)
            cp = _SR3_CAP_OVERRIDE if _SR3_CAP_OVERRIDE > 0 else (6144 if nc == 1 else min(cp, 4096))
        elif score_stride >= 131072:
            nc = 8 if bs <= _SR3_NC8_MAX_BS else 4
            th = 512
            cp = min(cp, 4096)
        rc = fast_selector.lib.fast_paged_sr_dtype_launch(
            sc_bf16.data_ptr(),
            1,
            sm_ptr,
            active_pos.data_ptr(),
            sel_pos_out.data_ptr(),
            0,
            rows,
            1,
            score_stride,
            sm_stride,
            score_stride,
            k_eff,
            0,
            nc,
            th,
            cp,
            _SR3_PDL_INT,
            ctypes.c_void_p(stream),
        )
    else:
        sel_pos_out = sel_pos_buf[:bs]
        rc = fast_selector.lib.fast_paged_sr_dtype_launch(
            sc_bf16.data_ptr(),
            1,
            sm_ptr,
            active_pos.data_ptr(),
            0,
            sel_pos_out.data_ptr(),
            rows,
            g_local,
            score_stride,
            sm_stride,
            score_stride,
            k_eff,
            score_stride,
            nc,
            th,
            cp,
            _SR3_PDL_INT,
            ctypes.c_void_p(stream),
        )
    if rc != 0:
        raise RuntimeError(f"fast_paged_sr_dtype_launch failed with cudaError={rc}")

    block_k = 512 if k_eff >= 512 else 128
    _fast_cpt = (
        (job.get("wgmma_compact_pt") if job.get("wgmma_compact_pt") is not None else getattr(_STATE, "_step_compact_page_table", None))
        if (_FAST_MAP_POS and _dense_above <= 0 and g_local == 1 and int(getattr(_STATE, "page_size", 0)) == 64)
        else None
    )
    if _fast_cpt is not None:
        from sparseattn.decode.wgmma_p64_cuda import launch_map_pos_compact_pt

        launch_map_pos_compact_pt(
            sel_pos_out,
            job["req_pool_indices"],
            job["raw_seq_lens"],
            job["total_lens"],
            job["req_to_token"],
            _fast_cpt,
            sel_packed_out,
            req_pack_t,
            req_vlen_t,
            bs=bs,
            k_eff=k_eff,
            kv_pool_slots=int(job["ik_pool"].shape[0]) if job.get("ik_pool") is not None else 0,
            max_reqs_cap=max_reqs_cap,
            save_req_pool=save_req_pool,
            k_skip=_k_skip if _k_skip > k_eff else 0,
        )
        if cursor_state is not None:
            cursor_state.restore_and_extract_seeds(
                sc_bf16,
                sel_packed_out,
                job["req_pool_indices"],
                _cursor_rsl,
                job["total_lens"],
                slot_id=cursor_slot_id,
                k_skip=_k_skip,
                sink_tokens=int(job["sink_tokens"]),
                local_window=int(job["local_window"]),
                q_per_req=int(job["q_per_req"]),
            )
        return sel_packed_out
    _map_sgl_pos_to_packed_slot_pos_kernel[(triton.cdiv(k_eff, block_k), bs * g_local)](
        sel_pos_out,
        job["req_pool_indices"],
        job["raw_seq_lens"],
        job["total_lens"],
        job["req_to_token"],
        sel_packed_out,
        req_pack_t,
        req_vlen_t,
        job["req_to_token"].stride(0),
        max_reqs_cap,
        g_local,
        k_eff,
        RTT_MAX_REQS=int(job["req_to_token"].shape[0]),
        RTT_COLS=int(job["req_to_token"].shape[1]),
        KV_POOL_SLOTS=int(job["ik_pool"].shape[0]) if job.get("ik_pool") is not None else 0,
        SAVE_REQ_POOL=save_req_pool,
        BLOCK_K=block_k,
        K_SKIP=_k_skip if _k_skip > k_eff else 0,
        DENSE_ABOVE_LEN=_dense_above,
        num_warps=4,
    )
    if cursor_state is not None:
        cursor_state.restore_and_extract_seeds(
            sc_bf16,
            sel_packed_out,
            job["req_pool_indices"],
            _cursor_rsl,
            job["total_lens"],
            slot_id=cursor_slot_id,
            k_skip=_k_skip,
            sink_tokens=int(job["sink_tokens"]),
            local_window=int(job["local_window"]),
            q_per_req=int(job["q_per_req"]),
        )
    return sel_packed_out


def select_sgl_prefill_packed_chunks(
    iq: Tensor,                     # [N_TOK, G_LOCAL, R_HEADS, D] bf16
    iw: Tensor,                     # [N_TOK, G_LOCAL, R_HEADS] fp32
    ir: Optional[Tensor],           # [N_TOK, G_LOCAL, RANK] bf16/fp32 or None
    rel_table_bf16: Optional[Tensor],
    rel_table_bf16_t: Optional[Tensor],
    ik_pool: Tensor,                # [POOL_SLOTS, K_GROUPS, D] bf16/fp8
    ik_scale_pool: Optional[Tensor],
    req_pool_indices_cpu: list[int],
    extend_prefix_lens_cpu: list[int],
    extend_seq_lens_cpu: list[int],
    req_to_token: Tensor,           # [MAX_REQS, RTT_STRIDE_B] int32
    scores_bf16_buf: Tensor,
    sample_f32_buf: Tensor,
    *,
    k_budget: int,
    sink_tokens: int,
    local_window: int,
    fast_selector: object,
    act_mode: int,
    per_group_k: bool,
    k_groups: int,
    q_blk_req: int = 32,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Build chunked Top-K packed slots for all queries in an EXTEND batch.

    Returns `(sel_packed_all, sub_chunk_id, sub_q_start, sub_q_cnt, sub_pos_start, chunk_tot_lens)`.
    """
    dev = iq.device
    g_local = int(iq.shape[1])
    r_heads = int(iq.shape[2])
    d_dim = int(iq.shape[3])
    k_eff = int(k_budget)
    q_blk = max(4, min(int(q_blk_req), 64 // max(1, r_heads)))
    # Ensure q_blk is a power of 2 or clean multiple of 4 so BLOCK_QR <= 64
    q_sub = 4

    c_req_slots: list[int] = []
    c_q_starts: list[int] = []
    c_q_cnts: list[int] = []
    c_pos_starts: list[int] = []
    c_tot_lens: list[int] = []

    s_chunk_id: list[int] = []
    s_q_start: list[int] = []
    s_q_cnt: list[int] = []
    s_pos_start: list[int] = []

    tok_cursor = 0
    for req_slot, pref_len, ext_len in zip(
        req_pool_indices_cpu, extend_prefix_lens_cpu, extend_seq_lens_cpu
    ):
        ext_len_i = int(ext_len)
        pref_len_i = int(pref_len)
        req_slot_i = int(req_slot)
        off = 0
        while off < ext_len_i:
            cnt = min(q_blk, ext_len_i - off)
            cid = len(c_req_slots)
            c_req_slots.append(req_slot_i)
            c_q_starts.append(tok_cursor + off)
            c_q_cnts.append(cnt)
            c_pos_starts.append(pref_len_i + off)
            c_tot_lens.append(pref_len_i + off + cnt)
            sub_off = 0
            while sub_off < cnt:
                scnt = min(q_sub, cnt - sub_off)
                s_chunk_id.append(cid)
                s_q_start.append(tok_cursor + off + sub_off)
                s_q_cnt.append(scnt)
                s_pos_start.append(pref_len_i + off + sub_off)
                sub_off += scnt
            off += cnt
        tok_cursor += ext_len_i

    n_chunks = len(c_req_slots)
    sel_packed_all = torch.full((n_chunks, g_local, k_eff), -1, dtype=torch.int64, device=dev)
    chunk_req_t = torch.tensor(c_req_slots, dtype=torch.int32, device=dev)
    chunk_q_start_t = torch.tensor(c_q_starts, dtype=torch.int32, device=dev)
    chunk_q_cnt_t = torch.tensor(c_q_cnts, dtype=torch.int32, device=dev)
    chunk_pos_start_t = torch.tensor(c_pos_starts, dtype=torch.int32, device=dev)
    chunk_tot_len_t = torch.tensor(c_tot_lens, dtype=torch.int32, device=dev)

    sub_chunk_id_t = torch.tensor(s_chunk_id, dtype=torch.int32, device=dev)
    sub_q_start_t = torch.tensor(s_q_start, dtype=torch.int32, device=dev)
    sub_q_cnt_t = torch.tensor(s_q_cnt, dtype=torch.int32, device=dev)
    sub_pos_start_t = torch.tensor(s_pos_start, dtype=torch.int32, device=dev)

    has_inkling = (ir is not None) and (rel_table_bf16 is not None or rel_table_bf16_t is not None)
    if has_inkling:
        ir_bf16 = ir if ir.dtype == torch.bfloat16 else ir.to(torch.bfloat16)
        rel_rank = int(ir_bf16.shape[-1])
        if g_local == 1 and rel_table_bf16_t is not None:
            extent = int(rel_table_bf16_t.shape[0])
            ink_bias = F.linear(ir_bf16.view(-1, rel_rank), rel_table_bf16_t).view(-1, 1, extent)
        else:
            extent = int(rel_table_bf16.shape[2])
            ink_bias = (
                torch.bmm(ir_bf16.view(-1, g_local, rel_rank).transpose(0, 1), rel_table_bf16)
                .transpose(0, 1)
                .contiguous()
            )
    else:
        extent = 1
        ink_bias = ik_pool

    ik_is_fp8 = ik_pool.dtype == torch.float8_e4m3fn
    ik_sc_t = ik_scale_pool if (ik_is_fp8 and ik_scale_pool is not None) else iw
    block_s = 128
    tiles_per_cta = 2
    block_qr = max(16, triton.next_power_of_2(q_blk * r_heads))
    stream = torch.cuda.current_stream(dev).cuda_stream

    # Process chunks in bounded batches so we reuse pre-allocated score buffers cleanly
    c0 = 0
    while c0 < n_chunks:
        # Pick dynamic chunk batch sized so `cb * g_local * sc_stride` fits inside `scores_bf16_buf`
        max_len_probe = max(c_tot_lens[c0 : min(n_chunks, c0 + 64)])
        sc_stride = max(256, ((max_len_probe + 127) // 128) * 128)
        max_cb_by_buf = max(1, int(scores_bf16_buf.numel()) // max(1, g_local * sc_stride))
        cb = min(64, n_chunks - c0, max_cb_by_buf)
        c1 = c0 + cb
        max_len_b = max(c_tot_lens[c0:c1])
        sc_stride = max(256, ((max_len_b + 127) // 128) * 128)
        sm_stride = (sc_stride // block_s) * 8

        need_sc = cb * g_local * sc_stride
        need_sm = cb * g_local * sm_stride
        sc_bf16 = (
            scores_bf16_buf[:need_sc].view(cb, g_local, sc_stride)
            if need_sc <= scores_bf16_buf.numel()
            else torch.full((cb, g_local, sc_stride), -float("inf"), dtype=torch.bfloat16, device=dev)
        )
        sm_f32 = (
            sample_f32_buf[:need_sm].view(cb, g_local, sm_stride)
            if need_sm <= sample_f32_buf.numel()
            else torch.full((cb, g_local, sm_stride), -float("inf"), dtype=torch.float32, device=dev)
        )
        sel_pos_b = torch.zeros((cb, g_local, k_eff), dtype=torch.int64, device=dev)

        req_b = chunk_req_t[c0:c1]
        qs_b = chunk_q_start_t[c0:c1]
        qc_b = chunk_q_cnt_t[c0:c1]
        ps_b = chunk_pos_start_t[c0:c1]
        tl_b = chunk_tot_len_t[c0:c1]

        if max_len_b > k_eff:
            _sgl_prefill_chunk_score_tc_bf16_kernel[
                (triton.cdiv(sc_stride, block_s * tiles_per_cta), cb * g_local)
            ](
                iq,
                iw,
                ink_bias,
                ik_pool,
                ik_sc_t,
                req_b,
                qs_b,
                qc_b,
                ps_b,
                req_to_token,
                sc_bf16,
                sm_f32,
                req_to_token.stride(0),
                sc_stride,
                sm_stride,
                k_eff,
                SINK_TOKENS=sink_tokens,
                LOCAL_WINDOW=local_window,
                EXTENT=extent,
                HAS_INKLING=has_inkling,
                ACT_MODE=int(act_mode),
                PER_GROUP_K=bool(per_group_k),
                K_GROUPS=int(k_groups),
                IK_FP8=ik_is_fp8,
                Q_BLK=q_blk,
                G_LOCAL=g_local,
                R_HEADS=r_heads,
                D=d_dim,
                BLOCK_S=block_s,
                TILES_PER_CTA=tiles_per_cta,
                BLOCK_QR=block_qr,
                num_warps=4,
                num_stages=2,
            )
            active_pos_b = torch.where(tl_b > k_eff, tl_b.to(torch.int64) - 1, -1).contiguous()
            rows = cb * g_local
            nc, th, cp = fast_selector.sr_config(rows, g_local, k_eff)
            if sc_stride > 131072 and nc < 2:
                nc = 2
            rc = fast_selector.lib.fast_paged_sr_dtype_launch(
                sc_bf16.data_ptr(),
                1,
                sm_f32.data_ptr(),
                active_pos_b.data_ptr(),
                0,
                sel_pos_b.data_ptr(),
                rows,
                g_local,
                sc_stride,
                sm_stride,
                sc_stride,
                k_eff,
                sc_stride,
                nc,
                th,
                cp,
                _SR3_PDL_INT,
                ctypes.c_void_p(stream),
            )
            if rc != 0:
                raise RuntimeError(f"prefill fast_paged_sr_dtype_launch failed with cudaError={rc}")

        block_k = 512 if k_eff >= 512 else 128
        _map_sgl_pos_to_packed_slot_pos_kernel[(triton.cdiv(k_eff, block_k), cb * g_local)](
            sel_pos_b,
            req_b,
            tl_b,
            tl_b,
            req_to_token,
            sel_packed_all[c0:c1],
            sel_packed_all[c0:c1],
            tl_b,
            req_to_token.stride(0),
            0,
            g_local,
            k_eff,
            RTT_MAX_REQS=int(req_to_token.shape[0]),
            RTT_COLS=int(req_to_token.shape[1]),
            KV_POOL_SLOTS=int(ik_pool.shape[0]),
            SAVE_REQ_POOL=False,
            BLOCK_K=block_k,
            num_warps=4,
        )
        c0 = c1

    return (
        sel_packed_all,
        sub_chunk_id_t,
        sub_q_start_t,
        sub_q_cnt_t,
        sub_pos_start_t,
        chunk_tot_len_t,
    )


def run_sgl_sparse_prefill_gqa(
    q_3d: Tensor,               # [N_TOK, H_LOCAL, 256] bf16
    k_buf: Tensor,              # [POOL_SLOTS, HK_LOCAL, 256] bf16
    v_buf: Tensor,              # [POOL_SLOTS, HK_LOCAL, 256] bf16
    sel_packed_all: Tensor,     # [N_CHUNKS, HK_LOCAL, K_EFF] int64
    sub_chunk_id: Tensor,       # [N_SUBTILES] int32
    sub_q_start: Tensor,        # [N_SUBTILES] int32
    sub_q_cnt: Tensor,          # [N_SUBTILES] int32
    sub_pos_start: Tensor,      # [N_SUBTILES] int32
    chunk_tot_lens: Tensor,     # [N_CHUNKS] int32
    out_3d: Tensor,             # [N_TOK, H_LOCAL, 256] bf16
    *,
    scale: float,
) -> None:
    n_subtiles = int(sub_chunk_id.shape[0])
    hk_local = int(k_buf.shape[1])
    h_local = int(q_3d.shape[1])
    group_size = h_local // hk_local
    k_eff = int(sel_packed_all.shape[2])
    q_sub = 4
    block_m = 32 if q_sub * group_size <= 32 else 64
    _sgl_sparse_prefill_gqa_d256_kernel[(n_subtiles, hk_local)](
        q_3d,
        k_buf,
        v_buf,
        sel_packed_all,
        sub_chunk_id,
        sub_q_start,
        sub_q_cnt,
        sub_pos_start,
        chunk_tot_lens,
        out_3d,
        q_3d.stride(0),
        q_3d.stride(1),
        k_buf.stride(0),
        k_buf.stride(1),
        v_buf.stride(0),
        v_buf.stride(1),
        out_3d.stride(0),
        out_3d.stride(1),
        float(scale),
        k_eff,
        Q_SUB=q_sub,
        HK_LOCAL=hk_local,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=64,
        num_warps=4,
        num_stages=2,
    )


def _compute_dense_above_slots(
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    *,
    dense_above_len: int,
    write_fa3_cseq: bool = False,
    slot_buf: Optional[Tensor] = None,
    fa3_cseq_buf: Optional[Tensor] = None,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Compute CG-safe per-request dense-above slot IDs (and optional FA3 masked `cache_seqlens`).

    - When `write_fa3_cseq=False` (`triton_p64`): assigns deterministic compacted slots
      `0, 1, 2, ...` to active rows with `raw_seq_lens > 0` and `total_lens >= dense_above_len`,
      and `-1` to all other rows.
    - When `write_fa3_cseq=True` (`fa3`): writes `total_lens` (or `0` for non-dense rows) to
      `fa3_cseq_out` and `0` (or `-1`) to `slot_out`.
    Zero `.item()`, zero host-GPU syncs, 100% CUDA-Graph safe.
    """
    bs = int(total_lens.shape[0])
    dev = total_lens.device
    thr = int(dense_above_len)

    use_slot_buf = (
        slot_buf is not None
        and slot_buf.device == dev
        and int(slot_buf.shape[0]) >= bs
    )
    use_cseq_buf = (
        write_fa3_cseq
        and fa3_cseq_buf is not None
        and fa3_cseq_buf.device == dev
        and int(fa3_cseq_buf.shape[0]) >= bs
    )

    is_cuda = getattr(dev, "type", str(dev)) == "cuda" and torch.cuda.is_available()
    if is_cuda and bs <= 1024:
        slots_out = slot_buf[:bs] if use_slot_buf else torch.empty((bs,), dtype=torch.int32, device=dev)
        cseq_out = (
            (fa3_cseq_buf[:bs] if use_cseq_buf else torch.empty((bs,), dtype=torch.int32, device=dev))
            if write_fa3_cseq
            else slots_out
        )
        block_b = max(32, int(triton.next_power_of_2(max(1, bs))))
        _compute_dense_above_slots_kernel[(1,)](
            raw_seq_lens,
            total_lens,
            slots_out,
            cseq_out,
            bs,
            DENSE_ABOVE_LEN=thr,
            BLOCK_B=block_b,
            WRITE_FA3_CSEQ=bool(write_fa3_cseq),
            num_warps=2,
        )
        return slots_out, (cseq_out if write_fa3_cseq else None)

    if hasattr(torch, "cumsum"):
        is_dense = (raw_seq_lens > 0) & (total_lens >= thr)
        if write_fa3_cseq:
            cseq_val = torch.where(is_dense, total_lens.to(torch.int32), 0).to(torch.int32).contiguous()
            slot_val = torch.where(is_dense, 0, -1).to(torch.int32).contiguous()
            if use_slot_buf and hasattr(slot_buf, "copy_"):
                slot_buf[:bs].copy_(slot_val)
                slot_val = slot_buf[:bs]
            if use_cseq_buf and hasattr(fa3_cseq_buf, "copy_"):
                fa3_cseq_buf[:bs].copy_(cseq_val)
                cseq_val = fa3_cseq_buf[:bs]
            return slot_val, cseq_val
        slot_val = torch.where(
            is_dense,
            torch.cumsum(is_dense.to(torch.int32), dim=0) - 1,
            -1,
        ).to(torch.int32).contiguous()
        if use_slot_buf and hasattr(slot_buf, "copy_"):
            slot_buf[:bs].copy_(slot_val)
            slot_val = slot_buf[:bs]
        return slot_val, None

    # Pure-Python stub fallback for zero-torch CPU unit tests (`_MiniTensor`).
    rsl_list = raw_seq_lens.tolist()
    tl_list = total_lens.tolist()
    slot_vals = []
    cseq_vals = []
    nxt = 0
    for r, t in zip(rsl_list, tl_list):
        if int(r) > 0 and int(t) >= thr:
            if write_fa3_cseq:
                slot_vals.append(0)
                cseq_vals.append(int(t))
            else:
                slot_vals.append(nxt)
                nxt += 1
        else:
            slot_vals.append(-1)
            if write_fa3_cseq:
                cseq_vals.append(0)
    slots_t = torch.tensor(slot_vals, dtype=torch.int32, device=dev)
    cseq_t = torch.tensor(cseq_vals, dtype=torch.int32, device=dev) if write_fa3_cseq else None
    return slots_t, cseq_t


def _can_use_dense_above_fa3(
    *,
    bs: int,
    q_per_req: int,
    h_local: int,
    hk_local: int,
    head_dim: int,
    k_slots: int,
    v_slots: int,
    page_size: int,
    fa_page_table: Optional[Tensor],
    q_is_bf16: bool,
    k_is_bf16: bool,
    v_is_bf16: bool,
    dense_above_len: int,
    q_device: object,
) -> bool:
    """Exact precondition guard for Native Hopper FA3 Pass-2 dense-above attention."""
    if int(dense_above_len) <= 0:
        return False
    if int(bs) <= 0 or int(q_per_req) <= 0:
        return False
    if int(hk_local) <= 0 or int(h_local) <= 0 or (int(h_local) % int(hk_local)) != 0:
        return False
    if int(head_dim) not in (64, 128, 256):
        return False
    if not (q_is_bf16 and k_is_bf16 and v_is_bf16):
        return False
    ps = int(page_size)
    if ps != 64:
        return False
    if int(k_slots) < ps or (int(k_slots) % ps) != 0 or int(v_slots) != int(k_slots):
        return False
    if fa_page_table is None:
        return False
    if len(fa_page_table.shape) != 2:
        return False
    if int(fa_page_table.shape[0]) < int(bs) or int(fa_page_table.shape[1]) <= 0:
        return False
    if getattr(fa_page_table, "dtype", None) != torch.int32:
        return False
    if getattr(fa_page_table, "device", None) != q_device:
        return False
    return True


def _dispatch_dense_above_pass2(
    q_3d: Tensor,
    k_buf: Tensor,
    v_buf: Tensor,
    raw_seq_lens: Tensor,
    total_lens: Tensor,
    out_3d: Tensor,
    part_out_pool: Tensor,
    part_ml_pool: Tensor,
    *,
    q_per_req: int,
    scale: float,
    req_pool_indices: Optional[Tensor],
    req_to_token: Optional[Tensor],
    dense_above_len: int,
    backend: str,
    page_size: int = 0,
    fa_page_table: Optional[Tensor] = None,
    dense_slot_buf: Optional[Tensor] = None,
    dense_fa3_cseq_buf: Optional[Tensor] = None,
    dense_part_out_buf: Optional[Tensor] = None,
    dense_part_ml_buf: Optional[Tensor] = None,
    dense_above_splits: Optional[int] = None,
    dense_above_max_slots: Optional[int] = None,
    dense_fa3_splits: Optional[int] = None,
    dense_fa3_pack_gqa: Optional[bool] = None,
    get_fa3_fn: Optional[Callable[[], Tuple[Optional[object], frozenset]]] = None,
) -> Tuple[bool, Optional[Tensor], int, str]:
    """Run decoupled Pass-2 dense-above attention into `out_3d` before Pass-1 sparse attention.

    Returns `(handled, dense_slot_ids, skip_max_slots, backend_used)`:
      - When `handled` is True, Pass-1 kernels skip rows with `0 <= dense_slot_ids[b] < skip_max_slots`
        without touching `out_3d`, while any overflow rows (`dense_slot_ids[b] >= skip_max_slots`,
        only possible in `triton_p64` when >`MAX_DENSE_SLOTS` dense requests coexist in one batch)
        fall through safely to Pass-1 legacy dense_direct with zero OOB.
    """
    thr = int(dense_above_len)
    if thr <= 0 or backend == "legacy":
        return False, None, 0, "legacy"

    bs = int(total_lens.shape[0])
    hk_local = int(k_buf.shape[1])
    h_local = int(q_3d.shape[1])
    head_dim = int(q_3d.shape[2])
    group_size = h_local // hk_local
    eff_page_size = int(page_size) if int(page_size) > 0 else int(getattr(_STATE, "page_size", 0))

    # Backend B: Native Hopper FA3 (`page_size=64`, `causal=True`, explicit `num_splits`, `cache_seqlens=0` for <thr)
    if backend in ("auto", "fa3") and _can_use_dense_above_fa3(
        bs=bs,
        q_per_req=q_per_req,
        h_local=h_local,
        hk_local=hk_local,
        head_dim=head_dim,
        k_slots=int(k_buf.shape[0]),
        v_slots=int(v_buf.shape[0]),
        page_size=eff_page_size,
        fa_page_table=fa_page_table,
        q_is_bf16=(q_3d.dtype == torch.bfloat16),
        k_is_bf16=(k_buf.dtype == torch.bfloat16),
        v_is_bf16=(v_buf.dtype == torch.bfloat16),
        dense_above_len=thr,
        q_device=q_3d.device,
    ):
        loader_fn = get_fa3_fn if get_fa3_fn is not None else _get_native_fa3_fn
        fa3_fn, fa3_params = loader_fn()
        if fa3_fn is not None:
            dense_slots, dense_cseq = _compute_dense_above_slots(
                raw_seq_lens,
                total_lens,
                dense_above_len=thr,
                write_fa3_cseq=True,
                slot_buf=(dense_slot_buf if dense_slot_buf is not None else _STATE._dense_above_slot_buf),
                fa3_cseq_buf=(
                    dense_fa3_cseq_buf if dense_fa3_cseq_buf is not None else _STATE._dense_above_fa3_cseq_buf
                ),
            )
            num_pages = int(k_buf.shape[0]) // eff_page_size
            q_4d = q_3d.view(bs, q_per_req, h_local, head_dim)
            k_4d = k_buf.view(num_pages, eff_page_size, hk_local, head_dim)
            v_4d = v_buf.view(num_pages, eff_page_size, hk_local, head_dim)
            out_4d = out_3d.view(bs, q_per_req, h_local, head_dim)
            pt_view = fa_page_table[:bs]
            fa3_kwargs = {
                "cache_seqlens": dense_cseq,
                "page_table": pt_view,
                "softmax_scale": float(scale),
                "causal": True,
            }
            if "out" in fa3_params:
                fa3_kwargs["out"] = out_4d
            eff_fa3_splits = (
                _parse_sparse_dense_above_fa3_splits()
                if dense_fa3_splits is None
                else max(0, int(dense_fa3_splits))
            )
            if eff_fa3_splits > 0 and "num_splits" in fa3_params:
                fa3_kwargs["num_splits"] = eff_fa3_splits
            eff_pack_gqa = (
                _parse_sparse_dense_above_fa3_pack_gqa()
                if dense_fa3_pack_gqa is None
                else dense_fa3_pack_gqa
            )
            if eff_pack_gqa is not None and "pack_gqa" in fa3_params:
                fa3_kwargs["pack_gqa"] = bool(eff_pack_gqa)
            res = fa3_fn(q_4d, k_4d, v_4d, **fa3_kwargs)
            if "out" not in fa3_params and res is not None:
                out_3d.copy_(res.reshape(out_3d.shape))
            return True, dense_slots, 1, "fa3"

    # Backend A: Dedicated 128-split Hopper page_size=64 Triton Pass-2 (automatic fallback for auto/fa3)
    if req_pool_indices is None or req_to_token is None or head_dim != 256:
        return False, None, 0, "legacy"

    dense_slots, _ = _compute_dense_above_slots(
        raw_seq_lens,
        total_lens,
        dense_above_len=thr,
        write_fa3_cseq=False,
        slot_buf=(dense_slot_buf if dense_slot_buf is not None else _STATE._dense_above_slot_buf),
    )

    m_rows = q_per_req * group_size
    block_m = 16 if m_rows <= 16 else (32 if m_rows <= 32 else 64)
    eff_dense_splits = (
        _parse_sparse_dense_above_splits()
        if dense_above_splits is None
        else int(triton.next_power_of_2(max(16, min(256, int(dense_above_splits)))))
    )
    req_max_slots = (
        _parse_sparse_dense_above_max_slots()
        if dense_above_max_slots is None
        else max(1, min(64, int(dense_above_max_slots)))
    )
    rows_per_slot = hk_local * eff_dense_splits * m_rows

    # Reuse `dense_part_out_buf` if explicitly provided, else reuse `part_out_pool` (0 extra VRAM,
    # since Pass-2 splitk+merge completes before Pass-1 launches on the same stream!).
    p_out_src = dense_part_out_buf if dense_part_out_buf is not None else part_out_pool
    p_ml_src = dense_part_ml_buf if dense_part_ml_buf is not None else part_ml_pool
    cap_slots = (
        min(int(p_out_src.shape[0]), int(p_ml_src.shape[0])) // rows_per_slot
        if (p_out_src is not None and p_ml_src is not None and rows_per_slot > 0)
        else 0
    )
    if cap_slots > 0:
        eff_max_slots = min(req_max_slots, bs, cap_slots)
    else:
        eff_max_slots = min(req_max_slots, bs)
        d_need_alloc = eff_max_slots * rows_per_slot
        p_out_src = torch.empty((d_need_alloc, 256), dtype=torch.float32, device=q_3d.device)
        p_ml_src = torch.empty((d_need_alloc, 2), dtype=torch.float32, device=q_3d.device)

    d_need = eff_max_slots * rows_per_slot
    d_part_out = p_out_src[:d_need].view(eff_max_slots, hk_local, eff_dense_splits, m_rows, 256)
    d_part_ml = p_ml_src[:d_need].view(eff_max_slots, hk_local, eff_dense_splits, m_rows, 2)

    use_page64 = eff_page_size == 64
    use_pt = bool(
        use_page64
        and fa_page_table is not None
        and len(fa_page_table.shape) == 2
        and int(fa_page_table.shape[0]) >= bs
        and int(fa_page_table.shape[1]) > 0
        and getattr(fa_page_table, "device", None) == q_3d.device
    )
    pt_arg = fa_page_table if use_pt else raw_seq_lens
    pt_stride = int(fa_page_table.stride(0)) if use_pt else 1
    pt_max_pages = int(fa_page_table.shape[1]) if use_pt else 0

    _sgl_dense_above_p64_splitk_kernel[(bs, hk_local, eff_dense_splits)](
        q_3d,
        k_buf,
        v_buf,
        total_lens,
        req_pool_indices,
        req_to_token,
        pt_arg,
        dense_slots,
        d_part_out,
        d_part_ml,
        q_3d.stride(0),
        q_3d.stride(1),
        k_buf.stride(0),
        k_buf.stride(1),
        v_buf.stride(0),
        v_buf.stride(1),
        int(req_to_token.stride(0)),
        pt_stride,
        pt_max_pages,
        float(scale),
        DENSE_SPLITS=eff_dense_splits,
        MAX_DENSE_SLOTS=eff_max_slots,
        Q_PER_REQ=q_per_req,
        HK_LOCAL=hk_local,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=64,
        USE_PAGE64=use_page64,
        USE_PAGE_TABLE=use_pt,
        num_warps=4,
        num_stages=3 if use_page64 else 2,
    )
    _sgl_dense_above_merge_kernel[(bs * hk_local, m_rows)](
        d_part_out,
        d_part_ml,
        dense_slots,
        out_3d,
        out_3d.stride(0),
        out_3d.stride(1),
        DENSE_SPLITS=eff_dense_splits,
        MAX_DENSE_SLOTS=eff_max_slots,
        Q_PER_REQ=q_per_req,
        HK_LOCAL=hk_local,
        GROUP_SIZE=group_size,
        M_ROWS=m_rows,
        num_warps=2,
    )
    return True, dense_slots, eff_max_slots, "triton_p64"


def run_sgl_sparse_gqa_multi_q(
    q_3d: Tensor,           # [BS * Q_PER_REQ, H_LOCAL, 256] bf16
    k_buf: Tensor,          # [POOL_SLOTS, HK_LOCAL, 256] bf16
    v_buf: Tensor,          # [POOL_SLOTS, HK_LOCAL, 256] bf16
    sel_packed: Tensor,     # [BS, HK_LOCAL, K_EFF] int64
    raw_seq_lens: Tensor,   # [BS] int32/int64
    total_lens: Tensor,     # [BS] int32
    out_3d: Tensor,         # [BS * Q_PER_REQ, H_LOCAL, 256] bf16
    part_out_pool: Tensor,  # [MAX_ROWS, 256] fp32
    part_ml_pool: Tensor,   # [MAX_ROWS, 2] fp32
    *,
    q_per_req: int,
    scale: float,
    req_pool_indices: Optional[Tensor] = None,
    req_to_token: Optional[Tensor] = None,
    dense_max_len: int = 0,
    dense_above_len: int = 0,
    sel_is_sorted_packed: bool = False,
    sink_tokens: int = 4,
    local_window: int = 124,
    native_fa3_enabled: Optional[bool] = None,
    native_fa3_splits: Optional[int] = None,
    native_fa3_pack_gqa: Optional[bool] = None,
    fa3_pt_buf: Optional[Tensor] = None,
    fa3_cseq_buf: Optional[Tensor] = None,
    fa_page_table: Optional[Tensor] = None,
    page_size: int = 0,
    dense_above_backend: Optional[str] = None,
    dense_slot_buf: Optional[Tensor] = None,
    dense_fa3_cseq_buf: Optional[Tensor] = None,
    dense_part_out_buf: Optional[Tensor] = None,
    dense_part_ml_buf: Optional[Tensor] = None,
    dense_above_splits: Optional[int] = None,
    dense_above_max_slots: Optional[int] = None,
    dense_fa3_splits: Optional[int] = None,
    dense_fa3_pack_gqa: Optional[bool] = None,
) -> None:
    bs = int(total_lens.shape[0])
    hk_local = int(k_buf.shape[1])
    h_local = int(q_3d.shape[1])
    head_dim = int(q_3d.shape[2])
    group_size = h_local // hk_local
    k_eff = int(sel_packed.shape[2])

    if _native_fa3_gqa.dispatch_native_fa3_gqa(
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        raw_seq_lens,
        total_lens,
        out_3d,
        q_per_req=q_per_req,
        scale=scale,
        dense_max_len=dense_max_len,
        dense_above_len=dense_above_len,
        sel_is_sorted_packed=sel_is_sorted_packed,
        sink_tokens=sink_tokens,
        local_window=local_window,
        enabled=(_NATIVE_FA3_GQA if native_fa3_enabled is None else bool(native_fa3_enabled)),
        splits=(_NATIVE_FA3_SPLITS if native_fa3_splits is None else int(native_fa3_splits)),
        pack_gqa=(_NATIVE_FA3_PACK_GQA if native_fa3_pack_gqa is None else bool(native_fa3_pack_gqa)),
        fa3_pt_buf=(fa3_pt_buf if fa3_pt_buf is not None else _STATE._fa3_page_table_buf),
        fa3_cseq_buf=(fa3_cseq_buf if fa3_cseq_buf is not None else _STATE._fa3_cache_seqlens_buf),
        get_fa3_fn=_get_native_fa3_fn,
        can_use_fn=_can_use_native_fa3_gqa,
        build_pt_fn=_build_fa3_page_table_and_seqlens,
    ):
        return

    # Decoupled Pass-2 for >= dense_above_len requests: runs FIRST into `out_3d` using all
    # H200 SMs (FA3 page_size=64 or 128-split Triton page_size=64), then Pass-1 skips those
    # rows without touching `out_3d` (0 `<dense_above_len` regression, 0 `.item()` syncs).
    skip_dense_above = False
    skip_max_slots = 0
    dense_slot_arg = raw_seq_lens
    if int(dense_above_len) > 0:
        eff_backend = _parse_sparse_dense_above_backend(dense_above_backend)
        handled_p2, dense_slots, p2_max_slots, _ = _dispatch_dense_above_pass2(
            q_3d,
            k_buf,
            v_buf,
            raw_seq_lens,
            total_lens,
            out_3d,
            part_out_pool,
            part_ml_pool,
            q_per_req=q_per_req,
            scale=scale,
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            dense_above_len=int(dense_above_len),
            backend=eff_backend,
            page_size=page_size,
            fa_page_table=fa_page_table,
            dense_slot_buf=dense_slot_buf,
            dense_fa3_cseq_buf=dense_fa3_cseq_buf,
            dense_part_out_buf=dense_part_out_buf,
            dense_part_ml_buf=dense_part_ml_buf,
            dense_above_splits=dense_above_splits,
            dense_above_max_slots=dense_above_max_slots,
            dense_fa3_splits=dense_fa3_splits,
            dense_fa3_pack_gqa=dense_fa3_pack_gqa,
        )
        if handled_p2 and dense_slots is not None and p2_max_slots > 0:
            skip_dense_above = True
            skip_max_slots = int(p2_max_slots)
            dense_slot_arg = dense_slots

    m_rows = q_per_req * group_size
    block_m = 16 if m_rows <= 16 else (32 if m_rows <= 32 else 64)
    num_splits = _pick_num_splits(bs, hk_local, k_eff, q_per_req)
    block_n = 64
    split_chunk = (((k_eff + num_splits - 1) // num_splits) + block_n - 1) // block_n * block_n

    if num_splits == 1:
        part_out = q_3d
        part_ml = q_3d
    else:
        need_rows = bs * hk_local * num_splits * m_rows
        part_out = part_out_pool[:need_rows].view(bs, hk_local, num_splits, m_rows, 256)
        part_ml = part_ml_pool[:need_rows].view(bs, hk_local, num_splits, m_rows, 2)

    use_dense_bypass = (
        (int(dense_max_len) > k_eff or int(dense_above_len) > 0)
        and req_pool_indices is not None
        and req_to_token is not None
    )
    rpi_arg = req_pool_indices if use_dense_bypass else raw_seq_lens
    rtt_arg = req_to_token if use_dense_bypass else raw_seq_lens
    rtt_stride = int(req_to_token.stride(0)) if use_dense_bypass else 1
    rtt_rows = int(req_to_token.shape[0]) if use_dense_bypass else 0
    rtt_cols = int(req_to_token.shape[1]) if use_dense_bypass else 0
    kv_pool_slots = int(min(k_buf.shape[0], v_buf.shape[0]))

    _sgl_sparse_gqa_d256_splitk_kernel[(bs, hk_local, num_splits)](
        q_3d,
        k_buf,
        v_buf,
        sel_packed,
        raw_seq_lens,
        total_lens,
        rpi_arg,
        rtt_arg,
        out_3d,
        part_out,
        part_ml,
        q_3d.stride(0),
        q_3d.stride(1),
        k_buf.stride(0),
        k_buf.stride(1),
        v_buf.stride(0),
        v_buf.stride(1),
        out_3d.stride(0),
        out_3d.stride(1),
        rtt_stride,
        float(scale),
        k_eff,
        split_chunk,
        dense_slot_arg,
        NUM_SPLITS=num_splits,
        Q_PER_REQ=q_per_req,
        HK_LOCAL=hk_local,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        DENSE_MAX_LEN=int(dense_max_len) if (use_dense_bypass and int(dense_max_len) > k_eff) else 0,
        DENSE_ABOVE_LEN=int(dense_above_len) if use_dense_bypass else 0,
        SKIP_DENSE_ABOVE=skip_dense_above,
        MAX_DENSE_SLOTS=skip_max_slots,
        RTT_ROWS=rtt_rows,
        RTT_COLS=rtt_cols,
        KV_POOL_SLOTS=kv_pool_slots,
        num_warps=4,
        num_stages=2,
    )
    if num_splits > 1:
        _sgl_sparse_gqa_merge_kernel[(bs * hk_local, m_rows)](
            part_out,
            part_ml,
            raw_seq_lens,
            out_3d,
            out_3d.stride(0),
            out_3d.stride(1),
            dense_slot_arg,
            NUM_SPLITS=num_splits,
            Q_PER_REQ=q_per_req,
            HK_LOCAL=hk_local,
            GROUP_SIZE=group_size,
            M_ROWS=m_rows,
            SKIP_DENSE_ABOVE=skip_dense_above,
            MAX_DENSE_SLOTS=skip_max_slots,
            num_warps=2,
        )


# ==============================================================================
# 4. SGLang 0.5.17 Model & Attention-Backend Installer
# ==============================================================================


def _maybe_patch_custom_ar_pull_blocks() -> None:
    if _CUSTOM_AR_PULL_BLOCKS <= 0 and _CUSTOM_AR_NUM_MC_BLOCKS <= 0 and not _CUSTOM_AR_FORCE_MC:
        return
    try:
        from sglang.srt.distributed.device_communicators.configs import custom_all_reduce_v2 as _car_cfg
        from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as _car_mod
    except Exception as exc:
        print(f"[sglang_qwen38_sparse] WARN: CustomAllreduceV2 pull-block patch skipped: {exc}", flush=True)
        return
    if getattr(_car_cfg, "_sparse_pull_blocks_patched", False):
        return
    _orig_get_cfg = _car_cfg.get_all_reduce_config

    def _patched_get_cfg(world_size: int):
        cfg = _orig_get_cfg(world_size)
        pb = int(_CUSTOM_AR_PULL_BLOCKS) if _CUSTOM_AR_PULL_BLOCKS > 0 else int(cfg.num_pull_blocks)
        mc = int(_CUSTOM_AR_NUM_MC_BLOCKS) if _CUSTOM_AR_NUM_MC_BLOCKS > 0 else cfg.num_mc_blocks
        if mc is not None and mc > pb:
            mc = pb
        graph_h = cfg.graph
        if _CUSTOM_AR_FORCE_MC and mc is not None:
            graph_h = graph_h._replace(
                one_shot_push_threshold=0,
                one_shot_pull_threshold=0,
                mc=_car_cfg.Range(0, int(128 * _car_cfg.MB)),
            )
        return cfg._replace(graph=graph_h, num_pull_blocks=pb, num_mc_blocks=mc)

    _car_cfg.get_all_reduce_config = _patched_get_cfg
    if hasattr(_car_mod, "get_all_reduce_config"):
        _car_mod.get_all_reduce_config = _patched_get_cfg
    _car_cfg._sparse_pull_blocks_patched = True
    print(
        f"[sglang_qwen38_sparse] Patched CustomAllreduceV2 "
        f"(pull_blocks={_CUSTOM_AR_PULL_BLOCKS or 'default'}, "
        f"mc_blocks={_CUSTOM_AR_NUM_MC_BLOCKS or 'default'}, "
        f"force_mc={_CUSTOM_AR_FORCE_MC})",
        flush=True,
    )


def _bind_sparse_stage(boundary, entry, prep_entry, prep_point, extract_meta, dispatch):
    """Attach scheduled work to one bound stage of the target model.

    Score slices may start before the native reduction. Predictive Q needs the
    completed residual after prepare, before the next stage can update it.
    """
    prepare = boundary.prepare

    def prepare_and_schedule(hidden_states, forward_batch, **kwargs):
        if not _is_sparse_decode_or_verify_batch(forward_batch):
            return prepare(hidden_states, forward_batch, **kwargs)
        positions = forward_batch.positions
        if entry is not None:
            if _STATE.sync_active_job is None:
                raise RuntimeError(f"Missing sparse score job before {entry[1]}")
            event = torch.cuda.current_stream().record_event()
            dispatch(entry, event, None, None, positions, forward_batch)
        result = prepare(hidden_states, forward_batch, **kwargs)
        if entry is not None and _SYNC_JOIN_BEFORE_GEMM:
            torch.cuda.current_stream().wait_stream(_STATE.idx_stream)
        if prep_entry is not None:
            residual = forward_batch.residual_stream.residual
            meta = extract_meta(prep_entry[0], residual, positions, forward_batch)
            if meta is None:
                raise RuntimeError("Missing sparse predictive metadata at the source layer")
            ctx = (prep_entry, residual.clone(), meta, positions, forward_batch)
            if prep_point == "post_in_proj":
                _STATE._sync_gdn_ctx = ctx
            else:
                _STATE._sync_attn_prep_ctx = ctx
        return result

    boundary.prepare = prepare_and_schedule


def _bind_sparse_stages(model_cls, extract_meta, dispatch):
    init = model_cls.__init__

    def init_with_schedule(model, *args, **kwargs):
        init(model, *args, **kwargs)
        schedule = _STATE.sync_schedule
        for layer in model.layers:
            if getattr(layer, "_sparse_is_nextn", False):
                continue
            lid = layer.layer_id
            prep_point = "pre_gqa" if (lid, "pre_gqa") in schedule else "post_in_proj"
            for boundary, stage in (
                (layer.attn_boundary, "prepare_attn"),
                (layer.ffn_boundary, "prepare_mlp"),
            ):
                entry = schedule.get((lid, stage))
                prep = schedule.get((lid, prep_point)) if stage == "prepare_attn" else None
                if entry is not None or prep is not None:
                    _bind_sparse_stage(boundary, entry, prep, prep_point, extract_meta, dispatch)

    model_cls.__init__ = init_with_schedule


def install_sglang_qwen38_sparse_patch(
    ckpt_path: Optional[str] = None,
    k_budget: Optional[int] = None,
    stats_dir: Optional[str] = None,
) -> None:
    """Install before the worker constructs its Qwen target and native MTP model.

    SGLang 1.0 external model packages can call this from their target model's
    constructor before delegating to the upstream constructor. The staged port
    uses native attention/FFN reductions with inline exact IK scatter.
    """
    global _SPARSE_INSTALLED
    _maybe_patch_custom_ar_pull_blocks()
    if _SPARSE_INSTALLED:
        return

    ckpt = ckpt_path or os.environ.get("SGLANG_QWEN38_SPARSE_CKPT", "").strip()
    if not ckpt:
        return
    budget = int(k_budget if k_budget is not None else os.environ.get("SGLANG_QWEN38_SPARSE_K", "4096"))
    sdir = stats_dir if stats_dir is not None else os.environ.get("SGLANG_QWEN38_SPARSE_STATS_DIR", "").strip() or None

    _STATE.ckpt_path = ckpt
    _STATE.k_budget = budget
    _STATE.stats_dir = sdir
    atexit.register(_STATE.dump_stats)

    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.models import qwen3_5
    from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

    staged = hasattr(Qwen3_5AttentionDecoderLayer, "stage_facts")
    if staged:
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc

        if _PRED_LAYER_OFFSET and not (_SYNC_ONLY_SLICE and _SYNC_MODE == "s3_ar"):
            raise ValueError("SGLang stage boundaries support predictive scoring with sliced s3_ar")
        if _DEFER_K_SCATTER_TO_OPROJ_AR or _get_green_ar_sms():
            raise ValueError("Native stage reductions require inline K scatter and the native AR stream")
        # The sparse IK projection consumes the normalized BF16 activation.
        # Request the native BF16 readout only on full-attention layers. A
        # quantized-only pair cannot recover that activation.
        stage_facts = Qwen3_5AttentionDecoderLayer.stage_facts

        def sparse_stage_facts(config, layer_id, **kwargs):
            return stage_facts(config, layer_id)

        Qwen3_5AttentionDecoderLayer.stage_facts = staticmethod(sparse_stage_facts)

    # Pre-allocate static `ik_pools` and scratch buffers right inside `init_cuda_graph_state`
    # so `data_ptr()` is 100% frozen BEFORE `DecodeCudaGraphRunner.capture()`!
    orig_fa_init = getattr(FlashAttentionBackend, "__init__", None)
    if orig_fa_init is not None and orig_fa_init is not object.__init__:
        def _patched_fa_init(self_be, *args, **kwargs):
            orig_fa_init(self_be, *args, **kwargs)
            if staged and self_be.runner_ids.reads_are_translated:
                raise ValueError("Sparse packed slots require an identity full-KV read mapping")
            mr = kwargs.get("model_runner", args[0] if args else None)
            if mr is not None:
                _record_max_running_requests_hint(mr)

        FlashAttentionBackend.__init__ = _patched_fa_init

    orig_init_cg = FlashAttentionBackend.init_cuda_graph_state

    def _patched_init_cg(self_be, max_bs: int, max_num_tokens: int):
        res = orig_init_cg(self_be, max_bs, max_num_tokens)
        if getattr(self_be, "is_draft_worker", False):
            return res
        if _STATE.ik_pools:
            prev_bs_cap = _STATE._sel_pos_buf.shape[0] if _STATE._sel_pos_buf is not None else 0
            if max_bs > prev_bs_cap:
                raise RuntimeError(
                    f"[sglang_qwen38_sparse] init_cuda_graph_state requested max_bs={max_bs} > "
                    f"pre-allocated bs_cap={prev_bs_cap}; reallocating after earlier CUDA graph "
                    f"capture would invalidate baked device pointers. Set QWEN38_SPARSE_BS_CAP>={max_bs}."
                )
            return res
        if _STATE.leader_modules:
            first_lid = _STATE.attn_layers[0]
            try:
                total_slots = int(self_be.token_to_kv_pool.get_key_buffer(first_lid).shape[0])
            except ValueError:
                return res
            _rtt_be = _resolve_req_to_token(None, self_be, self_be)
            max_reqs_be = int(_rtt_be.shape[0]) if _rtt_be is not None else 512
            bs_cap_cg = _resolve_init_bs_cap(
                max_bs,
                self_be,
                self_be,
                None,
                max_reqs_fb=max_reqs_be,
            )
            _STATE.ensure_static_pools(
                total_kv_slots=total_slots,
                max_bs=bs_cap_cg,
                max_ctx_len=int(self_be.max_context_len),
                dev=torch.device(self_be.device),
                max_reqs=max_reqs_be,
                page_size=int(getattr(self_be, "page_size", 1) or 1),
            )
            actual_bs_cap = _STATE._sel_pos_buf.shape[0] if _STATE._sel_pos_buf is not None else bs_cap_cg
            print(
                f"[sglang_qwen38_sparse] Pre-allocated {len(_STATE.ik_pools)} static "
                f"{'DG_MQA_FP8_P64' if _STATE.use_dg_mqa else ('D32_INT4_P64' if _STATE.use_d32_int4 else ('D128_INT4_HAD_P64' if _STATE.ik_int4_had else ('FP8' if _STATE.ik_fp8 else 'BF16')))} ik_pools "
                f"({total_slots} slots x {_STATE.k_groups} x {_STATE.key_dim}, k={_STATE.k_budget}, "
                f"sink_tokens={_STATE.sink_tokens}, local_window={_STATE.local_window}, "
                f"stride={_STATE.stride}, act={_STATE.activation}, rope={_STATE.rope_mode}:{_STATE.rope_dim}, "
                f"per_group_k={_STATE.per_group_k}, k_rms={_STATE.k_rms_norm}, "
                f"sparse_prefill={_SPARSE_PREFILL_ENABLED}, max_bs={max_bs}, "
                f"bs_cap={actual_bs_cap}, mtp_share={_SHARE_MTP_LAST_PAIR}, dg_mqa={_STATE.use_dg_mqa}, "
                f"d32_int4={_STATE.use_d32_int4}, ik_int4_had={_STATE.ik_int4_had}) on {self_be.device}",
                flush=True,
            )
        return res

    FlashAttentionBackend.init_cuda_graph_state = _patched_init_cg

    def _eager_reset_extend_from_fb(self_be, forward_batch) -> None:
        if getattr(self_be, "is_draft_worker", False) or forward_batch is None:
            return
        fmode = getattr(forward_batch, "forward_mode", None)
        is_live_ext = bool(
            fmode is not None
            and (not fmode.is_idle())
            and fmode.is_extend()
            and (not fmode.is_target_verify())
            and (not fmode.is_draft_extend_v2())
            and (not getattr(forward_batch, "is_dummy", False))
            and (not torch.cuda.is_current_stream_capturing())
        )
        if not is_live_ext:
            _STATE._ext_slots_reset_done = False
            return
        bs_ext = int(getattr(forward_batch, "batch_size", 0) or 0)
        rpi_ext = getattr(forward_batch, "req_pool_indices", None)
        if bs_ext > 0 and rpi_ext is not None:
            _reset_extend_req_state(rpi_ext, bs_ext, slot_id=None, reset_last_pair=True)
            _STATE._ext_slots_reset_done = True
        else:
            _STATE._ext_slots_reset_done = False

    if hasattr(FlashAttentionBackend, "init_forward_metadata"):
        orig_init_fwd_meta = FlashAttentionBackend.init_forward_metadata

        def _patched_init_fwd_meta(self_be, forward_batch):
            res = orig_init_fwd_meta(self_be, forward_batch)
            _eager_reset_extend_from_fb(self_be, forward_batch)
            return res

        FlashAttentionBackend.init_forward_metadata = _patched_init_fwd_meta

    if hasattr(FlashAttentionBackend, "init_forward_metadata_out_graph"):
        orig_init_out_graph = FlashAttentionBackend.init_forward_metadata_out_graph

        def _patched_init_out_graph(self_be, forward_batch, in_capture: bool = False):
            _STATE._ext_slots_reset_done = False
            res = orig_init_out_graph(self_be, forward_batch, in_capture=in_capture)
            if (not in_capture) and (not _STATE._ext_slots_reset_done):
                _eager_reset_extend_from_fb(self_be, forward_batch)
            return res

        FlashAttentionBackend.init_forward_metadata_out_graph = _patched_init_out_graph

    if hasattr(FlashAttentionBackend, "init_forward_metadata_replay_cuda_graph"):
        orig_init_replay_cg = FlashAttentionBackend.init_forward_metadata_replay_cuda_graph

        def _patched_init_replay_cg(self_be, *args, **kwargs):
            res = orig_init_replay_cg(self_be, *args, **kwargs)
            if getattr(self_be, "is_draft_worker", False):
                return res
            fmode = kwargs.get("forward_mode")
            if fmode is None and len(args) >= 6:
                fmode = args[5]
            fb = kwargs.get("forward_batch")
            if fmode is None and fb is not None:
                fmode = getattr(fb, "forward_mode", None)
            if (
                fmode is not None
                and (not fmode.is_idle())
                and fmode.is_extend()
                and (not fmode.is_target_verify())
                and (not fmode.is_draft_extend_v2())
                and (not torch.cuda.is_current_stream_capturing())
            ):
                bs_val = kwargs.get("bs", args[0] if len(args) >= 1 else None)
                rpi_val = kwargs.get("req_pool_indices", args[1] if len(args) >= 2 else None)
                if rpi_val is None and fb is not None:
                    rpi_val = getattr(fb, "req_pool_indices", None)
                if bs_val is None and fb is not None:
                    bs_val = getattr(fb, "batch_size", 0)
                bs_int = int(bs_val or 0)
                if bs_int > 0 and rpi_val is not None:
                    _reset_extend_req_state(rpi_val, bs_int, slot_id=None, reset_last_pair=True)
                    _STATE._ext_slots_reset_done = True
            else:
                _STATE._ext_slots_reset_done = False
            return res

        FlashAttentionBackend.init_forward_metadata_replay_cuda_graph = _patched_init_replay_cg

    orig_layer_init = Qwen3_5AttentionDecoderLayer.__init__
    orig_self_attn = Qwen3_5AttentionDecoderLayer.self_attention

    def _patched_layer_init(
        self,
        config,
        layer_id: int,
        quant_config=None,
        prefix: str = "",
        alt_stream=None,
        is_nextn: bool = False,
        **kwargs,
    ) -> None:
        orig_layer_init(
            self,
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_stream=alt_stream,
            is_nextn=is_nextn,
            **kwargs,
        )
        ck = _STATE.load_ckpt_once()
        self._sparse_is_nextn = bool(is_nextn)
        if is_nextn:
            self._sparse_enabled = False
            self._sparse_mtp_share = bool(_SHARE_MTP_LAST_PAIR)
            self._sparse_g_local = int(ck["indexer_cfg"]["num_groups"]) // int(self.attn_tp_size)
            return
        if layer_id not in _STATE.attn_layers:
            self._sparse_enabled = False
            self._sparse_mtp_share = False
            return

        tp_size = int(self.attn_tp_size)
        tp_rank = int(self.attn_tp_rank)
        _STATE.tp_rank = tp_rank
        _STATE.tp_size = tp_size

        icfg = ck["indexer_cfg"]
        num_groups = int(icfg["num_groups"])
        if num_groups % tp_size != 0:
            raise ValueError(f"Indexer num_groups={num_groups} not divisible by tp_size={tp_size}")
        g_local = num_groups // tp_size
        _STATE.g_local = g_local
        k_groups = g_local if _STATE.per_group_k else 1
        _STATE.k_groups = k_groups
        g_start = tp_rank * g_local
        g_end = g_start + g_local

        attn_ord = _STATE.attn_layers.index(layer_id)
        pair_id = attn_ord // _STATE.stride
        n_pairs = len(_STATE.attn_layers) // _STATE.stride
        is_leader = (attn_ord % _STATE.stride) == 0

        self._sparse_enabled = True
        self._sparse_mtp_share = False
        self._sparse_attn_ord = attn_ord
        self._sparse_pair_id = pair_id
        self._sparse_is_leader = is_leader
        self._sparse_is_last_pair = pair_id == (n_pairs - 1)
        self._sparse_is_last_attn = attn_ord == (len(_STATE.attn_layers) - 1)
        self._sparse_g_local = g_local
        self._sparse_k_groups = k_groups
        self._sparse_per_group_k = _STATE.per_group_k
        self._sparse_q_rms_norm = _STATE.q_rms_norm
        self._sparse_k_rms_norm = _STATE.k_rms_norm
        self._sparse_act_mode = _STATE.act_mode
        self._sparse_rope_dim = _STATE.rope_dim
        self._sparse_r_heads = _STATE.r_heads
        self._sparse_key_dim = _STATE.key_dim
        self._sparse_rel_rank = _STATE.rel_rank
        self._sparse_has_inkling = _STATE.rope_mode == "inkling"
        self._idx_k_int4_scale = _STATE.get_d32_int4_scale(pair_id)

        if is_leader:
            dev = self.q_norm.weight.device
            sd = ck["stack"]
            p = f"modules_unique.{pair_id}."
            r = self._sparse_r_heads
            d = self._sparse_key_dim
            wq_slice = sd[p + "wq.weight"].to(dtype=torch.bfloat16)[g_start * r * d : g_end * r * d]
            if self._sparse_per_group_k:
                wk_slice = sd[p + "wk.weight"].to(dtype=torch.bfloat16)[g_start * d : g_end * d]
            else:
                wk_slice = sd[p + "wk.weight"].to(dtype=torch.bfloat16)
            scale_w = (r * d) ** -0.5
            ww_slice = (sd[p + "weights_proj.weight"].float()[g_start * r : g_end * r] * scale_w).to(torch.bfloat16)
            pieces = [wq_slice, wk_slice, ww_slice]
            pieces_qonly = [wq_slice, ww_slice]
            if self._sparse_has_inkling:
                rk = self._sparse_rel_rank
                wr_slice = sd[p + "wr.weight"].to(dtype=torch.bfloat16)[g_start * rk : g_end * rk]
                pieces.append(wr_slice)
                pieces_qonly.append(wr_slice)
                rel_tbl = sd[p + "pos_enc.rel_table"].float()[g_start:g_end].contiguous().to(device=dev)
                rel_tbl_bf16 = rel_tbl.to(dtype=torch.bfloat16).contiguous()
                rel_tbl_bf16_t = (
                    rel_tbl[0].t().contiguous().to(dtype=torch.bfloat16) if g_local == 1 else None
                )
                _STATE.extent = int(rel_tbl.shape[2])
                self.register_buffer("_idx_rel_table", rel_tbl, persistent=False)
                self.register_buffer("_idx_rel_table_bf16", rel_tbl_bf16, persistent=False)
                self.register_buffer("_idx_rel_table_bf16_t", rel_tbl_bf16_t, persistent=False)
            else:
                self.register_buffer("_idx_rel_table", None, persistent=False)
                self.register_buffer("_idx_rel_table_bf16", None, persistent=False)
                self.register_buffer("_idx_rel_table_bf16_t", None, persistent=False)

            wb_key = p + "weights_bias"
            if wb_key in sd and sd[wb_key] is not None:
                wb_slice = sd[wb_key].float()[g_start * r : g_end * r].contiguous().to(device=dev)
                self.register_buffer("_idx_w_bias", wb_slice, persistent=False)
            else:
                self.register_buffer("_idx_w_bias", None, persistent=False)

            def _pad_rows_align(t: Tensor, align: int) -> Tensor:
                if align <= 1:
                    return t.contiguous()
                rem = int(t.shape[0]) % align
                if rem == 0:
                    return t.contiguous()
                pad = torch.zeros((align - rem, int(t.shape[1])), dtype=t.dtype, device=t.device)
                return torch.cat([t, pad], dim=0).contiguous()

            wall = _pad_rows_align(torch.cat(pieces, dim=0), _IDX_WALL_ALIGN).to(device=dev)
            self.register_buffer("_idx_wall", wall, persistent=False)
            if _USE_IDX_QONLY:
                wall_qonly = _pad_rows_align(torch.cat(pieces_qonly, dim=0), _IDX_WALL_ALIGN).to(device=dev)
                self.register_buffer("_idx_wall_qonly", wall_qonly, persistent=False)
            else:
                wall_qonly = None
                self.register_buffer("_idx_wall_qonly", None, persistent=False)

            # Algebraically fold ResidualMLPAdapter or PreNormSwiGLUAdapter (down_proj @ wq/wk/ww)
            # into exact delta weights: w(x + down(act(up(norm(x))))) == w(x) + (w @ down)(act(up(norm(x)))),
            # zero extra AllReduce!
            ad_sd = ck.get("adapters")
            ad_spec = _extract_pair_adapter_spec(ad_sd, pair_id, dev, wq_slice.device)
            if ad_spec is not None:
                q_only_env = os.environ.get("SGLANG_SPARSE_Q_ONLY_MLP", "").strip().lower()
                if q_only_env in ("1", "true", "yes"):
                    q_only_mlp = True
                elif q_only_env in ("0", "false", "no"):
                    q_only_mlp = False
                elif "q_only_mlp" in ck:
                    q_only_mlp = bool(ck["q_only_mlp"])
                else:
                    # Legacy Track 1D/1E checkpoints saved before q_only_mlp metadata key was added
                    q_only_mlp = "qmlp" in os.path.basename(str(_STATE.ckpt_path)).lower()
                q_up, q_down_f, q_norm_ad, q_ad_type, q_bottleneck = ad_spec
                kad_sd = ck.get("k_adapters")
                kad_spec = _extract_pair_adapter_spec(kad_sd, pair_id, dev, wk_slice.device)
                has_sep_k = kad_spec is not None
                self.register_buffer("_idx_q_ad_up", q_up, persistent=False)
                self.register_buffer("_idx_q_ad_norm", q_norm_ad, persistent=False)

                wk_off = int(wq_slice.shape[0])
                wk_rows = int(wk_slice.shape[0])
                g_total = int(sd[p + "wq.weight"].shape[0]) // max(1, int(r * d))
                k_up = None
                k_down_f = None
                k_norm_ad = None
                k_bottleneck = 0
                if has_sep_k:
                    k_up, k_down_f, k_norm_ad, _, k_bottleneck = kad_spec
                d_wq, d_wk_in_q, d_ww, d_wr, wk_delta_raw, is_direct_q = _compute_pair_adapter_deltas(
                    wq_slice,
                    wk_slice,
                    ww_slice,
                    q_down_f,
                    k_down_f,
                    g_start=g_start,
                    g_end=g_end,
                    g_total=g_total,
                    r_heads=r,
                    key_dim=d,
                    scale_w=scale_w,
                    per_group_k=self._sparse_per_group_k,
                    q_only_mlp=q_only_mlp,
                    adapter_type_meta=str(ck.get("adapter_type", "")),
                    wr_slice=pieces[3] if self._sparse_has_inkling else None,
                )
                q_delta_pieces = [d_wq, d_wk_in_q, d_ww]
                qonly_delta_pieces = [d_wq, d_ww]
                if self._sparse_has_inkling and d_wr is not None:
                    q_delta_pieces.append(d_wr)
                    qonly_delta_pieces.append(d_wr)

                wall_q_delta = _pad_rows_align(torch.cat(q_delta_pieces, dim=0), _IDX_WALL_ALIGN).to(device=dev)
                self.register_buffer("_idx_wall_q_delta", wall_q_delta, persistent=False)

                wk_delta = None
                if has_sep_k and wk_delta_raw is not None:
                    wk_delta = wk_delta_raw.to(dtype=torch.bfloat16, device=dev).contiguous()
                    self.register_buffer("_idx_k_ad_up", k_up, persistent=False)
                    self.register_buffer("_idx_k_ad_norm", k_norm_ad, persistent=False)
                    self.register_buffer("_idx_wk_delta", wk_delta, persistent=False)
                elif (not q_only_mlp) and (not is_direct_q):
                    # Shared Q/K adapter: register k_only scatter entry using q_up & d_wk_in_q
                    wk_delta_shared = d_wk_in_q.to(device=dev).contiguous()
                    self.register_buffer("_idx_wk_delta", wk_delta_shared, persistent=False)
                    _STATE.wk_adapters[wall[wk_off : wk_off + wk_rows].data_ptr()] = (
                        q_up,
                        wk_delta_shared,
                        q_norm_ad,
                    )

                _STATE.has_adapters = True
                _STATE.wall_adapters[wall.data_ptr()] = (
                    q_up,
                    wall_q_delta,
                    q_norm_ad,
                    k_up,
                    wk_delta,
                    k_norm_ad,
                    wk_off,
                    wk_rows,
                )
                if has_sep_k and wk_delta is not None:
                    _STATE.wk_adapters[wall[wk_off : wk_off + wk_rows].data_ptr()] = (
                        k_up,
                        wk_delta,
                        k_norm_ad,
                    )
                # Zero-retrain norm_w fold + single-GEMM wall concatenation:
                # RMSNorm(x, gamma) @ up_w^T == inv_rms(x) * (x @ (up_w * gamma)^T)
                q_up_eff = (
                    (q_up.float() * q_norm_ad.float().unsqueeze(0)).to(torch.bfloat16).contiguous()
                    if q_norm_ad is not None
                    else q_up
                )
                k_up_eff = None
                if has_sep_k and k_up is not None:
                    k_up_eff = (
                        (k_up.float() * k_norm_ad.float().unsqueeze(0)).to(torch.bfloat16).contiguous()
                        if k_norm_ad is not None
                        else k_up
                    )
                cat_pieces = [wall, q_up_eff]
                if has_sep_k and k_up_eff is not None:
                    cat_pieces.append(k_up_eff)
                wall_cat = torch.cat(cat_pieces, dim=0).contiguous()
                self.register_buffer("_idx_wall_cat", wall_cat, persistent=False)
                _STATE.wall_cat_adapters[wall.data_ptr()] = {
                    "wall_cat": wall_cat,
                    "orig_rows": int(wall.shape[0]),
                    "q_rows": int(q_up_eff.shape[0]),
                    "q_has_norm": q_norm_ad is not None,
                    "q_delta": wall_q_delta,
                    "k_rows": int(k_up_eff.shape[0]) if k_up_eff is not None else 0,
                    "k_has_norm": k_norm_ad is not None,
                    "k_delta": wk_delta,
                    "wk_off": int(wk_off),
                    "wk_rows": int(wk_rows),
                }
                if has_sep_k and k_up_eff is not None and wk_delta is not None:
                    wk_cat = torch.cat([wall[wk_off : wk_off + wk_rows], k_up_eff], dim=0).contiguous()
                    self.register_buffer("_idx_wk_cat", wk_cat, persistent=False)
                    _STATE.wk_cat_adapters[wall[wk_off : wk_off + wk_rows].data_ptr()] = {
                        "wk_cat": wk_cat,
                        "wk_rows": int(wk_rows),
                        "k_has_norm": k_norm_ad is not None,
                        "wk_delta": wk_delta,
                    }
                elif (not q_only_mlp) and (not is_direct_q):
                    wk_cat = torch.cat([wall[wk_off : wk_off + wk_rows], q_up_eff], dim=0).contiguous()
                    self.register_buffer("_idx_wk_cat", wk_cat, persistent=False)
                    _STATE.wk_cat_adapters[wall[wk_off : wk_off + wk_rows].data_ptr()] = {
                        "wk_cat": wk_cat,
                        "wk_rows": int(wk_rows),
                        "k_has_norm": q_norm_ad is not None,
                        "wk_delta": wk_delta_shared,
                    }
                if wall_qonly is not None:
                    wall_qonly_delta = _pad_rows_align(
                        torch.cat(qonly_delta_pieces, dim=0), _IDX_WALL_ALIGN
                    ).to(device=dev)
                    self.register_buffer("_idx_wall_qonly_delta", wall_qonly_delta, persistent=False)
                    _STATE.wall_adapters[wall_qonly.data_ptr()] = (
                        q_up,
                        wall_qonly_delta,
                        q_norm_ad,
                        None,
                        None,
                        None,
                        0,
                        0,
                    )
                    wall_qonly_cat = torch.cat([wall_qonly, q_up_eff], dim=0).contiguous()
                    self.register_buffer("_idx_wall_qonly_cat", wall_qonly_cat, persistent=False)
                    _STATE.wall_cat_adapters[wall_qonly.data_ptr()] = {
                        "wall_cat": wall_qonly_cat,
                        "orig_rows": int(wall_qonly.shape[0]),
                        "q_rows": int(q_up_eff.shape[0]),
                        "q_has_norm": q_norm_ad is not None,
                        "q_delta": wall_qonly_delta,
                        "k_rows": 0,
                        "k_has_norm": False,
                        "k_delta": None,
                        "wk_off": 0,
                        "wk_rows": 0,
                    }
                if pair_id == 0 and tp_rank == 0:
                    mode_str = "q_only_mlp" if q_only_mlp else ("separate_qk_mlp" if has_sep_k else "shared_mlp")
                    ad_cls_name = (
                        "DirectSwiGLUAdapter"
                        if is_direct_q
                        else ("PreNormSwiGLUAdapter" if q_ad_type == "swiglu" else "ResidualMLPAdapter")
                    )
                    b_str = f"B_q={q_bottleneck}, B_k={k_bottleneck}" if has_sep_k else f"B={q_bottleneck}"
                    print(
                        f"[sglang_qwen38_sparse] Folded {ad_cls_name} ({mode_str}, {b_str}, "
                        f"fold_norm={int(_ADAPTER_FOLD_NORM)}) into indexer weights (zero extra AllReduce)",
                        flush=True,
                    )
            qn_key = p + "q_norm_weight"
            if self._sparse_q_rms_norm and qn_key in sd and sd[qn_key] is not None:
                qn_t = sd[qn_key].float().contiguous().to(device=dev)
            else:
                qn_t = torch.ones((d,), dtype=torch.float32, device=dev)
            self.register_buffer("_idx_q_norm", qn_t, persistent=False)
            self.register_buffer("_idx_k_norm_w", sd[p + "k_norm.weight"].float().contiguous().to(device=dev), persistent=False)
            kb_key = p + "k_norm.bias"
            kb_t = (
                sd[kb_key].float().contiguous().to(device=dev)
                if (kb_key in sd and sd[kb_key] is not None)
                else torch.zeros((d,), dtype=torch.float32, device=dev)
            )
            self.register_buffer("_idx_k_norm_b", kb_t, persistent=False)
            _STATE.leader_modules[pair_id] = self
            if _SYNC_ONLY_SLICE and _PRED_LAYER_OFFSET > 0 and os.environ.get("STUDY_FLOOR") != "1":
                _STATE.sync_schedule.update(
                    _build_sync_schedule_for_layer(
                        _SYNC_MODE,
                        layer_id,
                        _PRED_LAYER_OFFSET,
                        _STATE.attn_layers,
                        self,
                    )
                )
            elif _PRED_LAYER_OFFSET > 0 and layer_id >= _PRED_LAYER_OFFSET and os.environ.get("STUDY_FLOOR") != "1":
                _STATE.pred_target_by_linear_layer[layer_id - _PRED_LAYER_OFFSET] = self

    def _layer_uses_subpage(mod, q_per_req_val: int) -> bool:
        return _can_use_subpage_cuda(
            _STATE.ik_fp8,
            mod._sparse_key_dim,
            mod._sparse_g_local,
            mod._sparse_k_groups,
            mod._sparse_has_inkling,
            mod._sparse_act_mode,
            q_per_req_val,
            mod._sparse_r_heads,
            _STATE.k_budget,
            page_size=int(getattr(_STATE, "page_size", 0)),
        )

    def _layer_uses_c2f(mod, q_per_req_val: int) -> bool:
        return _can_use_c2f_topk(
            _STATE.ik_fp8,
            mod._sparse_key_dim,
            mod._sparse_g_local,
            mod._sparse_k_groups,
            mod._sparse_has_inkling,
            mod._sparse_act_mode,
            q_per_req_val,
            mod._sparse_r_heads,
            _STATE.k_budget,
            page_size=int(getattr(_STATE, "page_size", 0)),
            ik_is_d32_int4=_STATE.use_d32_int4,
            ik_is_d128_int4=_STATE.ik_int4_had,
            per_group_k=bool(mod._sparse_per_group_k),
        )

    from sglang.srt.model_executor.forward_context import get_attn_backend

    _use_fp8_o_fusion = (
        os.environ.get("SGLANG_FASTPATH_FP8_QUANT_FUSION", "0").strip() == "1"
        and os.environ.get("SGLANG_FASTPATH_FP8_OPROJ_FUSION", "1").strip() == "1"
    )
    _fused_sig_mul_fp8 = None
    if _use_fp8_o_fusion:
        from sparseattn.decode.fp8_quant_fusion import fused_sigmoid_mul_group128_fp8 as _fused_sig_mul_fp8

    def _run_gated_o_proj(self_mod, attn_output: Tensor, gate: Optional[Tensor]) -> Tensor:
        if self_mod.attn_output_gate:
            if (
                _fused_sig_mul_fp8 is not None
                and getattr(self_mod, "_fastpath_fp8_o_proj", False)
                and gate is not None
                and attn_output.ndim == 2
                and attn_output.shape[0] >= 4
                and attn_output.dtype == torch.bfloat16
                and (attn_output.shape[1] % 128 == 0)
            ):
                m_rows = attn_output.shape[0]
                q_o, s_o = _fused_sig_mul_fp8(attn_output, gate)
                output, _ = self_mod.o_proj((q_o, s_o))
                return output[:m_rows] if output.shape[0] != m_rows else output
            attn_output = qwen3_5.fused_sigmoid_mul(attn_output, gate, inplace=True)
        output, _ = self_mod.o_proj(attn_output)
        return output

    def _patched_self_attention(
        self,
        positions: Tensor,
        hidden_states: Tensor,
        forward_batch,
    ) -> Tensor:
        hs_for_qkv = hidden_states
        if isinstance(hidden_states, tuple) and len(hidden_states) == 3:
            hidden_states = hidden_states[0]
        # Wave 6B: Zero-Loss MTP Layer-64 Sparse KV Sharing (`is_nextn=True`):
        # Always handles `DRAFT_DECODE` (q=1), and when `SGLANG_SPARSE_MTP_EXTEND_SHARE=1`
        # also handles uniform-width `DRAFT_EXTEND_V2` (`q_per_req` in 1..8), eliminating
        # the dense full-context FA3 scan in MTP draft extend!
        if getattr(self, "_sparse_mtp_share", False):
            fmode = getattr(forward_batch, "forward_mode", None)
            bs_m = int(getattr(forward_batch, "batch_size", 0) or 0)
            is_mtp_decode = bool(fmode is not None and fmode.is_decode())
            is_mtp_extend = bool(fmode is not None and _SHARE_MTP_EXTEND and fmode.is_draft_extend_v2())
            if (fmode is not None and not fmode.is_idle()) and (is_mtp_decode or is_mtp_extend) and bs_m > 0:
                be = get_attn_backend()
                fa_be = be
                for _ in range(4):
                    if hasattr(fa_be, "forward_metadata"):
                        break
                    if hasattr(fa_be, "full_attn_backend") and fa_be.full_attn_backend is not None:
                        fa_be = fa_be.full_attn_backend
                    elif hasattr(fa_be, "attn_backend") and fa_be.attn_backend is not None:
                        fa_be = fa_be.attn_backend
                    else:
                        break
                _mtp_out_loc = getattr(forward_batch, "out_cache_loc", None)
                _mtp_seq_lens = getattr(forward_batch, "seq_lens", None)
                _mtp_rpi = getattr(forward_batch, "req_pool_indices", None)
                _mtp_rtt = _resolve_req_to_token(forward_batch, be, fa_be)
                kv_pool_m = (
                    getattr(forward_batch, "token_to_kv_pool", None)
                    or getattr(fa_be, "token_to_kv_pool", None)
                    or getattr(be, "token_to_kv_pool", None)
                )
                n_tok_m = int(_mtp_out_loc.shape[0]) if _mtp_out_loc is not None else 0
                q_per_req_m = (n_tok_m // bs_m) if (bs_m > 0 and n_tok_m > 0 and (n_tok_m % bs_m == 0)) else 0
                valid_q_m = (q_per_req_m == 1) if is_mtp_decode else (1 <= q_per_req_m <= 8)
                if (
                    hasattr(fa_be, "forward_metadata")
                    and getattr(fa_be, "topk", 1) <= 1
                    and valid_q_m
                    and kv_pool_m is not None
                    and _mtp_seq_lens is not None
                    and _mtp_rpi is not None
                    and _mtp_rtt is not None
                    and _STATE.mtp_sel_packed_buf is not None
                    and bs_m <= int(_STATE.mtp_sel_packed_buf.shape[0])
                    and _STATE.req_last_pair_packed is not None
                    and _STATE.req_last_pair_valid_len is not None
                    and _STATE._part_out_buf is not None
                    and _STATE._part_ml_buf is not None
                ):
                    if qwen3_5._is_cuda and self.attn_output_gate:
                        q, k, v, gate = self.forward_prepare_cuda_fused(
                            positions=positions, hidden_states=hidden_states
                        )
                    else:
                        q, k, v, gate = self.forward_prepare_native(
                            positions=positions, hidden_states=hidden_states
                        )
                    if int(q.shape[0]) != n_tok_m:
                        if staged:
                            raise RuntimeError("MTP query and output-slot row counts differ")
                        attn_output = self.attn(q, k, v, forward_batch)
                        if self.attn_output_gate:
                            attn_output = qwen3_5.fused_sigmoid_mul(attn_output, gate, inplace=True)
                        output, _ = self.o_proj(attn_output)
                        return output

                    kv_pool = kv_pool_m
                    q_3d = q.view(n_tok_m, self.attn.tp_q_head_num, self.attn.qk_head_dim)
                    k_3d = k.view(n_tok_m, self.attn.tp_k_head_num, self.attn.qk_head_dim)
                    v_3d = v.view(n_tok_m, self.attn.tp_v_head_num, self.attn.v_head_dim)
                    kv_pool.set_kv_buffer(
                        self.attn,
                        KVWriteLoc.for_layer(forward_batch, self.attn) if staged else _mtp_out_loc,
                        k_3d,
                        v_3d,
                        self.attn.k_scale,
                        self.attn.v_scale,
                    )
                    meta = fa_be.forward_metadata
                    total_lens = meta.cache_seqlens_int32[:bs_m]
                    raw_seq_lens = _mtp_seq_lens[:bs_m]
                    req_pool_indices = _mtp_rpi[:bs_m]
                    req_to_token = _mtp_rtt
                    mtp_sel = _STATE.mtp_sel_packed_buf[:bs_m]
                    g_loc = int(mtp_sel.shape[1])
                    k_mtp = int(mtp_sel.shape[2])
                    block_k = 512 if k_mtp >= 512 else 128
                    _mtp_dense_max = (
                        int(_STATE.sparse_min_len) + 16
                        if int(getattr(_STATE, "sparse_min_len", _STATE.k_budget)) > int(_STATE.k_budget)
                        else 0
                    )
                    _mtp_dense_above = int(getattr(_STATE, "sparse_dense_above_len", 0))
                    k_buf, v_buf = kv_pool.get_kv_buffer(self.attn.layer_id)
                    k_buf_3d = k_buf.view(-1, self.attn.tp_k_head_num, self.attn.qk_head_dim)
                    v_buf_3d = v_buf.view(-1, self.attn.tp_v_head_num, self.attn.v_head_dim)
                    _mtp_kv_slots = int(min(k_buf_3d.shape[0], v_buf_3d.shape[0]))
                    _build_mtp_shared_sparse_packed_kernel[
                        (triton.cdiv(k_mtp, block_k), bs_m * g_loc)
                    ](
                        req_pool_indices,
                        raw_seq_lens,
                        total_lens,
                        req_to_token,
                        _STATE.req_last_pair_packed,
                        _STATE.req_last_pair_valid_len,
                        mtp_sel,
                        req_to_token.stride(0),
                        int(_STATE.req_last_pair_packed.shape[0]),
                        g_loc,
                        _STATE.k_budget,
                        k_mtp,
                        TAIL_LEN=64,
                        BLOCK_K=block_k,
                        DENSE_MAX_LEN=_mtp_dense_max,
                        DENSE_ABOVE_LEN=_mtp_dense_above,
                        RTT_ROWS=int(req_to_token.shape[0]),
                        RTT_COLS=int(req_to_token.shape[1]),
                        KV_POOL_SLOTS=_mtp_kv_slots,
                        num_warps=4,
                    )
                    out_3d = torch.empty_like(q_3d)
                    _mtp_fa_pt = getattr(meta, "page_table", None)
                    _mtp_page_size = int(getattr(fa_be, "page_size", 0) or getattr(_STATE, "page_size", 0) or 0)
                    run_sgl_sparse_gqa_multi_q(
                        q_3d,
                        k_buf_3d,
                        v_buf_3d,
                        mtp_sel,
                        raw_seq_lens,
                        total_lens,
                        out_3d,
                        _STATE._part_out_buf,
                        _STATE._part_ml_buf,
                        q_per_req=q_per_req_m,
                        scale=float(self.attn.scaling),
                        req_pool_indices=req_pool_indices,
                        req_to_token=req_to_token,
                        dense_max_len=_mtp_dense_max,
                        dense_above_len=_mtp_dense_above,
                        sel_is_sorted_packed=False,
                        fa_page_table=_mtp_fa_pt,
                        page_size=_mtp_page_size,
                        dense_above_backend=getattr(_STATE, "sparse_dense_above_backend", None),
                        dense_slot_buf=_STATE._dense_above_slot_buf,
                        dense_fa3_cseq_buf=_STATE._dense_above_fa3_cseq_buf,
                    )
                    if not torch.cuda.is_current_stream_capturing():
                        _STATE.mtp_sparse_decode_steps += 1
                    attn_output = out_3d.view(n_tok_m, -1)
                    if self.attn_output_gate:
                        attn_output = qwen3_5.fused_sigmoid_mul(attn_output, gate, inplace=True)
                    output, _ = self.o_proj(attn_output)
                    return output
            if staged and (is_mtp_decode or is_mtp_extend) and bs_m > 0 and not fmode.is_idle():
                raise RuntimeError("MTP sparse selection unavailable on the staged decode path")
            return orig_self_attn(
                self, positions=positions, hidden_states=hs_for_qkv, forward_batch=forward_batch
            )

        if not getattr(self, "_sparse_enabled", False):
            return orig_self_attn(self, positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)

        fmode = getattr(forward_batch, "forward_mode", None)
        if forward_batch is None or fmode is None or (hasattr(fmode, "is_idle") and fmode.is_idle()):
            return orig_self_attn(self, positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)

        be = get_attn_backend()
        # Unwrap HybridLinearAttnBackend (`full_attn_backend`) and/or speculative wrappers (`attn_backend`)
        fa_be = be
        for _ in range(4):
            if hasattr(fa_be, "forward_metadata"):
                break
            if hasattr(fa_be, "full_attn_backend") and fa_be.full_attn_backend is not None:
                fa_be = fa_be.full_attn_backend
            elif hasattr(fa_be, "attn_backend") and fa_be.attn_backend is not None:
                fa_be = fa_be.attn_backend
            else:
                break

        kv_pool = (
            getattr(forward_batch, "token_to_kv_pool", None)
            or getattr(fa_be, "token_to_kv_pool", None)
            or getattr(be, "token_to_kv_pool", None)
        )
        if kv_pool is None:
            if staged:
                raise RuntimeError("Sparse attention requires the full-attention KV pool")
            return orig_self_attn(self, positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
        total_slots = int(kv_pool.get_key_buffer(self.attn.layer_id).shape[0])
        bs = int(getattr(forward_batch, "batch_size", 0) or 0)
        if self._sparse_pair_id not in _STATE.ik_pools:
            if torch.cuda.is_current_stream_capturing():
                if staged:
                    raise RuntimeError("Sparse indexer pools must be initialized before graph capture")
                return orig_self_attn(self, positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
            max_ctx = int(getattr(fa_be, "max_context_len", None) or getattr(be, "max_context_len", None) or 262144)
            min_bs_cap = int(os.environ.get("QWEN38_SPARSE_BS_CAP", "128"))
            _rtt_init = _resolve_req_to_token(forward_batch, be, fa_be)
            max_reqs_fb = int(_rtt_init.shape[0]) if _rtt_init is not None else 512
            bs_cap = _resolve_init_bs_cap(
                bs,
                fa_be,
                be,
                forward_batch,
                max_reqs_fb=max_reqs_fb,
                min_bs_cap=min_bs_cap,
            )
            _STATE.ensure_static_pools(
                total_slots,
                bs_cap,
                max_ctx,
                hidden_states.device,
                max_reqs=max_reqs_fb,
                page_size=int(getattr(fa_be, "page_size", None) or getattr(be, "page_size", 1) or 1),
            )
            if self._sparse_attn_ord == 0:
                _STATE.dump_stats()

        n_tok_in = int(hidden_states.shape[0])
        is_decode_1 = bool(fmode.is_decode() and bs > 0 and n_tok_in == bs)
        _verify_q = (n_tok_in // bs) if (bs > 0 and n_tok_in >= bs and (n_tok_in % bs) == 0) else 0
        is_verify_multi = bool(
            fmode.is_target_verify()
            and getattr(fa_be, "topk", 1) <= 1
            and bs > 0
            and 1 <= _verify_q <= 8
        )

        # Optional bitwise-exact intra-layer overlap (`SGLANG_SPARSE_INTRA_OVERLAP=1`):
        # Launch indexer_proj + norm_split_scatter + W6_fp8tc + sr3 TopK on `_STATE.idx_stream`
        # concurrently with `forward_prepare_cuda_fused (qkv_proj + QK-norm + RoPE) + set_kv_buffer`!
        ov_idx_stream = None
        ov_cur_stream = None
        ov_sel_out = None
        ov_meta_tuple = None
        pred_needs_exact_ik = False
        _pred_entry = (
            _STATE.pred_pending.pop(self._sparse_pair_id, None)
            if ((is_decode_1 or is_verify_multi) and self._sparse_is_leader)
            else None
        )
        if (
            staged and _PRED_LAYER_OFFSET and (is_decode_1 or is_verify_multi)
            and self._sparse_is_leader and _pred_entry is None
        ):
            raise RuntimeError(f"Missing predictive selection at attention layer {self.layer_id}")
        if _pred_entry is not None:
            ov_cur_stream, ov_idx_stream, ov_sel_out, ov_meta_tuple = _pred_entry
            pred_needs_exact_ik = True
        elif (
            _INTRA_LAYER_OVERLAP
            and (is_decode_1 or is_verify_multi)
            and self._sparse_is_leader
            and _STATE.idx_stream is not None
            and getattr(forward_batch, "seq_lens", None) is not None
            and getattr(forward_batch, "req_pool_indices", None) is not None
        ):
            q_per_req_ov = _verify_q if is_verify_multi else 1
            meta_ov = fa_be.forward_metadata
            raw_seq_lens_ov = forward_batch.seq_lens[:bs]
            _cs_ov = getattr(meta_ov, "cache_seqlens_int32", None)
            total_lens_ov = (
                _cs_ov[:bs]
                if _cs_ov is not None
                else ((raw_seq_lens_ov + q_per_req_ov) if is_verify_multi else raw_seq_lens_ov)
            )
            req_pool_indices_ov = forward_batch.req_pool_indices[:bs]
            _rtt_ov = _resolve_req_to_token(forward_batch, be, fa_be)
            max_ctx_ov = int(
                getattr(fa_be, "max_context_len", None) or getattr(be, "max_context_len", None) or 262144
            )
            score_stride_ov = ((max_ctx_ov + 255) // 256) * 256
            ov_meta_tuple = (raw_seq_lens_ov, total_lens_ov, req_pool_indices_ov, _rtt_ov, score_stride_ov)
            pid_ov = self._sparse_pair_id
            hs_2d_ov = hidden_states.reshape(n_tok_in, hidden_states.shape[-1])
            use_sp_ov = _layer_uses_subpage(self, q_per_req_ov)
            use_c2f_ov = _layer_uses_c2f(self, q_per_req_ov)
            fast_sel_ov = None if (use_sp_ov or use_c2f_ov) else _STATE.get_fast_selector(hs_2d_ov.device)
            if not (use_sp_ov or use_c2f_ov):
                assert fast_sel_ov is not None and getattr(fast_sel_ov, "has_sr", False), (
                    "Hopper FastPagedSelector sr3 required!"
                )
            ov_sel_out = _STATE.pair_sel_packed_buf[pid_ov][:bs]
            save_for_mtp_ov = bool(_SHARE_MTP_LAST_PAIR and getattr(self, "_sparse_is_last_pair", False))
            ir_pool_ov = (
                _STATE._ir_bf16_buf
                if (_USE_W5_INDEXER and _STATE._ir_bf16_buf is not None)
                else _STATE._ir_buf
            )
            ov_cur_stream = torch.cuda.current_stream()
            ov_idx_stream = _STATE.idx_stream
            is_cap_ov = torch.cuda.is_current_stream_capturing()
            ov_idx_stream.wait_stream(ov_cur_stream)
            with torch.cuda.stream(ov_idx_stream):
                if self._sparse_attn_ord == 0 or _STATE._step_active_pos is None:
                    _STATE._step_active_pos = _STATE.compute_step_active_pos(raw_seq_lens_ov, total_lens_ov)
                iq_ov, iw_ov, ir_ov = run_fused_indexer_proj_and_scatter(
                    hs_2d_ov,
                    self._idx_wall,
                    self._idx_q_norm,
                    self._idx_k_norm_w,
                    self._idx_k_norm_b,
                    forward_batch.out_cache_loc,
                    _STATE.ik_pools[pid_ov],
                    _STATE._iq_buf,
                    _STATE._iw_buf,
                    ir_pool_ov,
                    save_ik=True,
                    has_inkling=self._sparse_has_inkling,
                    g_local=self._sparse_g_local,
                    r_heads=self._sparse_r_heads,
                    d_dim=self._sparse_key_dim,
                    rel_rank=self._sparse_rel_rank,
                    k_groups=self._sparse_k_groups,
                    q_rms_norm=self._sparse_q_rms_norm,
                    k_rms_norm=self._sparse_k_rms_norm,
                    w_bias=self._idx_w_bias,
                    positions=positions,
                    rope_cos=_STATE._rope_cos_cache,
                    rope_sin=_STATE._rope_sin_cache,
                    rope_dim=self._sparse_rope_dim,
                    ik_scale_pool=_STATE.ik_scale_pools[pid_ov],
                    k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                )
                select_sgl_packed_slots_multi_q(
                    iq_ov,
                    iw_ov,
                    ir_ov if self._sparse_has_inkling else None,
                    self._idx_rel_table,
                    _STATE.ik_pools[pid_ov],
                    req_pool_indices_ov,
                    raw_seq_lens_ov,
                    total_lens_ov,
                    _rtt_ov,
                    _STATE._score_buf,
                    _STATE._sel_pos_buf,
                    ov_sel_out,
                    q_per_req=q_per_req_ov,
                    score_stride=score_stride_ov,
                    k_budget=_STATE.k_budget,
                    sink_tokens=_STATE.sink_tokens,
                    local_window=_STATE.local_window,
                    fast_selector=fast_sel_ov,
                    scores_bf16_buf=_STATE._score_bf16_buf,
                    sample_f32_buf=_STATE._sample_f32_buf,
                    rel_table_bf16=self._idx_rel_table_bf16,
                    rel_table_bf16_t=self._idx_rel_table_bf16_t,
                    precomputed_active_pos=_STATE._step_active_pos,
                    precomputed_tile_prefix=_STATE._step_tile_prefix,
                    precomputed_page_prefix=_STATE._step_d16_page_prefix,
                    precomputed_page_prefix_k=_STATE._step_d16_page_prefix_k,
                    sel_pos_i32_buf=_STATE._sel_pos_i32_buf,
                    req_last_pair_packed=(_STATE.req_last_pair_packed if save_for_mtp_ov else None),
                    req_last_pair_valid_len=(_STATE.req_last_pair_valid_len if save_for_mtp_ov else None),
                    act_mode=self._sparse_act_mode,
                    per_group_k=self._sparse_per_group_k,
                    k_groups=self._sparse_k_groups,
                    ik_scale_pool=_STATE.ik_scale_pools[pid_ov],
                    subpage_scores_buf=_STATE._subpage_scores_buf,
                    subpage_q_h_buf=_STATE._subpage_q_h_buf,
                    subpage_w_h_buf=_STATE._subpage_w_h_buf,
                    subpage_page_prefix_buf=_STATE._subpage_page_prefix_buf,
                    c2f_chunk_max_buf=_STATE._c2f_chunk_max_buf,
                    k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                    cursor_state=(_STATE._induction_cursor if _INDUCTION_CURSOR else None),
                    cursor_slot_id=pid_ov,
                )
            _STATE.pair_current_sel[pid_ov] = ov_sel_out
            if self._sparse_attn_ord == 0 and not is_cap_ov:
                if is_verify_multi:
                    _STATE.sparse_verify_steps += 1
                else:
                    _STATE.sparse_decode_steps += 1
                if ((_STATE.sparse_verify_steps + _STATE.sparse_decode_steps) & 63) == 1:
                    _STATE.dump_stats()

        # Prepare Q, K, V, Gate identically to SGLang's CUDA fused path:
        if qwen3_5._is_cuda and self.attn_output_gate:
            q, k, v, gate = self.forward_prepare_cuda_fused(positions=positions, hidden_states=hs_for_qkv)
        else:
            q, k, v, gate = self.forward_prepare_native(positions=positions, hidden_states=hs_for_qkv)

        n_tok = int(q.shape[0])
        if n_tok != n_tok_in:
            is_decode_1 = bool(fmode.is_decode() and bs > 0 and n_tok == bs)
            _verify_q = (n_tok // bs) if (bs > 0 and n_tok >= bs and (n_tok % bs) == 0) else 0
            is_verify_multi = bool(
                fmode.is_target_verify()
                and getattr(fa_be, "topk", 1) <= 1
                and bs > 0
                and 1 <= _verify_q <= 8
            )

        if staged and _is_sparse_decode_or_verify_batch(forward_batch) and not (is_decode_1 or is_verify_multi):
            raise RuntimeError("Sparse verify requires uniform rows and eagle top-k=1")

        # Prefill / Extend / Draft-Extend:
        if not (is_decode_1 or is_verify_multi):
            if self._sparse_attn_ord == 0:
                _STATE.invalidate_step_caches()
            pid = self._sparse_pair_id
            _is_cap_ext = torch.cuda.is_current_stream_capturing()
            _ext_out_loc = getattr(forward_batch, "out_cache_loc", None)
            _ext_rpi = getattr(forward_batch, "req_pool_indices", None)
            # Page-32 Hopper FA3 Sparse Prefill (K=4096, L0-dense, exact causality for arbitrary prefix/ext)
            _p32_outer_ok = bool(
                _SPARSE_PREFILL_P32
                and not _is_cap_ext
                and fmode.is_extend()
                and not fmode.is_draft_extend_v2()
                and bs > 0
                and n_tok > 0
                and _ext_out_loc is not None
                and _ext_rpi is not None
            )
            if _SPARSE_PREFILL_P32 and not _p32_outer_ok and self._sparse_attn_ord == 0 and n_tok >= 64 and os.environ.get("SGLANG_SPARSE_PREFILL_P32_DEBUG", "0") == "1":
                _miss_n = getattr(_STATE, "_p32_miss_prints", 0)
                if _miss_n < 5:
                    _STATE._p32_miss_prints = _miss_n + 1
                    print(
                        f"[sparse_prefill_p32:SKIP_OUTER] fmode={fmode} is_ext={fmode.is_extend()} "
                        f"is_de2={fmode.is_draft_extend_v2()} cap={_is_cap_ext} "
                        f"bs={bs} n_tok={n_tok} out_loc={_ext_out_loc is not None}",
                        flush=True,
                    )
            if _p32_outer_ok:
                ext_seq_c = getattr(forward_batch, "extend_seq_lens_cpu", None)
                ext_pref_c = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                if ext_seq_c is None or ext_pref_c is None:
                    cached_p32_lens = getattr(forward_batch, "_sparse_p32_lens_cpu", None)
                    if cached_p32_lens is not None:
                        ext_seq_c, ext_pref_c = cached_p32_lens
                    else:
                        ext_seq_g = getattr(forward_batch, "extend_seq_lens", None)
                        ext_pref_g = getattr(forward_batch, "extend_prefix_lens", None)
                        if ext_seq_g is not None and ext_pref_g is not None:
                            ext_seq_c = [int(x) for x in ext_seq_g[:bs].detach().cpu().tolist()]
                            ext_pref_c = [int(x) for x in ext_pref_g[:bs].detach().cpu().tolist()]
                            try:
                                forward_batch._sparse_p32_lens_cpu = (ext_seq_c, ext_pref_c)
                            except Exception:
                                pass
                if ext_seq_c is not None and ext_pref_c is not None:
                    ext_lens_p32 = [int(x) for x in ext_seq_c[:bs]]
                    pref_lens_p32 = [int(x) for x in ext_pref_c[:bs]]
                else:
                    ext_lens_p32 = []
                    pref_lens_p32 = []
                n_real = sum(ext_lens_p32)
                max_tot_p32 = max((p_l + e_l for p_l, e_l in zip(pref_lens_p32, ext_lens_p32)), default=0)
                max_ext_p32 = max(ext_lens_p32, default=0)
                req_to_token_p32 = _resolve_req_to_token(forward_batch, be, fa_be)
                _p32_inner_ok = bool(
                    req_to_token_p32 is not None
                    and 0 < n_real <= n_tok
                    and max_tot_p32 > max(_SPARSE_PREFILL_P32_K, _SPARSE_PREFILL_P32_MIN_LEN)
                    and max_ext_p32 >= _SPARSE_PREFILL_P32_Q_BLOCK
                )
                if not _p32_inner_ok and self._sparse_attn_ord == 0 and n_tok >= 64 and os.environ.get("SGLANG_SPARSE_PREFILL_P32_DEBUG", "0") == "1":
                    _miss_i = getattr(_STATE, "_p32_inner_miss_prints", 0)
                    if _miss_i < 5:
                        _STATE._p32_inner_miss_prints = _miss_i + 1
                        print(
                            f"[sparse_prefill_p32:SKIP_INNER] bs={bs} n_tok={n_tok} n_real={n_real} "
                            f"ext={ext_lens_p32[:4]} pref={pref_lens_p32[:4]} max_tot={max_tot_p32} "
                            f"max_ext={max_ext_p32} ext_seq_g={getattr(forward_batch, 'extend_seq_lens', None) is not None} "
                            f"ext_pref_g={getattr(forward_batch, 'extend_prefix_lens', None) is not None}",
                            flush=True,
                        )
                if _p32_inner_ok:
                    from sparseattn.decode.sparse_prefill_page32 import (
                        build_page32_prefill_plan,
                        execute_page32_sparse_prefill,
                    )

                    req_to_token = req_to_token_p32
                    if self._sparse_is_leader:
                        if not _STATE._ext_slots_reset_done:
                            _reset_extend_req_state(
                                _ext_rpi,
                                bs,
                                slot_id=pid,
                                reset_last_pair=bool(getattr(self, "_sparse_is_last_pair", False)),
                            )
                        hs_real = hidden_states.reshape(n_tok, hidden_states.shape[-1])[:n_real]
                        pos_real = positions[:n_real] if positions is not None else None
                        loc_real = _ext_out_loc[:n_real]
                        ir_pool = (
                            _STATE._ir_bf16_buf
                            if (_USE_W5_INDEXER and _STATE._ir_bf16_buf is not None)
                            else _STATE._ir_buf
                        )
                        iq_p32, iw_p32, _ = run_fused_indexer_proj_and_scatter(
                            hs_real,
                            self._idx_wall,
                            self._idx_q_norm,
                            self._idx_k_norm_w,
                            self._idx_k_norm_b,
                            loc_real,
                            _STATE.ik_pools[pid],
                            _STATE._iq_buf,
                            _STATE._iw_buf,
                            ir_pool,
                            save_ik=True,
                            has_inkling=self._sparse_has_inkling,
                            g_local=self._sparse_g_local,
                            r_heads=self._sparse_r_heads,
                            d_dim=self._sparse_key_dim,
                            rel_rank=self._sparse_rel_rank,
                            k_groups=self._sparse_k_groups,
                            q_rms_norm=self._sparse_q_rms_norm,
                            k_rms_norm=self._sparse_k_rms_norm,
                            w_bias=self._idx_w_bias,
                            positions=pos_real,
                            rope_cos=_STATE._rope_cos_cache,
                            rope_sin=_STATE._rope_sin_cache,
                            rope_dim=self._sparse_rope_dim,
                            ik_scale_pool=_STATE.ik_scale_pools[pid],
                            k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                        )
                        req_slots_cpu = [int(x) for x in _ext_rpi[:bs].detach().cpu().tolist()]
                        p32_plans = build_page32_prefill_plan(
                            iq=iq_p32,
                            iw=iw_p32,
                            ik_pool=_STATE.ik_pools[pid],
                            ik_scale_pool=_STATE.ik_scale_pools[pid] if _STATE.ik_fp8 else None,
                            req_slots_cpu=req_slots_cpu,
                            pref_lens_cpu=pref_lens_p32,
                            ext_lens_cpu=ext_lens_p32,
                            req_to_token=req_to_token,
                            rope_cos=_STATE._rope_cos_cache,
                            rope_sin=_STATE._rope_sin_cache,
                            rope_dim=self._sparse_rope_dim,
                            k_keep=_SPARSE_PREFILL_P32_K,
                            q_blk=_SPARSE_PREFILL_P32_Q_BLOCK,
                            page_size=32,
                            local_window=_STATE.local_window,
                            min_len=_SPARSE_PREFILL_P32_MIN_LEN,
                            mode=_SPARSE_PREFILL_P32_MODE,
                            act_mode=self._sparse_act_mode,
                        )
                        _STATE.pair_prefill_sel[pid] = p32_plans
                        if self._sparse_attn_ord == 0:
                            _STATE.ik_scatter_calls += 1
                            _STATE.sparse_prefill_steps += 1
                            if _STATE.sparse_prefill_steps == 1:
                                print(
                                    f"[sparse_prefill_p32] First Page-32 sparse prefill fired "
                                    f"(bs={bs}, n_real={n_real}, max_tot={max_tot_p32}, K={_SPARSE_PREFILL_P32_K}, mode={_SPARSE_PREFILL_P32_MODE})",
                                    flush=True,
                                )
                    else:
                        p32_plans = _STATE.pair_prefill_sel[pid]

                    # L0-dense (or first N full-attn layers dense) for maximum accuracy:
                    if self._sparse_attn_ord < _SPARSE_PREFILL_P32_DENSE_LAYERS:
                        attn_output = self.attn(q, k, v, forward_batch)
                        if self.attn_output_gate:
                            attn_output = qwen3_5.fused_sigmoid_mul(attn_output, gate, inplace=True)
                        output, _ = self.o_proj(attn_output)
                        return output

                    q_3d_all = q.view(n_tok, self.attn.tp_q_head_num, self.attn.qk_head_dim)
                    k_3d_all = k.view(n_tok, self.attn.tp_k_head_num, self.attn.qk_head_dim)
                    v_3d_all = v.view(n_tok, self.attn.tp_v_head_num, self.attn.v_head_dim)
                    kv_pool.set_kv_buffer(
                        self.attn,
                        _ext_out_loc[:n_real],
                        k_3d_all[:n_real],
                        v_3d_all[:n_real],
                        self.attn.k_scale,
                        self.attn.v_scale,
                    )
                    k_buf, v_buf = kv_pool.get_kv_buffer(self.attn.layer_id)
                    k_buf_3d = k_buf.view(-1, self.attn.tp_k_head_num, self.attn.qk_head_dim)
                    v_buf_3d = v_buf.view(-1, self.attn.tp_v_head_num, self.attn.v_head_dim)
                    out_real = execute_page32_sparse_prefill(
                        q_3d=q_3d_all[:n_real],
                        k_3d=k_3d_all[:n_real],
                        v_3d=v_3d_all[:n_real],
                        k_buf_3d=k_buf_3d,
                        v_buf_3d=v_buf_3d,
                        plans=p32_plans,
                        req_to_token=req_to_token,
                        scale=float(self.attn.scaling),
                        q_blk=_SPARSE_PREFILL_P32_Q_BLOCK,
                        page_size=32,
                    )
                    if n_real == n_tok:
                        attn_output = out_real.view(n_tok, -1)
                    else:
                        out_full = torch.zeros_like(q_3d_all)
                        out_full[:n_real] = out_real
                        attn_output = out_full.view(n_tok, -1)
                    if self.attn_output_gate:
                        attn_output = qwen3_5.fused_sigmoid_mul(attn_output, gate, inplace=True)
                    output, _ = self.o_proj(attn_output)
                    return output

            # Check whether legacy chunked Sparse Prefill should run for this EXTEND batch:
            do_sparse_prefill = False
            ext_lens_cpu = None
            pref_lens_cpu = None
            req_to_token_sp = None
            if (
                _SPARSE_PREFILL_ENABLED
                and not _is_cap_ext
                and fmode.is_extend()
                and not fmode.is_draft_extend_v2()
                and bs > 0
                and n_tok > 0
                and _ext_out_loc is not None
                and _ext_rpi is not None
                and getattr(forward_batch, "extend_seq_lens_cpu", None) is not None
                and getattr(forward_batch, "extend_prefix_lens_cpu", None) is not None
            ):
                req_to_token_sp = _resolve_req_to_token(forward_batch, be, fa_be)
                ext_lens_cpu = [int(x) for x in forward_batch.extend_seq_lens_cpu[:bs]]
                pref_lens_cpu = [int(x) for x in forward_batch.extend_prefix_lens_cpu[:bs]]
                if req_to_token_sp is not None and sum(ext_lens_cpu) == n_tok:
                    max_tot = max((p_l + e_l for p_l, e_l in zip(pref_lens_cpu, ext_lens_cpu)), default=0)
                    if max_tot > max(_STATE.k_budget, _SPARSE_PREFILL_MIN_LEN):
                        do_sparse_prefill = True

            if do_sparse_prefill:
                q_3d = q.view(n_tok, self.attn.tp_q_head_num, self.attn.qk_head_dim)
                k_3d = k.view(n_tok, self.attn.tp_k_head_num, self.attn.qk_head_dim)
                v_3d = v.view(n_tok, self.attn.tp_v_head_num, self.attn.v_head_dim)
                kv_pool.set_kv_buffer(
                    self.attn,
                    _ext_out_loc,
                    k_3d,
                    v_3d,
                    self.attn.k_scale,
                    self.attn.v_scale,
                )
                req_to_token = req_to_token_sp
                if self._sparse_is_leader:
                    if not _STATE._ext_slots_reset_done:
                        _reset_extend_req_state(
                            _ext_rpi,
                            bs,
                            slot_id=pid,
                            reset_last_pair=bool(getattr(self, "_sparse_is_last_pair", False)),
                        )
                    hs_2d = hidden_states.reshape(n_tok, hidden_states.shape[-1])
                    ir_pool = (
                        _STATE._ir_bf16_buf
                        if (_USE_W5_INDEXER and _STATE._ir_bf16_buf is not None)
                        else _STATE._ir_buf
                    )
                    iq, iw, ir = run_fused_indexer_proj_and_scatter(
                        hs_2d,
                        self._idx_wall,
                        self._idx_q_norm,
                        self._idx_k_norm_w,
                        self._idx_k_norm_b,
                        _ext_out_loc,
                        _STATE.ik_pools[pid],
                        _STATE._iq_buf,
                        _STATE._iw_buf,
                        ir_pool,
                        save_ik=True,
                        has_inkling=self._sparse_has_inkling,
                        g_local=self._sparse_g_local,
                        r_heads=self._sparse_r_heads,
                        d_dim=self._sparse_key_dim,
                        rel_rank=self._sparse_rel_rank,
                        k_groups=self._sparse_k_groups,
                        q_rms_norm=self._sparse_q_rms_norm,
                        k_rms_norm=self._sparse_k_rms_norm,
                        w_bias=self._idx_w_bias,
                        positions=positions,
                        rope_cos=_STATE._rope_cos_cache,
                        rope_sin=_STATE._rope_sin_cache,
                        rope_dim=self._sparse_rope_dim,
                        ik_scale_pool=_STATE.ik_scale_pools[pid],
                        k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                    )
                    fast_sel = _STATE.get_fast_selector(hs_2d.device)
                    assert fast_sel is not None and getattr(fast_sel, "has_sr_bf16", False), (
                        "Hopper FastPagedSelector sr3 bf16 required for Sparse Prefill!"
                    )
                    req_slots_cpu = [int(x) for x in _ext_rpi[:bs].detach().cpu().tolist()]
                    pref_pack = select_sgl_prefill_packed_chunks(
                        iq,
                        iw,
                        ir if self._sparse_has_inkling else None,
                        self._idx_rel_table_bf16,
                        self._idx_rel_table_bf16_t,
                        _STATE.ik_pools[pid],
                        _STATE.ik_scale_pools[pid],
                        req_slots_cpu,
                        pref_lens_cpu,
                        ext_lens_cpu,
                        req_to_token,
                        _STATE._score_bf16_buf,
                        _STATE._sample_f32_buf,
                        k_budget=_STATE.k_budget,
                        sink_tokens=_STATE.sink_tokens,
                        local_window=_STATE.local_window,
                        fast_selector=fast_sel,
                        act_mode=self._sparse_act_mode,
                        per_group_k=self._sparse_per_group_k,
                        k_groups=self._sparse_k_groups,
                        q_blk_req=_SPARSE_PREFILL_Q_BLOCK,
                    )
                    _STATE.pair_prefill_sel[pid] = pref_pack
                    if self._sparse_attn_ord == 0:
                        _STATE.ik_scatter_calls += 1
                        _STATE.sparse_prefill_steps += 1
                else:
                    pref_pack = _STATE.pair_prefill_sel[pid]

                sel_packed_all, sub_cid, sub_qs, sub_qc, sub_ps, chunk_tl = pref_pack
                k_buf, v_buf = kv_pool.get_kv_buffer(self.attn.layer_id)
                k_buf_3d = k_buf.view(-1, self.attn.tp_k_head_num, self.attn.qk_head_dim)
                v_buf_3d = v_buf.view(-1, self.attn.tp_v_head_num, self.attn.v_head_dim)
                out_3d = torch.empty_like(q_3d)
                run_sgl_sparse_prefill_gqa(
                    q_3d,
                    k_buf_3d,
                    v_buf_3d,
                    sel_packed_all,
                    sub_cid,
                    sub_qs,
                    sub_qc,
                    sub_ps,
                    chunk_tl,
                    out_3d,
                    scale=float(self.attn.scaling),
                )
                attn_output = out_3d.view(n_tok, -1)
                if self.attn_output_gate:
                    attn_output = qwen3_5.fused_sigmoid_mul(attn_output, gate, inplace=True)
                output, _ = self.o_proj(attn_output)
                return output

            if self._sparse_is_leader and n_tok > 0:
                if (
                    (not _is_cap_ext)
                    and (not _is_in_breakable_cuda_graph())
                    and (not _STATE._ext_slots_reset_done)
                ):
                    _reset_extend_req_state(
                        _ext_rpi,
                        bs,
                        slot_id=pid,
                        reset_last_pair=bool(getattr(self, "_sparse_is_last_pair", False)),
                    )
                hs_2d = hidden_states.reshape(-1, hidden_states.shape[-1])
                wk_off = self._sparse_g_local * self._sparse_r_heads * self._sparse_key_dim
                wk_rows = self._sparse_k_groups * self._sparse_key_dim
                wk_view = self._idx_wall[wk_off : wk_off + wk_rows]
                _ext_k_stream = None
                _ext_cur_stream = None
                if _ext_out_loc is not None:
                    if (
                        _PREFILL_K_OVERLAP
                        and _STATE.idx_stream is not None
                        and not _is_cap_ext
                    ):
                        _ext_cur_stream = torch.cuda.current_stream()
                        _ext_k_stream = _STATE.idx_stream
                        _ext_k_stream.wait_stream(_ext_cur_stream)
                        hs_2d.record_stream(_ext_k_stream)
                        _ext_out_loc.record_stream(_ext_k_stream)
                        if positions is not None:
                            positions.record_stream(_ext_k_stream)
                        with torch.cuda.stream(_ext_k_stream):
                            run_k_only_indexer_scatter(
                                hs_2d,
                                wk_view,
                                self._idx_k_norm_w,
                                self._idx_k_norm_b,
                                _ext_out_loc,
                                _STATE.ik_pools[pid],
                                k_groups=self._sparse_k_groups,
                                k_rms_norm=self._sparse_k_rms_norm,
                                positions=positions,
                                rope_cos=_STATE._rope_cos_cache,
                                rope_sin=_STATE._rope_sin_cache,
                                rope_dim=self._sparse_rope_dim,
                                ik_scale_pool=_STATE.ik_scale_pools[pid],
                                k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                            )
                    else:
                        run_k_only_indexer_scatter(
                            hs_2d,
                            wk_view,
                            self._idx_k_norm_w,
                            self._idx_k_norm_b,
                            _ext_out_loc,
                            _STATE.ik_pools[pid],
                            k_groups=self._sparse_k_groups,
                            k_rms_norm=self._sparse_k_rms_norm,
                            positions=positions,
                            rope_cos=_STATE._rope_cos_cache,
                            rope_sin=_STATE._rope_sin_cache,
                            rope_dim=self._sparse_rope_dim,
                            ik_scale_pool=_STATE.ik_scale_pools[pid],
                            k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                        )
                    if self._sparse_attn_ord == 0 and not _is_cap_ext:
                        _STATE.ik_scatter_calls += 1
                        _STATE.dense_extend_steps += 1
            else:
                _ext_k_stream = None
                _ext_cur_stream = None
            if (
                _STATE.attn_layers
                and self._sparse_attn_ord == (len(_STATE.attn_layers) - 1)
            ):
                _STATE._ext_slots_reset_done = False
            attn_output = self.attn(q, k, v, forward_batch)
            output = _run_gated_o_proj(self, attn_output, gate)
            if _ext_k_stream is not None and _ext_cur_stream is not None:
                _ext_cur_stream.wait_stream(_ext_k_stream)
            return output

        # Sparse Decode (`q=1`) or Sparse EAGLE MTP Target Verify (`q=1..8`, e.g. 4 for spec=3, 5 for spec=4):
        q_per_req = _verify_q if is_verify_multi else 1
        q_3d = q.view(n_tok, self.attn.tp_q_head_num, self.attn.qk_head_dim)
        k_3d = k.view(n_tok, self.attn.tp_k_head_num, self.attn.qk_head_dim)
        v_3d = v.view(n_tok, self.attn.tp_v_head_num, self.attn.v_head_dim)

        # 1. Write new K, V into SGLang's MHATokenToKVPool:
        kv_pool.set_kv_buffer(
            self.attn,
            KVWriteLoc.for_layer(forward_batch, self.attn) if staged else forward_batch.out_cache_loc,
            k_3d,
            v_3d,
            self.attn.k_scale,
            self.attn.v_scale,
        )

        pid = self._sparse_pair_id
        pending_k_scatter_ev = None
        if ov_idx_stream is not None:
            raw_seq_lens, total_lens, req_pool_indices, req_to_token, score_stride = ov_meta_tuple
            cur_now = torch.cuda.current_stream()
            score_done_ev = _STATE.pair_score_done_ev.pop(pid, None)
            _lid_self = getattr(self, "layer_id", getattr(getattr(self, "attn", None), "layer_id", -1))
            _defer_k_now = _can_defer_k_scatter_for_layer(
                defer_enabled=_DEFER_K_SCATTER_TO_OPROJ_AR,
                sync_only_slice=_SYNC_ONLY_SLICE,
                pred_layer_offset=_PRED_LAYER_OFFSET,
                pred_needs_exact_ik=pred_needs_exact_ik,
                n_tok=n_tok,
                idx_stream=ov_idx_stream,
                layer_id=_lid_self,
                sync_schedule=_STATE.sync_schedule,
                deferred_hook_installed=_STATE._deferred_k_scatter_hook_installed,
            )
            if _PRE_WAIT_K_SCATTER and pred_needs_exact_ik and n_tok > 0 and not _defer_k_now:
                # Wait for all score slices reading `ik_pools[pid]` to finish before writing new K
                # (prevents read-write race on `ik_pools[pid]` under `jbg=0`), while still overlapping
                # K-scatter with `topk` when `score_done_ev` was recorded after the final score slice.
                if score_done_ev is not None:
                    cur_now.wait_event(score_done_ev)
                else:
                    cur_now.wait_stream(ov_idx_stream)
                hs_2d_exact = hidden_states.reshape(n_tok, hidden_states.shape[-1])
                wk_off = self._sparse_g_local * self._sparse_r_heads * self._sparse_key_dim
                wk_rows = self._sparse_k_groups * self._sparse_key_dim
                wk_view = self._idx_wall[wk_off : wk_off + wk_rows]
                run_k_only_indexer_scatter(
                    hs_2d_exact,
                    wk_view,
                    self._idx_k_norm_w,
                    self._idx_k_norm_b,
                    forward_batch.out_cache_loc,
                    _STATE.ik_pools[pid],
                    k_groups=self._sparse_k_groups,
                    k_rms_norm=self._sparse_k_rms_norm,
                    positions=positions,
                    rope_cos=_STATE._rope_cos_cache,
                    rope_sin=_STATE._rope_sin_cache,
                    rope_dim=self._sparse_rope_dim,
                    ik_scale_pool=_STATE.ik_scale_pools[pid],
                    k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                )
                if score_done_ev is not None:
                    cur_now.wait_stream(ov_idx_stream)
            else:
                cur_now.wait_stream(ov_idx_stream)
                if pred_needs_exact_ik and n_tok > 0:
                    hs_2d_exact = hidden_states.reshape(n_tok, hidden_states.shape[-1])
                    wk_off = self._sparse_g_local * self._sparse_r_heads * self._sparse_key_dim
                    wk_rows = self._sparse_k_groups * self._sparse_key_dim
                    wk_view = self._idx_wall[wk_off : wk_off + wk_rows]
                    if _defer_k_now:
                        hs_snap_k = hs_2d_exact.clone()
                        hs_snap_k.record_stream(ov_idx_stream)
                        _STATE.deferred_k_scatter = (
                            self,
                            hs_snap_k,
                            wk_view,
                            pid,
                            forward_batch.out_cache_loc,
                            positions,
                        )
                    elif _OVERLAP_K_SCATTER and not (
                        _SYNC_ONLY_SLICE
                        and (_SYNC_MODE in ("gdn_ar", "post_gdn", "ar7") or (_lid_self, "pre_gqa") in _STATE.sync_schedule)
                    ):
                        ov_idx_stream.wait_stream(cur_now)
                        with torch.cuda.stream(ov_idx_stream):
                            run_k_only_indexer_scatter(
                                hs_2d_exact,
                                wk_view,
                                self._idx_k_norm_w,
                                self._idx_k_norm_b,
                                forward_batch.out_cache_loc,
                                _STATE.ik_pools[pid],
                                k_groups=self._sparse_k_groups,
                                k_rms_norm=self._sparse_k_rms_norm,
                                positions=positions,
                                rope_cos=_STATE._rope_cos_cache,
                                rope_sin=_STATE._rope_sin_cache,
                                rope_dim=self._sparse_rope_dim,
                                ik_scale_pool=_STATE.ik_scale_pools[pid],
                                k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                            )
                            pending_k_scatter_ev = torch.cuda.Event()
                            pending_k_scatter_ev.record(ov_idx_stream)
                    else:
                        run_k_only_indexer_scatter(
                            hs_2d_exact,
                            wk_view,
                            self._idx_k_norm_w,
                            self._idx_k_norm_b,
                            forward_batch.out_cache_loc,
                            _STATE.ik_pools[pid],
                            k_groups=self._sparse_k_groups,
                            k_rms_norm=self._sparse_k_rms_norm,
                            positions=positions,
                            rope_cos=_STATE._rope_cos_cache,
                            rope_sin=_STATE._rope_sin_cache,
                            rope_dim=self._sparse_rope_dim,
                            ik_scale_pool=_STATE.ik_scale_pools[pid],
                            k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                        )
            sel_out = ov_sel_out
        else:
            meta = getattr(fa_be, "forward_metadata", None)
            _seq_lens_all = getattr(forward_batch, "seq_lens", None)
            raw_seq_lens = _seq_lens_all[:bs] if _seq_lens_all is not None else None
            _cache_seqlens = getattr(meta, "cache_seqlens_int32", None)
            if _cache_seqlens is not None:
                total_lens = _cache_seqlens[:bs]
            elif raw_seq_lens is not None:
                total_lens = (raw_seq_lens + q_per_req) if is_verify_multi else raw_seq_lens
            else:
                total_lens = None
            _rpi_all = getattr(forward_batch, "req_pool_indices", None)
            req_pool_indices = _rpi_all[:bs] if _rpi_all is not None else None
            req_to_token = _resolve_req_to_token(forward_batch, be, fa_be)
            max_ctx_val = int(getattr(fa_be, "max_context_len", None) or getattr(be, "max_context_len", None) or 262144)
            if max_ctx_val > (1 << 20):
                raise ValueError(
                    f"[sglang_qwen38_sparse] max_context_len={max_ctx_val} exceeds 20-bit packed key_pos limit ({1 << 20})"
                )
            score_stride = ((max_ctx_val + 255) // 256) * 256

        # 2. On Leader layers, project + scatter `ik` and run Hopper `FastPagedSelector` (`sr3`):
        if os.environ.get("STUDY_FLOOR") == "1":
            # Build recent-k packed slot table once per verify step, bypassing all indexer work.
            if self._sparse_attn_ord == 0:
                sel_out = _STATE.pair_sel_packed_buf[pid][:bs]
                k_flr = sel_out.shape[2]
                max_reqs_cap = min(
                    int(req_to_token.shape[0]),
                    int(_STATE.req_last_pair_valid_len.shape[0]),
                )
                _hiding_recent_table[(triton.cdiv(k_flr, 256), bs * sel_out.shape[1])](
                    req_to_token,
                    req_pool_indices,
                    raw_seq_lens,
                    total_lens,
                    sel_out,
                    _STATE.req_last_pair_packed,
                    _STATE.req_last_pair_valid_len,
                    max_reqs_cap,
                    req_to_token.stride(0),
                    sel_out.shape[1],
                    k_flr,
                    256,
                )
                _STATE._study_table = sel_out
            else:
                sel_out = _STATE._study_table
        elif ov_idx_stream is not None:
            pass
        elif self._sparse_is_leader:
            if self._sparse_attn_ord == 0 or _STATE._step_active_pos is None:
                _STATE._step_active_pos = _STATE.compute_step_active_pos(raw_seq_lens, total_lens)
            hs_2d = hidden_states.reshape(n_tok, hidden_states.shape[-1])
            ir_pool = (
                _STATE._ir_bf16_buf
                if (_USE_W5_INDEXER and _STATE._ir_bf16_buf is not None)
                else _STATE._ir_buf
            )
            iq, iw, ir = run_fused_indexer_proj_and_scatter(
                hs_2d,
                self._idx_wall,
                self._idx_q_norm,
                self._idx_k_norm_w,
                self._idx_k_norm_b,
                forward_batch.out_cache_loc,
                _STATE.ik_pools[pid],
                _STATE._iq_buf,
                _STATE._iw_buf,
                ir_pool,
                save_ik=True,
                has_inkling=self._sparse_has_inkling,
                g_local=self._sparse_g_local,
                r_heads=self._sparse_r_heads,
                d_dim=self._sparse_key_dim,
                rel_rank=self._sparse_rel_rank,
                k_groups=self._sparse_k_groups,
                q_rms_norm=self._sparse_q_rms_norm,
                k_rms_norm=self._sparse_k_rms_norm,
                w_bias=self._idx_w_bias,
                positions=positions,
                rope_cos=_STATE._rope_cos_cache,
                rope_sin=_STATE._rope_sin_cache,
                rope_dim=self._sparse_rope_dim,
                ik_scale_pool=_STATE.ik_scale_pools[pid],
                k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
            )
            sel_out = _STATE.pair_sel_packed_buf[pid][:bs]
            use_sp_serial = _layer_uses_subpage(self, q_per_req)
            use_c2f_serial = _layer_uses_c2f(self, q_per_req)
            fast_sel = None if (use_sp_serial or use_c2f_serial) else _STATE.get_fast_selector(hs_2d.device)
            if not (use_sp_serial or use_c2f_serial):
                assert fast_sel is not None and getattr(fast_sel, "has_sr", False), "Hopper FastPagedSelector sr3 required!"
            save_for_mtp = bool(_SHARE_MTP_LAST_PAIR and getattr(self, "_sparse_is_last_pair", False))
            select_sgl_packed_slots_multi_q(
                iq,
                iw,
                ir if self._sparse_has_inkling else None,
                self._idx_rel_table,
                _STATE.ik_pools[pid],
                req_pool_indices,
                raw_seq_lens,
                total_lens,
                req_to_token,
                _STATE._score_buf,
                _STATE._sel_pos_buf,
                sel_out,
                q_per_req=q_per_req,
                score_stride=score_stride,
                k_budget=_STATE.k_budget,
                sink_tokens=_STATE.sink_tokens,
                local_window=_STATE.local_window,
                fast_selector=fast_sel,
                scores_bf16_buf=_STATE._score_bf16_buf,
                sample_f32_buf=_STATE._sample_f32_buf,
                rel_table_bf16=self._idx_rel_table_bf16,
                rel_table_bf16_t=self._idx_rel_table_bf16_t,
                precomputed_active_pos=_STATE._step_active_pos,
                precomputed_tile_prefix=_STATE._step_tile_prefix,
                precomputed_page_prefix=_STATE._step_d16_page_prefix,
                precomputed_page_prefix_k=_STATE._step_d16_page_prefix_k,
                sel_pos_i32_buf=_STATE._sel_pos_i32_buf,
                req_last_pair_packed=(_STATE.req_last_pair_packed if save_for_mtp else None),
                req_last_pair_valid_len=(_STATE.req_last_pair_valid_len if save_for_mtp else None),
                act_mode=self._sparse_act_mode,
                per_group_k=self._sparse_per_group_k,
                k_groups=self._sparse_k_groups,
                ik_scale_pool=_STATE.ik_scale_pools[pid],
                subpage_scores_buf=_STATE._subpage_scores_buf,
                subpage_q_h_buf=_STATE._subpage_q_h_buf,
                subpage_w_h_buf=_STATE._subpage_w_h_buf,
                subpage_page_prefix_buf=_STATE._subpage_page_prefix_buf,
                c2f_chunk_max_buf=_STATE._c2f_chunk_max_buf,
                k_int4_scale=getattr(self, "_idx_k_int4_scale", 0.0),
                cursor_state=(_STATE._induction_cursor if _INDUCTION_CURSOR else None),
                cursor_slot_id=pid,
            )
            _STATE.pair_current_sel[pid] = sel_out
            if self._sparse_attn_ord == 0 and not torch.cuda.is_current_stream_capturing():
                if is_verify_multi:
                    _STATE.sparse_verify_steps += 1
                else:
                    _STATE.sparse_decode_steps += 1
                if ((_STATE.sparse_verify_steps + _STATE.sparse_decode_steps) & 63) == 1:
                    _STATE.dump_stats()
        else:
            sel_out = _STATE.pair_current_sel[pid]

        # 3. Run causal `q=1` or `q=4` Split-KV Sparse GQA directly on `token_to_kv_pool`:
        if _STATE._sync_attn_prep_ctx is not None and _STATE._dispatch_sync_fn is not None:
            _s_ctx = _STATE._sync_attn_prep_ctx
            _STATE._sync_attn_prep_ctx = None
            _s_entry, _s_res, _s_meta, _s_pos, _s_fb = _s_ctx
            _s_ev = torch.cuda.Event()
            _s_ev.record(torch.cuda.current_stream())
            _STATE._dispatch_sync_fn(_s_entry, _s_ev, _s_res, _s_meta, _s_pos, _s_fb)
        k_buf, v_buf = kv_pool.get_kv_buffer(self.attn.layer_id)
        k_buf_3d = k_buf.view(-1, self.attn.tp_k_head_num, self.attn.qk_head_dim)
        v_buf_3d = v_buf.view(-1, self.attn.tp_v_head_num, self.attn.v_head_dim)
        out_3d = torch.empty_like(q_3d)
        _fa_meta = getattr(fa_be, "forward_metadata", None)
        _fa_pt = getattr(_fa_meta, "page_table", None)
        _fa_page_size = int(getattr(fa_be, "page_size", 0) or getattr(_STATE, "page_size", 0) or 0)
        run_sgl_sparse_gqa_multi_q(
            q_3d,
            k_buf_3d,
            v_buf_3d,
            sel_out,
            raw_seq_lens,
            total_lens,
            out_3d,
            _STATE._part_out_buf,
            _STATE._part_ml_buf,
            q_per_req=q_per_req,
            scale=float(self.attn.scaling),
            req_pool_indices=req_pool_indices,
            req_to_token=req_to_token,
            dense_max_len=(
                int(_STATE.sparse_min_len)
                if int(getattr(_STATE, "sparse_min_len", _STATE.k_budget)) > int(_STATE.k_budget)
                else 0
            ),
            dense_above_len=int(getattr(_STATE, "sparse_dense_above_len", 0)),
            sel_is_sorted_packed=(
                os.environ.get("STUDY_FLOOR") != "1"
                and not _layer_uses_subpage(self, q_per_req)
            ),
            sink_tokens=_STATE.sink_tokens,
            local_window=_STATE.local_window,
            fa3_pt_buf=_STATE._fa3_page_table_buf,
            fa3_cseq_buf=_STATE._fa3_cache_seqlens_buf,
            fa_page_table=_fa_pt,
            page_size=_fa_page_size,
            dense_above_backend=getattr(_STATE, "sparse_dense_above_backend", None),
            dense_slot_buf=_STATE._dense_above_slot_buf,
            dense_fa3_cseq_buf=_STATE._dense_above_fa3_cseq_buf,
        )

        attn_output = out_3d.view(n_tok, -1)
        output = _run_gated_o_proj(self, attn_output, gate)
        if pending_k_scatter_ev is not None:
            torch.cuda.current_stream().wait_event(pending_k_scatter_ev)
        if getattr(self, "_sparse_is_last_attn", False):
            _STATE.invalidate_step_caches()
        return output

    Qwen3_5AttentionDecoderLayer.__init__ = _patched_layer_init
    Qwen3_5AttentionDecoderLayer.self_attention = _patched_self_attention

    if os.environ.get("STUDY_FLOOR") == "1":
        print(
            f"[sglang_qwen38_sparse] STUDY_FLOOR=1 active (bypassing indexer & P4 sync-slices, "
            f"k={os.environ.get('SGLANG_QWEN38_SPARSE_K', '2048')})",
            flush=True,
        )
    if _SYNC_ONLY_SLICE and _PRED_LAYER_OFFSET > 0 and os.environ.get("STUDY_FLOOR") != "1" and hasattr(qwen3_5, "Qwen3_5LinearDecoderLayer"):
        LinearDecLayer = qwen3_5.Qwen3_5LinearDecoderLayer
        orig_linear_forward = LinearDecLayer.forward
        orig_attn_forward = Qwen3_5AttentionDecoderLayer.forward

        def _extract_sync_meta(target_attn, residual_in, positions, forward_batch):
            if residual_in is None or positions is None or forward_batch is None:
                return None
            if _STATE.idx_stream is None:
                return None
            if not _is_sparse_decode_or_verify_batch(forward_batch):
                return None
            pid_p = target_attn._sparse_pair_id
            if pid_p not in _STATE.ik_pools:
                return None
            fmode = getattr(forward_batch, "forward_mode", None)
            if fmode is None or (hasattr(fmode, "is_idle") and fmode.is_idle()):
                return None
            bs_p = int(getattr(forward_batch, "batch_size", 0) or 0)
            n_tok_p = int(residual_in.shape[0])
            if bs_p <= 0 or n_tok_p <= 0:
                return None
            be = get_attn_backend()
            fa_be = be
            for _ in range(4):
                if hasattr(fa_be, "forward_metadata"):
                    break
                if hasattr(fa_be, "full_attn_backend") and fa_be.full_attn_backend is not None:
                    fa_be = fa_be.full_attn_backend
                elif hasattr(fa_be, "attn_backend") and fa_be.attn_backend is not None:
                    fa_be = fa_be.attn_backend
                else:
                    break
            is_dec1 = bool(hasattr(fmode, "is_decode") and fmode.is_decode() and n_tok_p == bs_p)
            vq = (n_tok_p // bs_p) if (n_tok_p >= bs_p and (n_tok_p % bs_p) == 0) else 0
            is_ver = bool(
                hasattr(fmode, "is_target_verify")
                and fmode.is_target_verify()
                and getattr(fa_be, "topk", 1) <= 1
                and 1 <= vq <= 8
            )
            if not (is_dec1 or is_ver):
                return None
            q_per_req_p = vq if is_ver else 1
            meta_p = getattr(fa_be, "forward_metadata", None)
            _seq_lens_all_p = getattr(forward_batch, "seq_lens", None)
            _rpi_all_p = getattr(forward_batch, "req_pool_indices", None)
            if _seq_lens_all_p is None or _rpi_all_p is None:
                return None
            raw_seq_p = _seq_lens_all_p[:bs_p]
            _cs_p = getattr(meta_p, "cache_seqlens_int32", None)
            tot_len_p = (
                _cs_p[:bs_p]
                if _cs_p is not None
                else ((raw_seq_p + q_per_req_p) if is_ver else raw_seq_p)
            )
            req_pool_p = _rpi_all_p[:bs_p]
            _rtt_p = _resolve_req_to_token(forward_batch, be, fa_be)
            if _rtt_p is None:
                return None
            max_ctx_p = int(
                getattr(fa_be, "max_context_len", None) or getattr(be, "max_context_len", None) or 262144
            )
            score_stride_p = ((max_ctx_p + 255) // 256) * 256
            use_sp_p = _layer_uses_subpage(target_attn, q_per_req_p)
            use_c2f_p = _layer_uses_c2f(target_attn, q_per_req_p)
            if use_sp_p:
                fast_sel_p = None
                if pid_p not in _STATE.pair_sel_packed_buf:
                    return None
            elif use_c2f_p:
                fast_sel_p = None
                if pid_p not in _STATE.pair_sel_packed_buf or _STATE._score_bf16_buf is None:
                    return None
            else:
                fast_sel_p = _STATE.get_fast_selector(residual_in.device)
                if fast_sel_p is None or not getattr(fast_sel_p, "has_sr", False):
                    return None
                if _STATE._score_bf16_buf is None or _STATE._sample_f32_buf is None:
                    return None
            return (
                pid_p,
                bs_p,
                n_tok_p,
                is_ver,
                q_per_req_p,
                raw_seq_p,
                tot_len_p,
                req_pool_p,
                _rtt_p,
                score_stride_p,
                fast_sel_p,
            )

        def _dispatch_sync_window(entry, ev_ar, res_snap, prep_meta, positions, forward_batch):
            target_attn, action, slice_id, num_w7 = entry
            cur_s = torch.cuda.current_stream()
            idx_s = _STATE.idx_stream
            if idx_s is None:
                return
            if action == "prep":
                if prep_meta is None or res_snap is None:
                    _STATE.sync_active_job = None
                    _STATE._dispatched_prepare_attn_lid = -1
                    return
                (
                    pid_p,
                    bs_p,
                    n_tok_p,
                    is_ver,
                    q_per_req_p,
                    raw_seq_p,
                    tot_len_p,
                    req_pool_p,
                    _rtt_p,
                    score_stride_p,
                    fast_sel_p,
                ) = prep_meta
                sel_out_p = _STATE.pair_sel_packed_buf[pid_p][:bs_p]
                save_mtp_p = bool(_SHARE_MTP_LAST_PAIR and getattr(target_attn, "_sparse_is_last_pair", False))
                ir_pool_p = (
                    _STATE._ir_bf16_buf
                    if (_USE_W5_INDEXER and _STATE._ir_bf16_buf is not None)
                    else _STATE._ir_buf
                )
                idx_s.wait_event(ev_ar)
                res_snap.record_stream(idx_s)
                with torch.cuda.stream(idx_s):
                    if hasattr(target_attn, "input_layernorm"):
                        hs_pred = target_attn.input_layernorm(res_snap)
                        if isinstance(hs_pred, tuple):
                            hs_pred = hs_pred[0]
                    else:
                        hs_pred = res_snap
                    hs_2d_p = hs_pred.reshape(n_tok_p, hs_pred.shape[-1])
                    if target_attn._sparse_attn_ord == 0 or _STATE._step_active_pos is None:
                        _STATE._step_active_pos = _STATE.compute_step_active_pos(raw_seq_p, tot_len_p)
                    iq_p, iw_p, ir_p = run_fused_indexer_proj_and_scatter(
                        hs_2d_p,
                        target_attn._idx_wall,
                        target_attn._idx_q_norm,
                        target_attn._idx_k_norm_w,
                        target_attn._idx_k_norm_b,
                        forward_batch.out_cache_loc,
                        _STATE.ik_pools[pid_p],
                        _STATE._iq_buf,
                        _STATE._iw_buf,
                        ir_pool_p,
                        save_ik=False,
                        has_inkling=target_attn._sparse_has_inkling,
                        g_local=target_attn._sparse_g_local,
                        r_heads=target_attn._sparse_r_heads,
                        d_dim=target_attn._sparse_key_dim,
                        rel_rank=target_attn._sparse_rel_rank,
                        k_groups=target_attn._sparse_k_groups,
                        q_rms_norm=target_attn._sparse_q_rms_norm,
                        k_rms_norm=target_attn._sparse_k_rms_norm,
                        w_bias=target_attn._idx_w_bias,
                        positions=positions,
                        rope_cos=_STATE._rope_cos_cache,
                        rope_sin=_STATE._rope_sin_cache,
                        rope_dim=target_attn._sparse_rope_dim,
                        ik_scale_pool=_STATE.ik_scale_pools[pid_p],
                        idx_wall_qonly=getattr(target_attn, "_idx_wall_qonly", None),
                        k_int4_scale=getattr(target_attn, "_idx_k_int4_scale", 0.0),
                    )
                    job = prepare_sync_w7_job(
                        iq_p,
                        iw_p,
                        ir_p if target_attn._sparse_has_inkling else None,
                        target_attn._idx_rel_table,
                        _STATE.ik_pools[pid_p],
                        req_pool_p,
                        raw_seq_p,
                        tot_len_p,
                        _rtt_p,
                        _STATE._sel_pos_buf,
                        sel_out_p,
                        q_per_req=q_per_req_p,
                        score_stride=score_stride_p,
                        k_budget=_STATE.k_budget,
                        sink_tokens=_STATE.sink_tokens,
                        local_window=_STATE.local_window,
                        fast_selector=fast_sel_p,
                        scores_bf16_buf=_STATE._score_bf16_buf,
                        sample_f32_buf=_STATE._sample_f32_buf,
                        rel_table_bf16=target_attn._idx_rel_table_bf16,
                        rel_table_bf16_t=target_attn._idx_rel_table_bf16_t,
                        precomputed_active_pos=_STATE._step_active_pos,
                        precomputed_tile_prefix=_STATE._step_tile_prefix,
                        precomputed_page_prefix=_STATE._step_d16_page_prefix,
                        precomputed_page_prefix_k=_STATE._step_d16_page_prefix_k,
                        sel_pos_i32_buf=_STATE._sel_pos_i32_buf,
                        req_last_pair_packed=(_STATE.req_last_pair_packed if save_mtp_p else None),
                        req_last_pair_valid_len=(_STATE.req_last_pair_valid_len if save_mtp_p else None),
                        act_mode=target_attn._sparse_act_mode,
                        per_group_k=target_attn._sparse_per_group_k,
                        k_groups=target_attn._sparse_k_groups,
                        ik_scale_pool=_STATE.ik_scale_pools[pid_p],
                        subpage_scores_buf=_STATE._subpage_scores_buf,
                        subpage_q_h_buf=_STATE._subpage_q_h_buf,
                        subpage_w_h_buf=_STATE._subpage_w_h_buf,
                        subpage_page_prefix_buf=_STATE._subpage_page_prefix_buf,
                        c2f_chunk_max_buf=_STATE._c2f_chunk_max_buf,
                        k_int4_scale=getattr(target_attn, "_idx_k_int4_scale", 0.0),
                        cursor_state=(_STATE._induction_cursor if _INDUCTION_CURSOR else None),
                        cursor_slot_id=pid_p,
                    )
                    if int(num_w7) < 1:
                        raise ValueError(
                            f"P4 sync-slice configuration error on layer={getattr(target_attn, 'layer_id', -1)} "
                            f"(mode={_SYNC_MODE}): num_w7 must be >= 1, got {num_w7}"
                        )
                    job["pid"] = pid_p
                    job["target_attn"] = target_attn
                    job["is_ver"] = is_ver
                    job["meta_tuple"] = (raw_seq_p, tot_len_p, req_pool_p, _rtt_p, score_stride_p)
                    job["num_w7"] = int(num_w7)
                    job["slices_completed"] = 0
                    job["score_done_ev"] = None
                _STATE.sync_active_job = job
            elif action == "w7":
                job = _STATE.sync_active_job
                if job is None or job["pid"] != target_attn._sparse_pair_id:
                    return
                if int(slice_id) != int(job["slices_completed"]):
                    raise RuntimeError(
                        f"P4 sync-slice ordering error on layer={getattr(target_attn, 'layer_id', -1)} "
                        f"(mode={_SYNC_MODE}): expected slice {job['slices_completed']}, got {slice_id}"
                    )
                idx_s.wait_event(ev_ar)
                with torch.cuda.stream(idx_s):
                    run_w7_score_slice(job, slice_id, num_w7)
                    if int(slice_id) + 1 == int(num_w7):
                        ev_sc = torch.cuda.Event()
                        ev_sc.record(idx_s)
                        job["score_done_ev"] = ev_sc
                job["slices_completed"] += 1
            elif action == "topk":
                job = _STATE.sync_active_job
                if job is None or job["pid"] != target_attn._sparse_pair_id:
                    return
                _STATE.sync_active_job = None
                _STATE._dispatched_prepare_attn_lid = -1
                if int(job["num_w7"]) < 1 or int(job["slices_completed"]) != int(job["num_w7"]):
                    raise RuntimeError(
                        f"P4 sync-slice completeness error on layer={getattr(target_attn, 'layer_id', -1)} "
                        f"(mode={_SYNC_MODE}): expected num_w7 >= 1 and {job['num_w7']} W7 slices before topk, "
                        f"got {job['slices_completed']}"
                    )
                is_cap_p = torch.cuda.is_current_stream_capturing()
                idx_s.wait_event(ev_ar)
                with torch.cuda.stream(idx_s):
                    sel_out_p = run_sr3_topk_and_map(job)
                pid_p = job["pid"]
                _STATE.pair_current_sel[pid_p] = sel_out_p
                _STATE.pair_score_done_ev[pid_p] = job.get("score_done_ev")
                _STATE.pred_pending[pid_p] = (cur_s, idx_s, sel_out_p, job["meta_tuple"])
                if target_attn._sparse_attn_ord == 0 and not is_cap_p:
                    if job["is_ver"]:
                        _STATE.sparse_verify_steps += 1
                    else:
                        _STATE.sparse_decode_steps += 1
                    if ((_STATE.sparse_verify_steps + _STATE.sparse_decode_steps) & 63) == 1:
                        _STATE.dump_stats()

        _STATE._dispatch_sync_fn = _dispatch_sync_window

        if _SYNC_MODE in ("gdn_ar", "post_gdn", "s1_ar", "s2_ar", "s3_ar", "s3_ar_early_topk", "ar6", "ar7"):
            def _fire_post_gdn_input_proj() -> None:
                ctx = _STATE._sync_gdn_ctx
                if ctx is not None:
                    _STATE._sync_gdn_ctx = None
                    entry_ip, res_snap_ip, prep_meta_ip, pos_ip, fb_ip = ctx
                    if not _is_sparse_decode_or_verify_batch(fb_ip):
                        return
                    ev_ip = torch.cuda.Event()
                    ev_ip.record(torch.cuda.current_stream())
                    _dispatch_sync_window(entry_ip, ev_ip, res_snap_ip, prep_meta_ip, pos_ip, fb_ip)

            if not staged:
                try:
                    from sparseattn.decode import sglang_qwen38_fastpath as _fp_mod
                    if _SYNC_MODE == "post_gdn":
                        _fp_mod.set_post_gdn_core_hook(_fire_post_gdn_input_proj)
                    else:
                        _fp_mod.set_post_gdn_input_proj_hook(_fire_post_gdn_input_proj)
                except Exception:
                    pass

            if _SYNC_MODE in ("gdn_ar", "s1_ar", "s2_ar", "s3_ar", "s3_ar_early_topk", "ar6", "ar7") and hasattr(qwen3_5, "Qwen3_5GatedDeltaNet"):
                _GDNCls = qwen3_5.Qwen3_5GatedDeltaNet
                _orig_gdn_input_proj = _GDNCls._forward_input_proj

                def _patched_gdn_input_proj(self, hidden_states):
                    out = _orig_gdn_input_proj(self, hidden_states)
                    _fire_post_gdn_input_proj()
                    return out

                _GDNCls._forward_input_proj = _patched_gdn_input_proj

        def _run_on_ar_green(ev, fn, input_tensor=None):
            ar_s = _STATE.ar_green_stream
            if ev is not None and ar_s is not None:
                cur_s = torch.cuda.current_stream()
                ar_s.wait_event(ev)
                if input_tensor is not None:
                    _record_stream_recursive(input_tensor, ar_s)
                with torch.cuda.stream(ar_s):
                    res = fn()
                cur_s.wait_stream(ar_s)
                _record_stream_recursive(res, cur_s)
                return res
            return fn()

        def _run_prepare_attn(
            layer_communicator,
            hidden_states,
            residual,
            forward_batch,
            captured_last_layer_outputs,
            already_dispatched_attn,
            e_attn,
            positions,
        ):
            _is_dec_or_ver = _is_sparse_decode_or_verify_batch(forward_batch)
            if already_dispatched_attn and _is_dec_or_ver:
                hidden_states, residual = (
                    layer_communicator.prepare_attn_and_capture_last_layer_outputs(
                        hidden_states,
                        residual,
                        forward_batch,
                        captured_last_layer_outputs=captured_last_layer_outputs,
                    )
                )
                if _SYNC_JOIN_BEFORE_GEMM and _STATE.idx_stream is not None:
                    torch.cuda.current_stream().wait_stream(_STATE.idx_stream)
                return hidden_states, residual

            ev_attn = None
            if (
                _is_dec_or_ver
                and e_attn is not None
                and _STATE.sync_active_job is not None
            ):
                ev_attn = torch.cuda.Event()
                ev_attn.record(torch.cuda.current_stream())
            use_ar_green_for_attn = ev_attn is not None and (
                (not _AR_GREEN_SPLIT_LN)
                or bool(getattr(hidden_states, "_sglang_needs_allreduce_fusion", False))
            )
            hidden_states, residual = _run_on_ar_green(
                ev_attn if use_ar_green_for_attn else None,
                lambda: layer_communicator.prepare_attn_and_capture_last_layer_outputs(
                    hidden_states,
                    residual,
                    forward_batch,
                    captured_last_layer_outputs=captured_last_layer_outputs,
                ),
                input_tensor=hidden_states,
            )
            if ev_attn is not None:
                _dispatch_sync_window(e_attn, ev_attn, None, None, positions, forward_batch)
                if _SYNC_JOIN_BEFORE_GEMM and _STATE.idx_stream is not None:
                    torch.cuda.current_stream().wait_stream(_STATE.idx_stream)
            return hidden_states, residual

        def _run_prepare_mlp(layer_communicator, hidden_states, residual, forward_batch, ev):
            if (
                _AR_GREEN_SPLIT_LN
                and ev is not None
                and _STATE.ar_green_stream is not None
                and _can_split_prepare_mlp_ar_ln(layer_communicator, hidden_states, forward_batch)
            ):
                attn_ar_fn = _resolve_attn_tp_all_reduce()
                if attn_ar_fn is not None:
                    hidden_states = _run_on_ar_green(
                        ev,
                        lambda: attn_ar_fn(hidden_states),
                        input_tensor=hidden_states,
                    )
                    if hidden_states.shape[0] != 0:
                        hidden_states, residual = layer_communicator.post_attention_layernorm(
                            hidden_states, residual
                        )
                    return hidden_states, residual
            return _run_on_ar_green(
                ev,
                lambda: layer_communicator.prepare_mlp(
                    hidden_states, residual, forward_batch
                ),
                input_tensor=hidden_states,
            )

        def _run_mlp_with_optional_down_proj_ar(
            layer_self,
            hidden_states,
            residual,
            forward_batch,
            positions,
            lid,
            e_next_attn,
        ):
            mlp_reduce_scatter = layer_self.layer_communicator.should_use_reduce_scatter(
                forward_batch
            )
            fuse_mlp_allreduce = (
                layer_self.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(
                    forward_batch
                )
            )
            moe_cls = getattr(qwen3_5, "Qwen2MoeSparseMoeBlock", None)
            use_down_proj_ar_overlap = _can_use_down_proj_ar_overlap(
                enabled=_DOWN_PROJ_AR_OVERLAP,
                e_next_attn=e_next_attn,
                fuse_mlp_allreduce=fuse_mlp_allreduce,
                mlp_reduce_scatter=mlp_reduce_scatter,
                mlp_module=layer_self.mlp,
                moe_cls=moe_cls,
                layer_communicator=layer_self.layer_communicator,
                forward_batch=forward_batch,
                sync_active_job=_STATE.sync_active_job,
                idx_stream=_STATE.idx_stream,
            )
            if use_down_proj_ar_overlap:
                tp_ar_fn = _resolve_tp_all_reduce()
                try:
                    with qwen3_5.get_forward().scoped(
                        fuse_mlp_allreduce=True,
                        mlp_reduce_scatter=False,
                    ):
                        hidden_states = layer_self.mlp(hidden_states)
                    ev_down = torch.cuda.Event()
                    ev_down.record(torch.cuda.current_stream())
                    hidden_states = _run_on_ar_green(
                        ev_down,
                        lambda: tp_ar_fn(hidden_states),
                        input_tensor=hidden_states,
                    )
                    _dispatch_sync_window(
                        e_next_attn, ev_down, None, None, positions, forward_batch
                    )
                    _STATE._dispatched_prepare_attn_lid = lid + 1
                    hidden_states, residual = layer_self.layer_communicator.postprocess_layer(
                        hidden_states, residual, forward_batch
                    )
                except Exception:
                    _STATE._dispatched_prepare_attn_lid = -1
                    raise
                return hidden_states, residual

            with qwen3_5.get_forward().scoped(
                fuse_mlp_allreduce=fuse_mlp_allreduce,
                mlp_reduce_scatter=mlp_reduce_scatter,
            ):
                if moe_cls is not None and isinstance(layer_self.mlp, moe_cls):
                    hidden_states = layer_self.mlp(hidden_states, forward_batch)
                else:
                    hidden_states = layer_self.mlp(hidden_states)
            if fuse_mlp_allreduce:
                hidden_states._sglang_needs_allreduce_fusion = True
            else:
                hidden_states, residual = layer_self.layer_communicator.postprocess_layer(
                    hidden_states, residual, forward_batch
                )
            return hidden_states, residual

        def _patched_linear_sync_forward(self, hidden_states, residual, **kwargs):
            lid = getattr(self, "layer_id", -1)
            already_dispatched_attn = _STATE._dispatched_prepare_attn_lid == lid
            if already_dispatched_attn or _STATE._dispatched_prepare_attn_lid != -1:
                _STATE._dispatched_prepare_attn_lid = -1
            e_attn = _STATE.sync_schedule.get((lid, "prepare_attn"))
            e_mlp = _STATE.sync_schedule.get((lid, "prepare_mlp"))
            e_inproj = _STATE.sync_schedule.get((lid, "post_in_proj"))
            e_next_attn = _STATE.sync_schedule.get((lid + 1, "prepare_attn"))
            if (
                not already_dispatched_attn
                and e_attn is None
                and e_mlp is None
                and e_inproj is None
                and e_next_attn is None
            ):
                return orig_linear_forward(self, hidden_states, residual, **kwargs)
            forward_batch = kwargs.get("forward_batch", None)
            positions = kwargs.get("positions", None)
            _is_dec_or_ver = _is_sparse_decode_or_verify_batch(forward_batch)
            _fm = getattr(forward_batch, "forward_mode", None)
            _fb_is_idle = bool(_fm is not None and hasattr(_fm, "is_idle") and _fm.is_idle())
            if not _is_dec_or_ver:
                already_dispatched_attn = False
                _STATE._sync_gdn_ctx = None

            hidden_states, residual = _run_prepare_attn(
                self.layer_communicator,
                hidden_states,
                residual,
                forward_batch,
                kwargs.get("captured_last_layer_outputs", None),
                already_dispatched_attn,
                e_attn if _is_dec_or_ver else None,
                positions,
            )

            if not _fb_is_idle:
                if _is_dec_or_ver and e_inproj is not None:
                    if e_inproj[1] == "prep":
                        _STATE.sync_active_job = None
                        _STATE._dispatched_prepare_attn_lid = -1
                        prep_meta_ip = _extract_sync_meta(e_inproj[0], residual, positions, forward_batch)
                        if prep_meta_ip is not None:
                            res_snap_ip = residual.clone()
                            if _STATE.idx_stream is not None:
                                res_snap_ip.record_stream(_STATE.idx_stream)
                            _STATE._sync_gdn_ctx = (
                                e_inproj,
                                res_snap_ip,
                                prep_meta_ip,
                                positions,
                                forward_batch,
                            )
                        else:
                            _STATE._sync_gdn_ctx = None
                    elif _STATE.sync_active_job is not None:
                        _STATE._sync_gdn_ctx = (e_inproj, None, None, positions, forward_batch)
                try:
                    hidden_states = self.linear_attn(hidden_states, forward_batch)
                finally:
                    _STATE._sync_gdn_ctx = None

            ev_mlp = None
            res_snap = None
            prep_meta = None
            if _is_dec_or_ver and e_mlp is not None:
                if e_mlp[1] == "prep":
                    prep_meta = _extract_sync_meta(e_mlp[0], residual, positions, forward_batch)
                    if prep_meta is not None:
                        res_snap = residual.clone()
                        if _STATE.idx_stream is not None:
                            res_snap.record_stream(_STATE.idx_stream)
                        ev_mlp = torch.cuda.Event()
                        ev_mlp.record(torch.cuda.current_stream())
                    else:
                        _STATE.sync_active_job = None
                        _STATE._dispatched_prepare_attn_lid = -1
                elif _STATE.sync_active_job is not None:
                    ev_mlp = torch.cuda.Event()
                    ev_mlp.record(torch.cuda.current_stream())
            hidden_states, residual = _run_prepare_mlp(
                self.layer_communicator, hidden_states, residual, forward_batch, ev_mlp
            )
            if ev_mlp is not None:
                _dispatch_sync_window(e_mlp, ev_mlp, res_snap, prep_meta, positions, forward_batch)
                if _SYNC_JOIN_BEFORE_GEMM and _STATE.idx_stream is not None:
                    torch.cuda.current_stream().wait_stream(_STATE.idx_stream)

            return _run_mlp_with_optional_down_proj_ar(
                self,
                hidden_states,
                residual,
                forward_batch,
                positions,
                lid,
                e_next_attn if _is_dec_or_ver else None,
            )

        def _patched_attn_sync_forward(
            self,
            positions: Tensor,
            hidden_states: Tensor,
            residual: Optional[Tensor],
            forward_batch,
            captured_last_layer_outputs=None,
            **kwargs,
        ):
            if getattr(self, "_sparse_is_nextn", False) or not getattr(self, "_sparse_enabled", False):
                return orig_attn_forward(
                    self,
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                    forward_batch=forward_batch,
                    captured_last_layer_outputs=captured_last_layer_outputs,
                    **kwargs,
                )
            lid = getattr(self, "layer_id", -1)
            already_dispatched_attn = _STATE._dispatched_prepare_attn_lid == lid
            if already_dispatched_attn or _STATE._dispatched_prepare_attn_lid != -1:
                _STATE._dispatched_prepare_attn_lid = -1
            e_attn = _STATE.sync_schedule.get((lid, "prepare_attn"))
            e_mlp = _STATE.sync_schedule.get((lid, "prepare_mlp"))
            e_pre_gqa = _STATE.sync_schedule.get((lid, "pre_gqa"))
            e_next_attn = _STATE.sync_schedule.get((lid + 1, "prepare_attn"))
            _has_early_topk_defer = (
                _DEFER_K_SCATTER_TO_OPROJ_AR
                and e_mlp is None
                and _has_early_topk_for_layer(_STATE.sync_schedule, lid)
            )
            if (
                not already_dispatched_attn
                and e_attn is None
                and e_mlp is None
                and e_pre_gqa is None
                and e_next_attn is None
                and not _has_early_topk_defer
            ):
                return orig_attn_forward(
                    self,
                    positions=positions,
                    hidden_states=hidden_states,
                    residual=residual,
                    forward_batch=forward_batch,
                    captured_last_layer_outputs=captured_last_layer_outputs,
                    **kwargs,
                )

            _is_dec_or_ver = _is_sparse_decode_or_verify_batch(forward_batch)
            _fm = getattr(forward_batch, "forward_mode", None)
            _fb_is_idle = bool(_fm is not None and hasattr(_fm, "is_idle") and _fm.is_idle())
            if not _is_dec_or_ver:
                already_dispatched_attn = False
                _STATE._sync_attn_prep_ctx = None

            hidden_states, residual = _run_prepare_attn(
                self.layer_communicator,
                hidden_states,
                residual,
                forward_batch,
                captured_last_layer_outputs,
                already_dispatched_attn,
                e_attn if _is_dec_or_ver else None,
                positions,
            )

            if not _fb_is_idle:
                if _is_dec_or_ver and e_pre_gqa is not None:
                    if e_pre_gqa[1] == "prep":
                        _STATE.sync_active_job = None
                        _STATE._dispatched_prepare_attn_lid = -1
                        prep_meta_gqa = _extract_sync_meta(e_pre_gqa[0], residual, positions, forward_batch)
                        if prep_meta_gqa is not None:
                            res_snap_gqa = residual.clone()
                            if _STATE.idx_stream is not None:
                                res_snap_gqa.record_stream(_STATE.idx_stream)
                            _STATE._sync_attn_prep_ctx = (
                                e_pre_gqa,
                                res_snap_gqa,
                                prep_meta_gqa,
                                positions,
                                forward_batch,
                            )
                        else:
                            _STATE._sync_attn_prep_ctx = None
                try:
                    hidden_states = self.self_attention(
                        positions=positions,
                        hidden_states=hidden_states,
                        forward_batch=forward_batch,
                    )
                except Exception:
                    _STATE.deferred_k_scatter = None
                    _STATE._dispatched_prepare_attn_lid = -1
                    raise
                finally:
                    _STATE._sync_attn_prep_ctx = None

            deferred_k = _STATE.deferred_k_scatter
            if deferred_k is not None:
                _STATE.deferred_k_scatter = None

            ev_mlp = None
            res_snap = None
            prep_meta = None
            if _is_dec_or_ver and e_mlp is not None:
                if e_mlp[1] == "prep":
                    prep_meta = _extract_sync_meta(e_mlp[0], residual, positions, forward_batch)
                    if prep_meta is not None:
                        res_snap = residual.clone()
                        if _STATE.idx_stream is not None:
                            res_snap.record_stream(_STATE.idx_stream)
                        ev_mlp = torch.cuda.Event()
                        ev_mlp.record(torch.cuda.current_stream())
                    else:
                        _STATE.sync_active_job = None
                        _STATE._dispatched_prepare_attn_lid = -1
                elif _STATE.sync_active_job is not None:
                    ev_mlp = torch.cuda.Event()
                    ev_mlp.record(torch.cuda.current_stream())

            ev_k_ar = None
            if deferred_k is not None and _is_dec_or_ver:
                ev_k_ar = ev_mlp
                if ev_k_ar is None:
                    ev_k_ar = torch.cuda.Event()
                    ev_k_ar.record(torch.cuda.current_stream())

            hidden_states, residual = _run_prepare_mlp(
                self.layer_communicator,
                hidden_states,
                residual,
                forward_batch,
                ev_mlp if ev_mlp is not None else ev_k_ar,
            )
            if ev_mlp is not None:
                _dispatch_sync_window(e_mlp, ev_mlp, res_snap, prep_meta, positions, forward_batch)
                if _SYNC_JOIN_BEFORE_GEMM and _STATE.idx_stream is not None:
                    torch.cuda.current_stream().wait_stream(_STATE.idx_stream)
            if ev_k_ar is not None:
                _dispatch_deferred_k_scatter(deferred_k, ev_k_ar, _STATE.idx_stream, _STATE)
                if _SYNC_JOIN_BEFORE_GEMM:
                    _join_pending_deferred_k_scatter(_STATE)

            try:
                hidden_states, residual = _run_mlp_with_optional_down_proj_ar(
                    self,
                    hidden_states,
                    residual,
                    forward_batch,
                    positions,
                    lid,
                    e_next_attn if _is_dec_or_ver else None,
                )
            finally:
                if _STATE.pending_deferred_k_scatter_ev is not None:
                    _join_pending_deferred_k_scatter(_STATE)
            return hidden_states, residual

        if staged:
            _bind_sparse_stages(qwen3_5.Qwen3_5ForCausalLM, _extract_sync_meta, _dispatch_sync_window)
        else:
            LinearDecLayer.forward = _patched_linear_sync_forward
            Qwen3_5AttentionDecoderLayer.forward = _patched_attn_sync_forward
        if hasattr(qwen3_5, "Qwen3_5Model"):
            _orig_qwen35_model_forward = qwen3_5.Qwen3_5Model.forward

            def _patched_qwen35_model_forward(self, *args, **kwargs):
                _STATE._dispatched_prepare_attn_lid = -1
                _STATE.sync_active_job = None
                _STATE._sync_gdn_ctx = None
                _STATE._sync_attn_prep_ctx = None
                _STATE.deferred_k_scatter = None
                try:
                    return _orig_qwen35_model_forward(self, *args, **kwargs)
                finally:
                    _STATE._dispatched_prepare_attn_lid = -1
                    _STATE.sync_active_job = None
                    _STATE._sync_gdn_ctx = None
                    _STATE._sync_attn_prep_ctx = None
                    _STATE.deferred_k_scatter = None
                    _STATE._ext_slots_reset_done = False

            qwen3_5.Qwen3_5Model.forward = _patched_qwen35_model_forward
        _STATE._deferred_k_scatter_hook_installed = not staged
        _green_ar_sms_cfg = _get_green_ar_sms()
        print(
            f"[sglang_qwen38_sparse] Enabled P4 Sync-Only Sliced W7 Indexer "
            f"(mode={_SYNC_MODE}, shift=L-{_PRED_SHIFT_VAL:.1f}, slice_ctas={_SYNC_SLICE_CTAS}, "
            f"green_ar_sms={_green_ar_sms_cfg}, join_before_gemm={int(_SYNC_JOIN_BEFORE_GEMM)}, "
            f"native_stages={int(staged)}, ar_green_split_ln={int(not staged and _AR_GREEN_SPLIT_LN)}, "
            f"down_proj_ar_overlap={int(not staged and _DOWN_PROJ_AR_OVERLAP)}, "
            f"defer_k_scatter={int(_DEFER_K_SCATTER_TO_OPROJ_AR)}, "
            f"d16_cuda={int(_USE_D16_CUDA)}, d16_p64_ctas={_resolve_d16_cuda_ctas(sliced=True)}, "
            f"d32_int4={int(_USE_D32_INT4)}, d32_acc_fp16={int(_D32_ACC_FP16)}, "
            f"d32_p64_ctas={_resolve_d32_cuda_ctas(sliced=True)}, "
            f"subpage_g={_SUBPAGE_G}, subpage_ctas={_resolve_subpage_ctas(sliced=True)}, "
            f"c2f_topk={int(_C2F_TOPK)}, c2f_g={_C2F_G}, c2f_cand={_C2F_CAND}, c2f_pdl={int(_C2F_PDL)}, "
            f"static_k_scale={_IK_FP8_STATIC_SCALE}, ar_pull_blocks={_CUSTOM_AR_PULL_BLOCKS})",
            flush=True,
        )
    elif _PRED_LAYER_OFFSET > 0 and hasattr(qwen3_5, "Qwen3_5LinearDecoderLayer"):
        LinearDecLayer = qwen3_5.Qwen3_5LinearDecoderLayer
        orig_linear_forward = LinearDecLayer.forward
        shift_is_1 = _PRED_LAUNCH_PRE_GDN

        def _maybe_launch_predictive_idx(
            lin_self,
            residual_in: Optional[Tensor],
            positions: Optional[Tensor],
            forward_batch,
        ) -> None:
            if residual_in is None or positions is None or forward_batch is None:
                return
            if not _is_sparse_decode_or_verify_batch(forward_batch):
                return
            target_attn = _STATE.pred_target_by_linear_layer.get(getattr(lin_self, "layer_id", -1))
            if target_attn is None or _STATE.idx_stream is None:
                return
            pid_p = target_attn._sparse_pair_id
            if pid_p not in _STATE.ik_pools:
                return
            fmode = getattr(forward_batch, "forward_mode", None)
            if fmode is None or (hasattr(fmode, "is_idle") and fmode.is_idle()):
                return
            bs_p = int(getattr(forward_batch, "batch_size", 0) or 0)
            n_tok_p = int(residual_in.shape[0])
            if bs_p <= 0 or n_tok_p <= 0:
                return
            be = get_attn_backend()
            fa_be = be
            for _ in range(4):
                if hasattr(fa_be, "forward_metadata"):
                    break
                if hasattr(fa_be, "full_attn_backend") and fa_be.full_attn_backend is not None:
                    fa_be = fa_be.full_attn_backend
                elif hasattr(fa_be, "attn_backend") and fa_be.attn_backend is not None:
                    fa_be = fa_be.attn_backend
                else:
                    break
            is_dec1 = bool(hasattr(fmode, "is_decode") and fmode.is_decode() and n_tok_p == bs_p)
            vq = (n_tok_p // bs_p) if (n_tok_p >= bs_p and (n_tok_p % bs_p) == 0) else 0
            is_ver = bool(
                hasattr(fmode, "is_target_verify")
                and fmode.is_target_verify()
                and getattr(fa_be, "topk", 1) <= 1
                and 1 <= vq <= 8
            )
            if not (is_dec1 or is_ver):
                return
            q_per_req_p = vq if is_ver else 1
            meta_p = getattr(fa_be, "forward_metadata", None)
            _seq_lens_all_p = getattr(forward_batch, "seq_lens", None)
            _rpi_all_p = getattr(forward_batch, "req_pool_indices", None)
            if _seq_lens_all_p is None or _rpi_all_p is None:
                return
            raw_seq_p = _seq_lens_all_p[:bs_p]
            _cs_p = getattr(meta_p, "cache_seqlens_int32", None)
            tot_len_p = (
                _cs_p[:bs_p]
                if _cs_p is not None
                else ((raw_seq_p + q_per_req_p) if is_ver else raw_seq_p)
            )
            req_pool_p = _rpi_all_p[:bs_p]
            _rtt_p = _resolve_req_to_token(forward_batch, be, fa_be)
            if _rtt_p is None:
                return
            max_ctx_p = int(
                getattr(fa_be, "max_context_len", None) or getattr(be, "max_context_len", None) or 262144
            )
            score_stride_p = ((max_ctx_p + 255) // 256) * 256
            use_sp_p = _layer_uses_subpage(target_attn, q_per_req_p)
            use_c2f_p = _layer_uses_c2f(target_attn, q_per_req_p)
            if use_sp_p:
                fast_sel_p = None
                if pid_p not in _STATE.pair_sel_packed_buf:
                    return
            elif use_c2f_p:
                fast_sel_p = None
                if pid_p not in _STATE.pair_sel_packed_buf or _STATE._score_bf16_buf is None:
                    return
            else:
                fast_sel_p = _STATE.get_fast_selector(residual_in.device)
                if fast_sel_p is None or not getattr(fast_sel_p, "has_sr", False):
                    return
            sel_out_p = _STATE.pair_sel_packed_buf[pid_p][:bs_p]
            save_mtp_p = bool(_SHARE_MTP_LAST_PAIR and getattr(target_attn, "_sparse_is_last_pair", False))
            ir_pool_p = (
                _STATE._ir_bf16_buf
                if (_USE_W5_INDEXER and _STATE._ir_bf16_buf is not None)
                else _STATE._ir_buf
            )
            cur_s = torch.cuda.current_stream()
            idx_s = _STATE.idx_stream
            is_cap_p = torch.cuda.is_current_stream_capturing()
            res_for_idx = residual_in.clone() if _PRED_SYNC_CLONE else residual_in
            idx_s.wait_stream(cur_s)
            res_for_idx.record_stream(idx_s)
            with torch.cuda.stream(idx_s):
                if hasattr(target_attn, "input_layernorm"):
                    hs_pred = target_attn.input_layernorm(
                        res_for_idx if _PRED_SYNC_CLONE else res_for_idx.clone()
                    )
                    if isinstance(hs_pred, tuple):
                        hs_pred = hs_pred[0]
                else:
                    hs_pred = res_for_idx
                hs_2d_p = hs_pred.reshape(n_tok_p, hs_pred.shape[-1])
                if target_attn._sparse_attn_ord == 0 or _STATE._step_active_pos is None:
                    _STATE._step_active_pos = _STATE.compute_step_active_pos(raw_seq_p, tot_len_p)
                iq_p, iw_p, ir_p = run_fused_indexer_proj_and_scatter(
                    hs_2d_p,
                    target_attn._idx_wall,
                    target_attn._idx_q_norm,
                    target_attn._idx_k_norm_w,
                    target_attn._idx_k_norm_b,
                    forward_batch.out_cache_loc,
                    _STATE.ik_pools[pid_p],
                    _STATE._iq_buf,
                    _STATE._iw_buf,
                    ir_pool_p,
                    save_ik=False,
                    has_inkling=target_attn._sparse_has_inkling,
                    g_local=target_attn._sparse_g_local,
                    r_heads=target_attn._sparse_r_heads,
                    d_dim=target_attn._sparse_key_dim,
                    rel_rank=target_attn._sparse_rel_rank,
                    k_groups=target_attn._sparse_k_groups,
                    q_rms_norm=target_attn._sparse_q_rms_norm,
                    k_rms_norm=target_attn._sparse_k_rms_norm,
                    w_bias=target_attn._idx_w_bias,
                    positions=positions,
                    rope_cos=_STATE._rope_cos_cache,
                    rope_sin=_STATE._rope_sin_cache,
                    rope_dim=target_attn._sparse_rope_dim,
                    ik_scale_pool=_STATE.ik_scale_pools[pid_p],
                    idx_wall_qonly=getattr(target_attn, "_idx_wall_qonly", None),
                    k_int4_scale=getattr(target_attn, "_idx_k_int4_scale", 0.0),
                )
                select_sgl_packed_slots_multi_q(
                    iq_p,
                    iw_p,
                    ir_p if target_attn._sparse_has_inkling else None,
                    target_attn._idx_rel_table,
                    _STATE.ik_pools[pid_p],
                    req_pool_p,
                    raw_seq_p,
                    tot_len_p,
                    _rtt_p,
                    _STATE._score_buf,
                    _STATE._sel_pos_buf,
                    sel_out_p,
                    q_per_req=q_per_req_p,
                    score_stride=score_stride_p,
                    k_budget=_STATE.k_budget,
                    sink_tokens=_STATE.sink_tokens,
                    local_window=_STATE.local_window,
                    fast_selector=fast_sel_p,
                    scores_bf16_buf=_STATE._score_bf16_buf,
                    sample_f32_buf=_STATE._sample_f32_buf,
                    rel_table_bf16=target_attn._idx_rel_table_bf16,
                    rel_table_bf16_t=target_attn._idx_rel_table_bf16_t,
                    precomputed_active_pos=_STATE._step_active_pos,
                    precomputed_tile_prefix=_STATE._step_tile_prefix,
                    precomputed_page_prefix=_STATE._step_d16_page_prefix,
                    precomputed_page_prefix_k=_STATE._step_d16_page_prefix_k,
                    sel_pos_i32_buf=_STATE._sel_pos_i32_buf,
                    req_last_pair_packed=(_STATE.req_last_pair_packed if save_mtp_p else None),
                    req_last_pair_valid_len=(_STATE.req_last_pair_valid_len if save_mtp_p else None),
                    act_mode=target_attn._sparse_act_mode,
                    per_group_k=target_attn._sparse_per_group_k,
                    k_groups=target_attn._sparse_k_groups,
                    ik_scale_pool=_STATE.ik_scale_pools[pid_p],
                    subpage_scores_buf=_STATE._subpage_scores_buf,
                    subpage_q_h_buf=_STATE._subpage_q_h_buf,
                    subpage_w_h_buf=_STATE._subpage_w_h_buf,
                    subpage_page_prefix_buf=_STATE._subpage_page_prefix_buf,
                    c2f_chunk_max_buf=_STATE._c2f_chunk_max_buf,
                    k_int4_scale=getattr(target_attn, "_idx_k_int4_scale", 0.0),
                    cursor_state=(_STATE._induction_cursor if _INDUCTION_CURSOR else None),
                    cursor_slot_id=pid_p,
                )
            _STATE.pair_current_sel[pid_p] = sel_out_p
            _STATE.pred_pending[pid_p] = (
                cur_s,
                idx_s,
                sel_out_p,
                (raw_seq_p, tot_len_p, req_pool_p, _rtt_p, score_stride_p),
            )
            if target_attn._sparse_attn_ord == 0 and not is_cap_p:
                if is_ver:
                    _STATE.sparse_verify_steps += 1
                else:
                    _STATE.sparse_decode_steps += 1
                if ((_STATE.sparse_verify_steps + _STATE.sparse_decode_steps) & 63) == 1:
                    _STATE.dump_stats()

        def _patched_linear_forward(self, hidden_states, residual, **kwargs):
            if getattr(self, "layer_id", -1) not in _STATE.pred_target_by_linear_layer:
                return orig_linear_forward(self, hidden_states, residual, **kwargs)
            forward_batch = kwargs.get("forward_batch", None)
            if not _is_sparse_decode_or_verify_batch(forward_batch):
                return orig_linear_forward(self, hidden_states, residual, **kwargs)
            positions = kwargs.get("positions", None)
            hidden_states, residual = (
                self.layer_communicator.prepare_attn_and_capture_last_layer_outputs(
                    hidden_states,
                    residual,
                    forward_batch,
                    captured_last_layer_outputs=kwargs.get("captured_last_layer_outputs", None),
                )
            )
            if shift_is_1:
                _maybe_launch_predictive_idx(self, residual, positions, forward_batch)
            _fm_lin = getattr(forward_batch, "forward_mode", None)
            if not (_fm_lin is not None and hasattr(_fm_lin, "is_idle") and _fm_lin.is_idle()):
                hidden_states = self.linear_attn(hidden_states, forward_batch)
            hidden_states, residual = self.layer_communicator.prepare_mlp(
                hidden_states, residual, forward_batch
            )
            if not shift_is_1:
                _maybe_launch_predictive_idx(self, residual, positions, forward_batch)
            mlp_reduce_scatter = self.layer_communicator.should_use_reduce_scatter(forward_batch)
            fuse_mlp_allreduce = self.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(
                forward_batch
            )
            with qwen3_5.get_forward().scoped(
                fuse_mlp_allreduce=fuse_mlp_allreduce,
                mlp_reduce_scatter=mlp_reduce_scatter,
            ):
                if isinstance(self.mlp, qwen3_5.Qwen2MoeSparseMoeBlock):
                    hidden_states = self.mlp(hidden_states, forward_batch)
                else:
                    hidden_states = self.mlp(hidden_states)
            if fuse_mlp_allreduce:
                hidden_states._sglang_needs_allreduce_fusion = True
            else:
                hidden_states, residual = self.layer_communicator.postprocess_layer(
                    hidden_states, residual, forward_batch
                )
            return hidden_states, residual

        LinearDecLayer.forward = _patched_linear_forward

    step_log_path = os.environ.get("SGLANG_QWEN38_STEP_LOG", "").strip()
    if step_log_path:
        try:
            from sglang.srt.model_executor.model_runner import ModelRunner

            orig_mr_forward = ModelRunner.forward
            _step_buf: list[str] = []
            _step_state = {"prev_t1": None, "fp": None, "last_flush": time.perf_counter()}

            def _flush_step_buf() -> None:
                if not _step_buf:
                    return
                try:
                    if _step_state["fp"] is None:
                        Path(step_log_path).parent.mkdir(parents=True, exist_ok=True)
                        _step_state["fp"] = open(step_log_path, "a", encoding="utf-8")
                    _step_state["fp"].write("".join(_step_buf))
                    _step_state["fp"].flush()
                    _step_buf.clear()
                    _step_state["last_flush"] = time.perf_counter()
                except Exception:
                    _step_buf.clear()

            atexit.register(_flush_step_buf)

            def _timed_mr_forward(self_mr, forward_batch, *args, **kwargs):
                tp_group = getattr(self_mr, "tp_group", None)
                tp_rank = getattr(tp_group, "rank_in_group", None)
                if tp_rank is None:
                    tp_rank = getattr(self_mr, "tp_rank", None)
                if tp_rank is None and _STATE.tp_rank >= 0:
                    tp_rank = _STATE.tp_rank
                if tp_rank is None:
                    tp_rank = getattr(self_mr, "gpu_id", 0)
                _is_dummy_or_cap = (
                    forward_batch is None
                    or bool(getattr(forward_batch, "is_dummy", False))
                    or bool(getattr(self_mr, "_in_cuda_graph_capture", False))
                    or bool(getattr(self_mr, "is_capturing", False))
                    or torch.cuda.is_current_stream_capturing()
                )
                if tp_rank != 0 or _is_dummy_or_cap:
                    return orig_mr_forward(self_mr, forward_batch, *args, **kwargs)
                t0 = time.perf_counter()
                out = orig_mr_forward(self_mr, forward_batch, *args, **kwargs)
                t1 = time.perf_counter()
                if torch.cuda.is_current_stream_capturing():
                    return out
                try:
                    prev_t1 = _step_state["prev_t1"]
                    gap_ms = round((t0 - prev_t1) * 1000.0, 3) if prev_t1 is not None else 0.0
                    _step_state["prev_t1"] = t1
                    fm = getattr(forward_batch, "forward_mode", None)
                    mode_name = fm.name if hasattr(fm, "name") else str(fm)
                    bs = int(getattr(forward_batch, "batch_size", 0) or 0)
                    is_draft = 1 if getattr(self_mr, "is_draft_worker", False) else 0
                    ext_seq = getattr(forward_batch, "extend_seq_lens_cpu", None)
                    ext_pref = getattr(forward_batch, "extend_prefix_lens_cpu", None)
                    if ext_seq is not None and not getattr(ext_seq, "is_cuda", False):
                        nt = int(sum(ext_seq))
                        if ext_pref is not None and not getattr(ext_pref, "is_cuda", False):
                            c_sum = int(sum(ext_pref))
                            c_max = int(max(ext_pref)) if len(ext_pref) > 0 else 0
                        else:
                            c_sum = 0
                            c_max = 0
                    else:
                        in_ids = getattr(forward_batch, "input_ids", None)
                        nt = (
                            int(in_ids.shape[0])
                            if (in_ids is not None and getattr(in_ids, "ndim", 0) > 0)
                            else bs
                        )
                        sl_cpu = getattr(forward_batch, "seq_lens_cpu", None)
                        if sl_cpu is not None and not getattr(sl_cpu, "is_cuda", False):
                            if hasattr(sl_cpu, "sum"):
                                c_sum = int(sl_cpu.sum().item()) if sl_cpu.numel() > 0 else 0
                                c_max = int(sl_cpu.max().item()) if sl_cpu.numel() > 0 else 0
                            else:
                                c_sum = int(sum(sl_cpu))
                                c_max = int(max(sl_cpu)) if len(sl_cpu) > 0 else 0
                        else:
                            c_sum = 0
                            c_max = 0
                    _step_buf.append(
                        f'{{"t":{time.time():.3f},"d":{is_draft},"m":"{mode_name}","bs":{bs},'
                        f'"nt":{nt},"c_sum":{c_sum},"c_max":{c_max},'
                        f'"fwd_ms":{(t1 - t0) * 1000.0:.3f},"gap_ms":{gap_ms}}}\n'
                    )
                    if len(_step_buf) >= 50 or (t1 - _step_state["last_flush"]) >= 5.0:
                        _flush_step_buf()
                except Exception:
                    pass
                return out

            ModelRunner.forward = _timed_mr_forward
            print(f"[sglang_qwen38_sparse] Enabled rank-0 per-step timing logger -> {step_log_path}", flush=True)
        except Exception as _step_exc:
            print(f"[sglang_qwen38_sparse] WARN: step timing logger skipped ({_step_exc})", flush=True)

    _STATE.sparse_dense_above_len = _parse_sparse_dense_above_len()
    _install_dense_above_tag = (
        f", dense_above={_STATE.sparse_dense_above_len}" if _STATE.sparse_dense_above_len > 0 else ""
    )
    _SPARSE_INSTALLED = True
    _ik_int4_had_req = bool(_USE_IK_INT4_HAD or _parse_ik_int4_had_env())
    print(
        f"[sglang_qwen38_sparse] Installed SGLang Full-CG + q=4 MTP Sparse Attention hook "
        f"(k={_STATE.k_budget}{_install_dense_above_tag}, ik_fp8={_STATE.ik_fp8}, w7_balanced={_USE_W7_BALANCED}(bs={_W7_BLOCK_S_ENV}), "
        f"sr3_fast_out={_USE_SR3_FAST_OUT}, d32_int4={int(_USE_D32_INT4)}, d32_acc_fp16={int(_D32_ACC_FP16)}, "
        f"ik_int4_had={int(_ik_int4_had_req)}, "
        f"c2f_topk={int(_C2F_TOPK)}, c2f_g={_C2F_G}, c2f_cand={_C2F_CAND}, c2f_pdl={int(_C2F_PDL)}, "
        f"sparse_prefill={_SPARSE_PREFILL_ENABLED}, "
        f"sparse_prefill_p32={_SPARSE_PREFILL_P32}(K={_SPARSE_PREFILL_P32_K},dense={_SPARSE_PREFILL_P32_DENSE_LAYERS},min={_SPARSE_PREFILL_P32_MIN_LEN}), "
        f"mtp_share={_SHARE_MTP_LAST_PAIR}, ckpt={_STATE.ckpt_path})",
        flush=True,
    )
    if _ik_int4_had_req:
        print(
            f"[sglang_qwen38_sparse] Opt-in D=128 R=2 INT4 Hadamard scorer requested: "
            f"ik_int4_had=True (66 B/tok) (ctas={_resolve_d128_int4_ctas(sliced=False)}, "
            f"slice_ctas={_resolve_d128_int4_ctas(sliced=True)})",
            flush=True,
        )
    if _NATIVE_FA3_GQA:
        print(
            f"[sglang_qwen38_sparse] Opt-in Native FA3 Sparse-GQA active "
            f"(splits={_NATIVE_FA3_SPLITS}, pack_gqa={int(_NATIVE_FA3_PACK_GQA)})",
            flush=True,
        )
    if _INDUCTION_CURSOR:
        print(
            f"[sglang_qwen38_sparse] Opt-in Zero-Retrain Induction Cursor active "
            f"(M={_CURSOR_M}, W={_CURSOR_W})",
            flush=True,
        )


# ==============================================================================
# 5. Standalone Numerical & Full-CUDA-Graph Self-Test (`q=1`, `q=4`, & MTP Share)
# ==============================================================================


def _run_self_test() -> None:
    torch.manual_seed(1234)
    dev = torch.device("cuda")
    from sparseattn.decode.fast_selector import FastPagedSelector

    fast_sel = FastPagedSelector(_default_safe_cuda_build_dir())
    assert fast_sel.has_sr, "FastPagedSelector sr3 missing!"

    pool_slots = 40000
    hk_local = 1
    h_local = 6
    d_head = 256
    d_idx = 128
    r_heads = 8
    rel_rank = 16
    extent = 1024
    k_budget = 2048
    k_mtp = k_budget + 64
    score_stride = 262144
    sample_stride = (score_stride // 128) * 8

    k_buf = torch.randn((pool_slots, hk_local, d_head), device=dev, dtype=torch.bfloat16) * 0.2
    v_buf = torch.randn((pool_slots, hk_local, d_head), device=dev, dtype=torch.bfloat16) * 0.2
    ik_pool = torch.randn((pool_slots, d_idx), device=dev, dtype=torch.bfloat16) * 0.2

    bs = 4
    # Test mixed batch inside one CUDA Graph:
    # req 0: long (8192 > k=2048), req 1: short (512 <= k=2048), req 2: long (12000 > k=2048), req 3: padded (raw_len=0)!
    req_to_token = torch.zeros((8, 16384), device=dev, dtype=torch.int32)
    perm = torch.randperm(pool_slots - 1, device=dev, dtype=torch.int32) + 1
    req_to_token[0, :8208] = perm[:8208]
    req_to_token[1, :528] = perm[8208 : 8208 + 528]
    req_to_token[2, :12016] = perm[9000 : 9000 + 12016]

    req_pool_indices = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int32)
    raw_seq_lens = torch.tensor([8188, 508, 11996, 0], device=dev, dtype=torch.int32)
    total_lens_q4 = torch.tensor([8192, 512, 12000, 4], device=dev, dtype=torch.int32)

    scores_buf = torch.full((bs * hk_local * score_stride,), -float("inf"), device=dev, dtype=torch.float32)
    scores_bf16_buf = torch.full((bs * hk_local * score_stride,), -float("inf"), device=dev, dtype=torch.bfloat16)
    sample_f32_buf = torch.full((bs * hk_local * sample_stride,), -float("inf"), device=dev, dtype=torch.float32)
    sel_pos_buf = torch.zeros((bs, hk_local, k_budget), device=dev, dtype=torch.int64)
    sel_packed = torch.full((bs, hk_local, k_budget), -1, device=dev, dtype=torch.int64)
    req_last_packed = torch.full((8, hk_local, k_budget), -1, device=dev, dtype=torch.int64)
    req_last_valid_len = torch.zeros((8,), device=dev, dtype=torch.int32)
    mtp_sel_packed = torch.full((bs, hk_local, k_mtp), -1, device=dev, dtype=torch.int64)
    part_out_pool = torch.empty((bs * 16 * 32, 256), device=dev, dtype=torch.float32)
    part_ml_pool = torch.empty((bs * 16 * 32, 2), device=dev, dtype=torch.float32)

    q_3d = torch.randn((bs * 4, h_local, d_head), device=dev, dtype=torch.bfloat16) * 0.2
    iq = torch.randn((bs * 4, hk_local, r_heads, d_idx), device=dev, dtype=torch.bfloat16) * 0.2
    iw = torch.rand((bs * 4, hk_local, r_heads), device=dev, dtype=torch.float32) * 0.05
    ir = torch.randn((bs * 4, hk_local, rel_rank), device=dev, dtype=torch.bfloat16) * 0.05
    rel_table = torch.randn((hk_local, rel_rank, extent), device=dev, dtype=torch.float32) * 0.05
    rel_table_bf16 = rel_table.to(dtype=torch.bfloat16).contiguous()
    rel_table_bf16_t = rel_table[0].t().contiguous().to(dtype=torch.bfloat16)
    out_3d = torch.empty_like(q_3d)
    scale = d_head**-0.5

    # Warmup & capture inside a real PyTorch CUDAGraph (`q=4` MTP target_verify + SAVE_REQ_POOL)!
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        select_sgl_packed_slots_multi_q(
            iq, iw, ir, rel_table, ik_pool, req_pool_indices, raw_seq_lens, total_lens_q4, req_to_token,
            scores_buf, sel_pos_buf, sel_packed,
            q_per_req=4, score_stride=score_stride, k_budget=k_budget, sink_tokens=4, local_window=124,
            fast_selector=fast_sel,
            scores_bf16_buf=scores_bf16_buf, sample_f32_buf=sample_f32_buf,
            rel_table_bf16=rel_table_bf16, rel_table_bf16_t=rel_table_bf16_t,
            req_last_pair_packed=req_last_packed, req_last_pair_valid_len=req_last_valid_len,
        )
        run_sgl_sparse_gqa_multi_q(
            q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens_q4, out_3d, part_out_pool, part_ml_pool,
            q_per_req=4, scale=scale,
        )
    torch.cuda.current_stream().wait_stream(s)

    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        select_sgl_packed_slots_multi_q(
            iq, iw, ir, rel_table, ik_pool, req_pool_indices, raw_seq_lens, total_lens_q4, req_to_token,
            scores_buf, sel_pos_buf, sel_packed,
            q_per_req=4, score_stride=score_stride, k_budget=k_budget, sink_tokens=4, local_window=124,
            fast_selector=fast_sel,
            scores_bf16_buf=scores_bf16_buf, sample_f32_buf=sample_f32_buf,
            rel_table_bf16=rel_table_bf16, rel_table_bf16_t=rel_table_bf16_t,
            req_last_pair_packed=req_last_packed, req_last_pair_valid_len=req_last_valid_len,
        )
        run_sgl_sparse_gqa_multi_q(
            q_3d, k_buf, v_buf, sel_packed, raw_seq_lens, total_lens_q4, out_3d, part_out_pool, part_ml_pool,
            q_per_req=4, scale=scale,
        )
    out_3d.fill_(-99.0)
    cg.replay()
    torch.cuda.synchronize()

    # 1. Padded request (b=3) must output exact zeros!
    assert out_3d[12:16].abs().max().item() == 0.0, "Padded CG request did not zero output!"

    # 2. Short request (b=1, total_len=512 <= k=2048) must match EXACT dense causal SDPA across all 4 verify tokens!
    slots_b1 = req_to_token[1, :512].long()
    kb1 = k_buf[slots_b1, 0].float()  # [512, 256]
    vb1 = v_buf[slots_b1, 0].float()
    for q_idx in range(4):
        q_pos = 512 - 4 + q_idx
        qv = q_3d[4 + q_idx].float()  # [6, 256]
        logits = (qv @ kb1[: q_pos + 1].T) * scale
        probs = torch.softmax(logits, dim=-1)
        ref = (probs @ vb1[: q_pos + 1]).to(torch.bfloat16)
        err = (out_3d[4 + q_idx].float() - ref.float()).abs().max().item()
        assert err < 3e-3, f"Short causal q={q_idx} mismatch: max_err={err}"

    # 3. Long requests (b=0, b=2): verify exact causal SDPA over the selected `sel_packed` slots for all 4 verify tokens!
    for b_idx, tlen in ((0, 8192), (2, 12000)):
        pk = sel_packed[b_idx, 0]
        valid = pk >= 0
        assert int(valid.sum().item()) == k_budget
        f_slots = (pk[valid] >> 20).long()
        k_pos = (pk[valid] & 0xFFFFF).long()
        pos_set = set(k_pos.cpu().tolist())
        for must_p in (0, 1, 2, 3, tlen - 4, tlen - 3, tlen - 2, tlen - 1):
            assert must_p in pos_set, f"Missing mandatory pos={must_p} on b={b_idx}!"
        ks = k_buf[f_slots, 0].float()
        vs = v_buf[f_slots, 0].float()
        for q_idx in range(4):
            q_pos = tlen - 4 + q_idx
            cmask = k_pos <= q_pos
            qv = q_3d[4 * b_idx + q_idx].float()
            logits = (qv @ ks.T) * scale
            logits = logits.masked_fill(~cmask[None, :], -float("inf"))
            probs = torch.softmax(logits, dim=-1)
            ref = (probs @ vs).to(torch.bfloat16)
            err = (out_3d[4 * b_idx + q_idx].float() - ref.float()).abs().max().item()
            assert err < 3e-3, f"Long causal b={b_idx} q={q_idx} mismatch: max_err={err}"

    # 4. Wave 6B MTP Layer-64 Sparse KV Sharing inside CUDA Graph:
    #    - b=0 (`req=0`): `acc_len=1` (`total_len = 8190 = valid_len - 2`, must mask rejected 8190..8191 & zero duplicates!)
    #    - b=1 (`req=1`): short (`total_len = 514 <= 2112`, exact dense SDPA!)
    #    - b=2 (`req=2`): post-prefill fallback (`valid_len = 0`, `total_len = 12001`, 64 sinks + 2048 tail!)
    #    - b=3 (`req=3`): padded (`raw_len = 0`, exact zero!)
    assert int(req_last_valid_len[0].item()) == 8192
    assert int(req_last_valid_len[1].item()) == 0
    req_last_valid_len[2] = 0  # simulate post-prefill first draft step
    mtp_raw_lens = torch.tensor([8190, 514, 12001, 0], device=dev, dtype=torch.int32)
    mtp_tot_lens = torch.tensor([8190, 514, 12001, 1], device=dev, dtype=torch.int32)
    q_mtp = torch.randn((bs, h_local, d_head), device=dev, dtype=torch.bfloat16) * 0.2
    out_mtp = torch.empty_like(q_mtp)

    with torch.cuda.stream(s):
        _build_mtp_shared_sparse_packed_kernel[(triton.cdiv(k_mtp, 512), bs * hk_local)](
            req_pool_indices, mtp_raw_lens, mtp_tot_lens, req_to_token,
            req_last_packed, req_last_valid_len, mtp_sel_packed,
            req_to_token.stride(0), 8, hk_local, k_budget, k_mtp,
            TAIL_LEN=64, BLOCK_K=512,
            RTT_ROWS=int(req_to_token.shape[0]),
            RTT_COLS=int(req_to_token.shape[1]),
            KV_POOL_SLOTS=int(k_buf.shape[0]),
            num_warps=4,
        )
        run_sgl_sparse_gqa_multi_q(
            q_mtp, k_buf, v_buf, mtp_sel_packed, mtp_raw_lens, mtp_tot_lens, out_mtp, part_out_pool, part_ml_pool,
            q_per_req=1, scale=scale,
        )
    torch.cuda.current_stream().wait_stream(s)

    cg_mtp = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg_mtp):
        _build_mtp_shared_sparse_packed_kernel[(triton.cdiv(k_mtp, 512), bs * hk_local)](
            req_pool_indices, mtp_raw_lens, mtp_tot_lens, req_to_token,
            req_last_packed, req_last_valid_len, mtp_sel_packed,
            req_to_token.stride(0), 8, hk_local, k_budget, k_mtp,
            TAIL_LEN=64, BLOCK_K=512,
            RTT_ROWS=int(req_to_token.shape[0]),
            RTT_COLS=int(req_to_token.shape[1]),
            KV_POOL_SLOTS=int(k_buf.shape[0]),
            num_warps=4,
        )
        run_sgl_sparse_gqa_multi_q(
            q_mtp, k_buf, v_buf, mtp_sel_packed, mtp_raw_lens, mtp_tot_lens, out_mtp, part_out_pool, part_ml_pool,
            q_per_req=1, scale=scale,
        )
    out_mtp.fill_(-99.0)
    cg_mtp.replay()
    torch.cuda.synchronize()

    assert out_mtp[3].abs().max().item() == 0.0, "MTP padded request did not zero output!"
    for b_idx, tlen in ((0, 8190), (1, 514), (2, 12001)):
        pk = mtp_sel_packed[b_idx, 0]
        valid = pk >= 0
        f_slots = (pk[valid] >> 20).long()
        k_pos = (pk[valid] & 0xFFFFF).long()
        pos_list = k_pos.cpu().tolist()
        assert len(pos_list) == len(set(pos_list)), f"Duplicate key_pos in MTP sparse b={b_idx}!"
        assert max(pos_list) == tlen - 1 and all(0 <= p < tlen for p in pos_list), f"Invalid pos range on b={b_idx}!"
        if tlen > k_mtp:
            for p_tail in range(tlen - 64, tlen):
                assert p_tail in set(pos_list), f"Missing fresh tail pos={p_tail} on b={b_idx}!"
        ks = k_buf[f_slots, 0].float()
        vs = v_buf[f_slots, 0].float()
        logits = (q_mtp[b_idx].float() @ ks.T) * scale
        ref = (torch.softmax(logits, dim=-1) @ vs).to(torch.bfloat16)
        err = (out_mtp[b_idx].float() - ref.float()).abs().max().item()
        assert err < 3e-3, f"MTP sparse b={b_idx} mismatch: max_err={err}"

    print(
        "[sglang_qwen38_sparse] SELF-TEST PASSED! (Full CUDA Graph q=4 + MTP Layer-64 Shared Sparse max_err < 3e-3, 0 dupes)",
        flush=True,
    )


if __name__ == "__main__":
    _run_self_test()
