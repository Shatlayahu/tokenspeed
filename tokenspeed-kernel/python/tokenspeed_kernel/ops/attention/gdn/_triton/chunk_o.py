# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# -*- coding: utf-8 -*-


import os

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.attention.gdn._triton.index import prepare_chunk_indices
from tokenspeed_kernel.ops.attention.gdn._triton.op import exp, safe_exp
from tokenspeed_kernel.platform import current_platform, pdl_enabled

# Enable the Ascend BF16 TP=2 OutputO optimization explicitly.
_HW4_OUTPUT_O = os.environ.get("TS_HW4_OUTPUT_O") == "1"
_HW4_OUTPUT_O_LOGGED = False


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BM: tl.constexpr,
    NUM_ROW_TILES: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    ENABLE_PDL: tl.constexpr,
):
    if ENABLE_PDL:
        tl.extra.cuda.gdc_wait()
        # Release successor setup; its wait still guards all dependent reads.
        tl.extra.cuda.gdc_launch_dependents()
    i_v = tl.program_id(0)
    rt = tl.program_id(1)
    i_t, tile_m = rt // NUM_ROW_TILES, rt % NUM_ROW_TILES
    i_bh = tl.program_id(2)
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    row_start = i_t * BT + tile_m * BM

    # offset calculation
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * K * V

    b_o = tl.zeros([BM, BV], dtype=tl.float32)
    b_A = tl.zeros([BM, BT], dtype=tl.float32)

    for i_k in range(tl.cdiv(K, BK)):
        p_q = tl.make_block_ptr(
            q, (T, K), (Hg * K, 1), (row_start, i_k * BK), (BM, BK), (1, 0)
        )
        p_k = tl.make_block_ptr(
            k, (K, T), (1, Hg * K), (i_k * BK, i_t * BT), (BK, BT), (0, 1)
        )
        p_h = tl.make_block_ptr(
            h, (K, V), (V, 1), (i_k * BK, i_v * BV), (BK, BV), (1, 0)
        )
        # [BT, BK]
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option="zero")
        # [BK, BT]
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option="zero")
        # [BK, BV]
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option="zero")

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, b_h)
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_gm = tl.make_block_ptr(g, (T,), (H,), (row_start,), (BM,), (0,))
        p_gn = tl.make_block_ptr(g, (T,), (H,), (i_t * BT,), (BT,), (0,))
        bgm = tl.load(p_gm, boundary_check=(0,), padding_option="zero")
        bgn = tl.load(p_gn, boundary_check=(0,), padding_option="zero")
        b_o = b_o * exp(bgm)[:, None]
        b_A = b_A * safe_exp(bgm[:, None] - bgn[None, :])

    o_m = tile_m * BM + tl.arange(0, BM)
    o_n = tl.arange(0, BT)
    m_A = o_m[:, None] >= o_n[None, :]
    b_A = tl.where(m_A, b_A, 0)

    p_v = tl.make_block_ptr(
        v, (T, V), (H * V, 1), (i_t * BT, i_v * BV), (BT, BV), (1, 0)
    )
    p_o = tl.make_block_ptr(
        o, (T, V), (H * V, 1), (row_start, i_v * BV), (BM, BV), (1, 0)
    )
    b_v = tl.load(p_v, boundary_check=(0, 1), padding_option="zero")

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0, 1))


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
) -> torch.Tensor:
    enable_pdl = pdl_enabled()
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    chunk_indices = (
        prepare_chunk_indices(cu_seqlens, BT) if cu_seqlens is not None else None
    )
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    o = torch.empty_like(v)

    BM = 16
    NUM_ROW_TILES = triton.cdiv(BT, BM)

    # HW4: eliminate redundant QK computation across V tiles.
    global _HW4_OUTPUT_O_LOGGED

    hw4_supported = (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and k.dtype == torch.bfloat16
        and v.dtype == torch.bfloat16
        and h.dtype == torch.bfloat16
        and K == 128
        and V == 128
        and Hg == 8
        and H == 16
    )

    hw4_active = _HW4_OUTPUT_O and hw4_supported

    bv = 128 if hw4_active or current_platform().is_cdna4 else 32

    if hw4_supported and not _HW4_OUTPUT_O_LOGGED:
        print(
            f"[HW4OutputO] enabled={int(hw4_active)} "
            f"BM={BM} BV={bv} K={K} V={V} "
            f"Hg={Hg} H={H}",
            flush=True,
        )
        _HW4_OUTPUT_O_LOGGED = True

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), NT * NUM_ROW_TILES, B * H)

    chunk_fwd_kernel_o[grid](
        q,
        k,
        v,
        h,
        g,
        o,
        cu_seqlens,
        chunk_indices,
        scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BM=BM,
        NUM_ROW_TILES=NUM_ROW_TILES,
        BK=128,
        # gfx950: one 128-wide V tile reads each chunk state once.
        BV=bv,
        num_warps=4,
        num_stages=2,
        ENABLE_PDL=enable_pdl,
        enable_ubuf_saving=True,
        multibuffer=False,
        **({"launch_pdl": True} if enable_pdl else {}),
    )
    return o
