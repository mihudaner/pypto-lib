# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""在向量核上生成 FP32 四路残差，同时产出本层注意力的归一化输入。"""

import pypto.language as pl

from hc import D, HC_MULT
from rmsnorm import _rms_norm_rows

SCALE_GROUPS = D // 32


@pl.jit.inline(auto_scope=False)
def collapsed_attention_input(
    sublayer: pl.Tensor,
    previous: pl.Tensor,
    post: pl.Tensor,
    mixing: pl.Tensor,
    pre: pl.Tensor,
    gamma: pl.Tensor,
    normalized: pl.Tensor,
    payload: pl.Tensor,
    scale_planes: pl.Tensor,
):
    tokens = pl.tensor.dim(sublayer, 0)
    input_rows = pl.reshape(previous, [tokens, HC_MULT * D])
    coefficients = pl.reshape(mixing, [tokens, HC_MULT * HC_MULT])
    padded = pl.tensor.dim(payload, 0)
    workers = pl.min((padded + 1) // 2, pl.system.available_cluster_count() * 2)
    with pl.spmd(workers, name_hint="hc_attention_input"):
        worker = pl.tile.get_block_idx()
        weight = pl.load(gamma, [0], [D], target_memory=pl.Mem.Vec)
        for start in pl.range(worker * 2, padded, pl.tile.get_block_num() * 2):
            # 两个相邻 token 的 scale 一次写到 M16 打包平面，尾行填零。
            staging = pl.tile.full([16, D // 32], dtype=pl.UINT8, value=0)
            for local in pl.range(2):
                row = start + local
                if row < tokens:
                    sub = pl.load(sublayer, [row, 0], [1, D], target_memory=pl.Mem.Vec)
                    old = pl.load(input_rows, [row, 0], [1, HC_MULT * D], target_memory=pl.Mem.Vec)
                    wpost = pl.load(
                        post, [row, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec
                    )
                    wpre = pl.load(pre, [row, 0], [1, 8], valid_shape=[1, HC_MULT], target_memory=pl.Mem.Vec)
                    comb = pl.load(coefficients, [row, 0], [1, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec)
                    x = pl.reshape(sub, [D])
                    r = pl.reshape(old, [HC_MULT * D])
                    wp = pl.reshape(wpost, [8])
                    wc = pl.reshape(wpre, [8])
                    wm = pl.reshape(comb, [HC_MULT * HC_MULT])
                    reduced = pl.tile.create([D], dtype=pl.BF16, target_memory=pl.Mem.Vec)
                    with pl.reg_scope():
                        mask = pl.reg.full_mask(lanes=64)
                        # 每个 token 的系数在 80 个向量片之间复用，保持原逐路 FP32 的运算顺序。
                        a_0 = pl.reg.broadcast(pl.reg.load(wp, 0, lanes=1), lanes=64, dtype=pl.FP32)
                        b0_0 = pl.reg.broadcast(pl.reg.load(wm, 0, lanes=1), lanes=64, dtype=pl.FP32)
                        b1_0 = pl.reg.broadcast(
                            pl.reg.load(wm, HC_MULT + 0, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b2_0 = pl.reg.broadcast(
                            pl.reg.load(wm, 2 * HC_MULT + 0, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b3_0 = pl.reg.broadcast(
                            pl.reg.load(wm, 3 * HC_MULT + 0, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        collapse_0 = pl.reg.broadcast(pl.reg.load(wc, 0, lanes=1), lanes=64, dtype=pl.FP32)
                        a_1 = pl.reg.broadcast(pl.reg.load(wp, 1, lanes=1), lanes=64, dtype=pl.FP32)
                        b0_1 = pl.reg.broadcast(pl.reg.load(wm, 1, lanes=1), lanes=64, dtype=pl.FP32)
                        b1_1 = pl.reg.broadcast(
                            pl.reg.load(wm, HC_MULT + 1, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b2_1 = pl.reg.broadcast(
                            pl.reg.load(wm, 2 * HC_MULT + 1, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b3_1 = pl.reg.broadcast(
                            pl.reg.load(wm, 3 * HC_MULT + 1, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        collapse_1 = pl.reg.broadcast(pl.reg.load(wc, 1, lanes=1), lanes=64, dtype=pl.FP32)
                        a_2 = pl.reg.broadcast(pl.reg.load(wp, 2, lanes=1), lanes=64, dtype=pl.FP32)
                        b0_2 = pl.reg.broadcast(pl.reg.load(wm, 2, lanes=1), lanes=64, dtype=pl.FP32)
                        b1_2 = pl.reg.broadcast(
                            pl.reg.load(wm, HC_MULT + 2, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b2_2 = pl.reg.broadcast(
                            pl.reg.load(wm, 2 * HC_MULT + 2, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b3_2 = pl.reg.broadcast(
                            pl.reg.load(wm, 3 * HC_MULT + 2, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        collapse_2 = pl.reg.broadcast(pl.reg.load(wc, 2, lanes=1), lanes=64, dtype=pl.FP32)
                        a_3 = pl.reg.broadcast(pl.reg.load(wp, 3, lanes=1), lanes=64, dtype=pl.FP32)
                        b0_3 = pl.reg.broadcast(pl.reg.load(wm, 3, lanes=1), lanes=64, dtype=pl.FP32)
                        b1_3 = pl.reg.broadcast(
                            pl.reg.load(wm, HC_MULT + 3, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b2_3 = pl.reg.broadcast(
                            pl.reg.load(wm, 2 * HC_MULT + 3, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        b3_3 = pl.reg.broadcast(
                            pl.reg.load(wm, 3 * HC_MULT + 3, lanes=1), lanes=64, dtype=pl.FP32
                        )
                        collapse_3 = pl.reg.broadcast(pl.reg.load(wc, 3, lanes=1), lanes=64, dtype=pl.FP32)
                        for k in pl.hardware_loop(D // 64):
                            col = k * 64
                            h = pl.reg.convert(pl.reg.load(x, col, lanes=64), dtype=pl.FP32)
                            r0 = pl.reg.load(r, col, lanes=64)
                            r1 = pl.reg.load(r, D + col, lanes=64)
                            r2 = pl.reg.load(r, 2 * D + col, lanes=64)
                            r3 = pl.reg.load(r, 3 * D + col, lanes=64)
                            summed = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
                            value = pl.reg.mul(h, a_0, mask)
                            value = pl.reg.mula(value, r0, b0_0, mask)
                            value = pl.reg.mula(value, r1, b1_0, mask)
                            value = pl.reg.mula(value, r2, b2_0, mask)
                            value = pl.reg.mula(value, r3, b3_0, mask)
                            summed = pl.reg.add(summed, pl.reg.mul(value, collapse_0, mask), mask)
                            value = pl.reg.mul(h, a_1, mask)
                            value = pl.reg.mula(value, r0, b0_1, mask)
                            value = pl.reg.mula(value, r1, b1_1, mask)
                            value = pl.reg.mula(value, r2, b2_1, mask)
                            value = pl.reg.mula(value, r3, b3_1, mask)
                            summed = pl.reg.add(summed, pl.reg.mul(value, collapse_1, mask), mask)
                            value = pl.reg.mul(h, a_2, mask)
                            value = pl.reg.mula(value, r0, b0_2, mask)
                            value = pl.reg.mula(value, r1, b1_2, mask)
                            value = pl.reg.mula(value, r2, b2_2, mask)
                            value = pl.reg.mula(value, r3, b3_2, mask)
                            summed = pl.reg.add(summed, pl.reg.mul(value, collapse_2, mask), mask)
                            value = pl.reg.mul(h, a_3, mask)
                            value = pl.reg.mula(value, r0, b0_3, mask)
                            value = pl.reg.mula(value, r1, b1_3, mask)
                            value = pl.reg.mula(value, r2, b2_3, mask)
                            value = pl.reg.mula(value, r3, b3_3, mask)
                            summed = pl.reg.add(summed, pl.reg.mul(value, collapse_3, mask), mask)
                            rounded = pl.reg.convert(summed, dtype=pl.BF16, rounding="R", saturate=False)
                            cv = pl.reg.store(reduced, col, rounded, mask)
                    bf = pl.reshape(reduced, [1, D])
                    norm = _rms_norm_rows(bf, weight, D, 1, D * 4 // 5)
                    pl.store(pl.reshape(norm, [1, D]), [row, 0], normalized)
                    norm2d = pl.reshape(norm, [1, D])
                    ma = pl.tile.create([1, 256], dtype=pl.BF16)
                    sc = pl.tile.create([1, 256], dtype=pl.BF16)
                    ma = pl.set_validshape(ma, 1, D // 32)
                    sc = pl.set_validshape(sc, 1, D // 32)
                    data, codes = pl.tile.quant_mx_raw(norm2d, ma, sc, group_axis=1)
                    pl.store(pl.reinterpret_view(data, pl.FP8E4M3FN), [row, 0], payload)
                    code_row = pl.reshape(codes, [D // 32])
                    code_buf = pl.reshape(staging, [16 * (D // 32)])
                    with pl.reg_scope():
                        for group in pl.hardware_loop(D // 1024):
                            sf = pl.reg.load(code_row, group * 32, lanes=32)
                            written = pl.reg.store(code_buf, local * (D // 32) + group * 32, sf)
                else:
                    zeros = pl.tile.full([1, D], dtype=pl.INT8, value=0)
                    pl.store(pl.reinterpret_view(zeros, pl.FP8E4M3FN), [row, 0], payload)
            scratch = pl.tile.create([1, 64 + D // 32], dtype=pl.UINT8)
            scale_bytes = pl.reshape(staging, [1, 16 * (D // 32)])
            zz = pl.tmov_x2zz(scale_bytes, scratch, group_axis=1, dst_rows=16, dst_cols=SCALE_GROUPS)
            paired = pl.reshape(pl.reinterpret_view(zz, pl.FP8E8M0), [D // 64, 32])
            band = pl.tile.slice(paired, [D // 64, 32], [0, 0], valid_shape=[D // 64, 4])
            pl.store(band, [start // 16 * (D // 64), (start % 16) * 2], scale_planes)
    return normalized, payload, scale_planes
