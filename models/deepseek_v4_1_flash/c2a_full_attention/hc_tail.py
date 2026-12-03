# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""普通权重使用 MIX 完成 FFN 前处理，预打包路径由 AIV 就地归并已就绪的分带投影。"""

import pypto.language as pl
from hc import hc_finish_rows, hc_linear_worker, hc_sinkhorn_worker
from hc import D, HC_DIM, HC_DIM_INV, HC_MULT, NORM_EPS, MIX_PAD, MIX_HC, LINEAR_OK
from rmsnorm import _rms_norm_rows


@pl.jit.incore(level=pl.Level.AIC)
def _ffn_hc_cube(x_hc: pl.Tensor, function: pl.Tensor, mixes_partials: pl.Out[pl.Tensor]):
    pl.func_attr({"split_aiv": True})
    worker = pl.tile.get_block_idx()
    t_dim = pl.tensor.dim(x_hc, 0)
    t_linear = (t_dim + 15) // 16 * 16
    tasks = (t_linear // 16) * LINEAR_OK
    mixes_partials = hc_linear_worker(
        x_hc, function, mixes_partials, t_dim, t_linear, worker, tasks, 16, 256, 1024
    )
    pl.system.barrier(pipe=pl.PipeType.ALL)
    pl.system.syncall(core_type=pl.KernelType.MIX)
    return mixes_partials


@pl.jit.inline(auto_scope=False)
def _ffn_normalize_row(x_flat: pl.Tensor, gamma: pl.Tile[[D], pl.BF16, pl.Mem.Vec],
                       mix: pl.Tile[[MIX_PAD], pl.FP32, pl.Mem.Vec], row: pl.Scalar[pl.INDEX],
                       local: pl.Scalar[pl.INDEX], raw_output: pl.Tensor, output: pl.Tensor):
    source = pl.load(x_flat, [row, 0], [1, HC_DIM], target_memory=pl.MemorySpace.Vec)
    source = pl.reshape(source, [HC_DIM])
    collapsed = pl.create_tile([D], dtype=pl.BF16, target_memory=pl.MemorySpace.Vec)
    rms_row = pl.create_tile([64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        full = pl.reg.full_mask(lanes=64)
        square_sum = pl.reg.broadcast(0.0, lanes=64, dtype=pl.FP32)
        mix0 = pl.reg.load(mix, offset=local * HC_MULT, lanes=1)
        mix1 = pl.reg.load(mix, offset=local * HC_MULT + 1, lanes=1)
        mix2 = pl.reg.load(mix, offset=local * HC_MULT + 2, lanes=1)
        mix3 = pl.reg.load(mix, offset=local * HC_MULT + 3, lanes=1)
        p0 = pl.reg.broadcast(mix0, lanes=64, dtype=pl.FP32)
        p1 = pl.reg.broadcast(mix1, lanes=64, dtype=pl.FP32)
        p2 = pl.reg.broadcast(mix2, lanes=64, dtype=pl.FP32)
        p3 = pl.reg.broadcast(mix3, lanes=64, dtype=pl.FP32)
        for chunk in pl.hardware_loop(D // 64):
            offset = chunk * 64
            stream0 = pl.reg.load(source, offset=offset, lanes=64)
            x0 = pl.reg.mul(stream0, p0, full)
            stream1 = pl.reg.load(source, offset=D + offset, lanes=64)
            x1 = pl.reg.mul(stream1, p1, full)
            stream2 = pl.reg.load(source, offset=2 * D + offset, lanes=64)
            x2 = pl.reg.mul(stream2, p2, full)
            stream3 = pl.reg.load(source, offset=3 * D + offset, lanes=64)
            x3 = pl.reg.mul(stream3, p3, full)
            sq0 = pl.reg.mul(stream0, stream0, full)
            sq1 = pl.reg.mul(stream1, stream1, full)
            sq2 = pl.reg.mul(stream2, stream2, full)
            sq3 = pl.reg.mul(stream3, stream3, full)
            sq01 = pl.reg.add(sq0, sq1, full)
            sq23 = pl.reg.add(sq2, sq3, full)
            square_sum = pl.reg.add(square_sum, pl.reg.add(sq01, sq23, full), full)
            value = pl.reg.add(pl.reg.add(pl.reg.add(x0, x1, full), x2, full), x3, full)
            rounded = pl.reg.convert(value, dtype=pl.BF16, rounding="R", saturate=False)
            _stored = pl.reg.store(collapsed, offset=offset, value=rounded, mask=full)
        total = pl.reg.reduce_sum(square_sum, full, reassoc=True)
        total = pl.reg.broadcast(total, lanes=64, dtype=pl.FP32)
        mean = pl.reg.muls(total, HC_DIM_INV, full)
        variance = pl.reg.adds(mean, NORM_EPS, full)
        one = pl.reg.broadcast(1.0, lanes=64, dtype=pl.FP32)
        inverse = pl.reg.sqrt(pl.reg.div(one, variance, full), full)
        _rms_written = pl.reg.store(rms_row, 0, inverse, full)
    collapsed = pl.reshape(collapsed, [1, D])
    pl.store(collapsed, [row, 0], raw_output)
    normalized = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
    normalized = pl.reshape(normalized, [1, D])
    pl.store(normalized, [row, 0], output)
    return rms_row


@pl.jit.incore(level=pl.Level.AIV)
def _ffn_hc_vector(
    x_hc: pl.Tensor,
    pre_input: pl.Tensor,
    norm_weight: pl.Tensor,
    output: pl.Out[pl.Tensor],
    raw_output: pl.Out[pl.Tensor],
    inv_rms: pl.InOut[pl.Tensor],
    partials: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    pre_mix: pl.Out[pl.Tensor],
    post_mix: pl.Out[pl.Tensor],
    residual_mix: pl.Out[pl.Tensor],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    worker = pl.tile.get_block_idx() * 2 + pl.tile.get_subblock_idx()
    workers = pl.tile.get_block_num() * 2
    tokens = pl.tensor.dim(x_hc, 0)
    x_flat = x_hc
    mix_flat = pre_input
    gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
    for start in pl.range(worker * 2, tokens, workers * 2):
        rows = pl.min(2, tokens - start)
        mix = pl.load(
            mix_flat,
            [0, start * HC_MULT],
            [1, MIX_PAD],
            valid_shape=[1, rows * HC_MULT],
            target_memory=pl.MemorySpace.Vec,
        )
        mix_vector = pl.reshape(pl.set_validshape(mix, 1, MIX_PAD), [MIX_PAD])
        for local in pl.pipeline(rows, stage=2):
            row = start + local
            rms_row = _ffn_normalize_row(x_flat, gamma, mix_vector, row, local, raw_output, output)
            inverse_tile = pl.reshape(rms_row, [1, 64])
            pl.store(pl.set_validshape(inverse_tile, 1, 1), [0, row], inv_rms)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    pl.system.syncall(core_type=pl.KernelType.MIX)
    pre_mix, post_mix, residual_mix = hc_sinkhorn_worker(
        inv_rms,
        partials,
        scale,
        base,
        pre_mix,
        post_mix,
        residual_mix,
        tokens,
        pl.tensor.dim(inv_rms, 1),
        worker,
        workers,
    )
    return output, raw_output, inv_rms, pre_mix, post_mix, residual_mix


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _ffn_hc_group(
    x_hc: pl.Tensor,
    pre_input: pl.Tensor,
    norm_weight: pl.Tensor,
    function: pl.Tensor,
    output: pl.Out[pl.Tensor],
    raw_output: pl.Out[pl.Tensor],
    inv_rms: pl.InOut[pl.Tensor],
    partials: pl.InOut[pl.Tensor],
    scale: pl.Tensor,
    base: pl.Tensor,
    pre_mix: pl.Out[pl.Tensor],
    post_mix: pl.Out[pl.Tensor],
    residual_mix: pl.Out[pl.Tensor],
):
    partials = _ffn_hc_cube(x_hc, function, partials)
    output, raw_output, inv_rms, pre_mix, post_mix, residual_mix = _ffn_hc_vector(
        x_hc,
        pre_input,
        norm_weight,
        output,
        raw_output,
        inv_rms,
        partials,
        scale,
        base,
        pre_mix,
        post_mix,
        residual_mix,
    )
    return output, raw_output, inv_rms, partials, pre_mix, post_mix, residual_mix


@pl.jit.inline(auto_scope=False)
def ffn_hc(
    x_hc: pl.Tensor,
    pre_input: pl.Tensor,
    norm_weight: pl.Tensor,
    function: pl.Tensor,
    output: pl.Tensor,
    raw_output: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
):
    tokens = pl.tensor.dim(x_hc, 0)
    padded_rows = (tokens + 15) // 16 * 16
    inv_rms = pl.create_tensor([1, padded_rows], dtype=pl.FP32)
    partials = pl.create_tensor([LINEAR_OK * padded_rows, MIX_PAD], dtype=pl.FP32)
    xf = pl.reshape(x_hc, [tokens, HC_DIM])
    pf = pl.reshape(pre_input, [1, tokens * HC_MULT])
    sf = pl.reshape(scale, [1, 3])
    bf = pl.reshape(base, [1, MIX_HC])
    cf = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="ffn_mhc"):
        result, collapsed, rms, dots, pre_done, post_done, comb_done = _ffn_hc_group(
            xf,
            pf,
            norm_weight,
            function,
            output,
            raw_output,
            inv_rms,
            partials,
            sf,
            bf,
            pre_mix,
            post_mix,
            cf,
        )
    return output, raw_output, pre_mix, post_mix, residual_mix


@pl.jit.inline(auto_scope=False)
def _load_pair_bands(partials: pl.Tensor, start: pl.Scalar[pl.INDEX]):
    """将两行的 32 个 D160 部分和归并为四组，沿用原有的浮点加法顺序。"""
    slab = pl.load(partials, [0, start * 32], [32, 64], target_memory=pl.Mem.Vec)
    slab_flat = pl.reshape(slab, [32 * 64])
    temp0 = pl.create_tile([192], pl.FP32, target_memory=pl.Mem.Vec)
    temp1 = pl.create_tile([192], pl.FP32, target_memory=pl.Mem.Vec)
    temp2 = pl.create_tile([192], pl.FP32, target_memory=pl.Mem.Vec)
    temp3 = pl.create_tile([192], pl.FP32, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        acc0 = pl.reg.load(slab_flat, offset=0, lanes=64)
        acc1 = pl.reg.load(slab_flat, offset=512, lanes=64)
        acc2 = pl.reg.load(slab_flat, offset=1024, lanes=64)
        acc3 = pl.reg.load(slab_flat, offset=1536, lanes=64)
        for j_band in pl.hardware_loop(7):
            part0 = pl.reg.load(slab_flat, offset=(1 + j_band) * 64, lanes=64)
            acc0 = pl.reg.add(acc0, part0, mask)
            part1 = pl.reg.load(slab_flat, offset=(9 + j_band) * 64, lanes=64)
            acc1 = pl.reg.add(acc1, part1, mask)
            part2 = pl.reg.load(slab_flat, offset=(17 + j_band) * 64, lanes=64)
            acc2 = pl.reg.add(acc2, part2, mask)
            part3 = pl.reg.load(slab_flat, offset=(25 + j_band) * 64, lanes=64)
            acc3 = pl.reg.add(acc3, part3, mask)
        saved0 = pl.reg.store(temp0, 0, acc0, mask)
        saved1 = pl.reg.store(temp1, 0, acc1, mask)
        saved2 = pl.reg.store(temp2, 0, acc2, mask)
        saved3 = pl.reg.store(temp3, 0, acc3, mask)
    return temp0, temp1, temp2, temp3



@pl.jit.incore(level=pl.Level.AIV)
def _ffn_owned_pair(
    x_hc: pl.Tensor,
    pre_input: pl.Tensor,
    norm_weight: pl.Tensor,
    output: pl.Out[pl.Tensor],
    raw_output: pl.Out[pl.Tensor],
    partials: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    pre_mix: pl.Out[pl.Tensor],
    post_mix: pl.Out[pl.Tensor],
    residual_mix: pl.Out[pl.Tensor],
):
    worker = pl.tile.get_block_idx()
    workers = pl.tile.get_block_num()
    tokens = pl.tensor.dim(x_hc, 0)
    gamma = pl.load(norm_weight, [0], [D], target_memory=pl.Mem.Vec)
    for start in pl.range(worker * 2, tokens, workers * 2):
        rows = pl.min(2, tokens - start)
        mix = pl.load(
            pre_input,
            [0, start * HC_MULT],
            [1, MIX_PAD],
            valid_shape=[1, rows * HC_MULT],
            target_memory=pl.MemorySpace.Vec,
        )
        # 每对行的逆 RMS 留在本核 UB，归并后的 pre/post 各只写一段 32 字节。
        inverse_pair = pl.create_tile([32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
        mix_vector = pl.reshape(pl.set_validshape(mix, 1, MIX_PAD), [MIX_PAD])
        for local in pl.pipeline(rows, stage=2):
            row = start + local
            rms_row = _ffn_normalize_row(x_hc, gamma, mix_vector, row, local, raw_output, output)
            with pl.reg_scope():
                first = pl.reg.active_mask(1, lanes=64)
                inv = pl.reg.load(rms_row, offset=0, lanes=64)
                dest = pl.reg.broadcast(pl.cast(local, pl.UINT32), lanes=64, dtype=pl.UINT32)
                inverse_pair = pl.reg.scatter(inverse_pair, dest, inv, first)
        p0, p1, p2, p3 = _load_pair_bands(partials, start)
        _saved_pre, _saved_post, _saved_comb = hc_finish_rows(p0, p1, p2, p3, inverse_pair, scale, base, start, rows,
                                                           pre_mix, post_mix, residual_mix, True)
    return output, raw_output, pre_mix, post_mix, residual_mix


@pl.jit.inline(auto_scope=False)
def ffn_hc_banded(
    x_hc: pl.Tensor,
    pre_input: pl.Tensor,
    norm_weight: pl.Tensor,
    band_partials: pl.Tensor,
    output: pl.Tensor,
    raw_output: pl.Tensor,
    scale: pl.Tensor,
    base: pl.Tensor,
    pre_mix: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
):
    tokens = pl.tensor.dim(x_hc, 0)
    partials = pl.reshape(band_partials, [32, tokens * 32])
    xf = pl.reshape(x_hc, [tokens, HC_DIM])
    pf = pl.reshape(pre_input, [1, tokens * HC_MULT])
    sf = pl.reshape(scale, [1, 3])
    bf = pl.reshape(base, [1, MIX_HC])
    # 一对连续行的四路系数恰好填满一个 32 字节写入块。
    pre_flat = pl.reshape(pre_mix, [1, tokens * HC_MULT])
    post_flat = pl.reshape(post_mix, [1, tokens * HC_MULT])
    comb_flat = pl.reshape(residual_mix, [1, tokens * HC_MULT * HC_MULT])
    workers = pl.min((tokens + 1) // 2, pl.system.available_aiv_count())
    with pl.spmd(workers, name_hint="ffn_mhc_pair"):
        _ffn_owned_pair(xf, pf, norm_weight, output, raw_output, partials, sf, bf, pre_flat, post_flat, comb_flat)
    return output, raw_output, pre_mix, post_mix, residual_mix
