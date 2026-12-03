# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""将 FFN 前的归一化、四路投影与 Sinkhorn 编排在同一个 MIX 任务内。"""

import pypto.language as pl
from hc import hc_linear_worker, hc_sinkhorn_worker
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
def _ffn_hc_vector_work(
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
    banded: pl.constexpr,
):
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
        for local in pl.pipeline(rows, stage=2):
            row = start + local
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
            inverse_tile = pl.reshape(rms_row, [1, 64])
            pl.store(pl.set_validshape(inverse_tile, 1, 1), [0, row], inv_rms)
            collapsed = pl.reshape(collapsed, [1, D])
            pl.store(collapsed, [row, 0], raw_output)
            normalized = _rms_norm_rows(collapsed, gamma, D, 1, D * 4 // 5)
            normalized = pl.reshape(normalized, [1, D])
            pl.store(normalized, [row, 0], output)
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
        banded,
    )
    return output, raw_output, inv_rms, pre_mix, post_mix, residual_mix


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
    return _ffn_hc_vector_work(x_hc, pre_input, norm_weight, output, raw_output, inv_rms,
                               partials, scale, base, pre_mix, post_mix, residual_mix, False)


@pl.jit.incore(level=pl.Level.AIV)
def _ffn_band_hc_vector(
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
    return _ffn_hc_vector_work(x_hc, pre_input, norm_weight, output, raw_output, inv_rms,
                               partials, scale, base, pre_mix, post_mix, residual_mix, True)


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


@pl.jit.incore(level=pl.Level.AIC)
def _ffn_band_hc_cube():
    pl.func_attr({"split_aiv": True})
    pl.system.barrier(pipe=pl.PipeType.ALL)
    pl.system.syncall(core_type=pl.KernelType.MIX)


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _ffn_band_hc_group(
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
    _ffn_band_hc_cube()
    output, raw_output, inv_rms, pre_mix, post_mix, residual_mix = _ffn_band_hc_vector(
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
    padded_rows = (tokens + 15) // 16 * 16
    inv_rms = pl.create_tensor([1, padded_rows], dtype=pl.FP32)
    partials = pl.reshape(band_partials, [32, padded_rows * 32])
    xf = pl.reshape(x_hc, [tokens, HC_DIM])
    pf = pl.reshape(pre_input, [1, tokens * HC_MULT])
    sf = pl.reshape(scale, [1, 3])
    bf = pl.reshape(base, [1, MIX_HC])
    cf = pl.reshape(residual_mix, [tokens, HC_MULT * HC_MULT])
    with pl.spmd(pl.system.available_cluster_count(), sync_start=True, name_hint="ffn_mhc"):
        result, collapsed, rms, dots, pre_done, post_done, comb_done = _ffn_band_hc_group(
            xf,
            pf,
            norm_weight,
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
