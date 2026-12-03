# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""提前确定 96 行 C2A 解码的历史来源、压缩槽和环形状态写回范围。"""
from pathlib import Path
import pypto.language as pl

from compressor import _pool_and_publish_row
from config import C2A_STORAGE_ROWS
from lightning_indexer import LI_INCLUDES

CAPACITY = 96
PLAN_ROWS = CAPACITY + 1
TOKEN_BASE = 128
RING = 8
_SOURCE = Path(__file__).with_name("native") / "compress_plan.cpp"


@pl.jit.extern(core_type="aiv", source=_SOURCE, include_dirs=LI_INCLUDES)
def _compress_plan(ids: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, starts: pl.Tensor,
                   pages: pl.Tensor, plan: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT64],
                   blocks: pl.Scalar[pl.INT64]) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def prepare_compressor_rows(ids: pl.Tensor, positions: pl.Tensor, slots: pl.Tensor, starts: pl.Tensor,
                            pages: pl.Tensor, state: pl.Tensor, tokens: pl.Scalar[pl.INT32]):
    workers = pl.max(1, pl.min(pl.tensor.dim(pages, 0), pl.system.available_cluster_count()))
    active = pl.cast(tokens, pl.INT64)
    blocks = pl.cast(pl.tensor.dim(state, 0), pl.INT64)
    plan = pl.create_tensor([workers * PLAN_ROWS, 4], pl.INT64)
    with pl.spmd(1, name_hint="compressor_row_plan"):
        _compress_plan(ids, positions, slots, starts, pages, plan, active, blocks)
    return plan


@pl.jit.incore
def _compress_rows(kv: pl.Tensor, gate: pl.Tensor, state: pl.InOut[pl.Tensor], weight: pl.Tensor,
                   latent: pl.Out[pl.Tensor], cosine: pl.Tensor, sine: pl.Tensor,
                   cache: pl.InOut[pl.Tensor], plan: pl.Tensor):
    base = pl.tile.get_block_idx() * PLAN_ROWS
    count = pl.cast(pl.tensor.read(plan, [base, 0]), pl.INDEX)
    gamma = pl.reshape(pl.load(weight, [0], [512], target_memory=pl.Mem.Vec), [512])
    for entry in pl.range(1, count + 1):
        token = pl.cast(pl.tensor.read(plan, [base + entry, 0]), pl.INDEX) % TOKEN_BASE
        previous = pl.cast(pl.tensor.read(plan, [base + entry, 1]), pl.INDEX)
        if previous != -1:
            target = pl.tensor.read(plan, [base + entry, 2])
            latent, cache = _pool_and_publish_row(
                kv, gate, state, gamma, latent, cosine, sine, cache, token, previous, target, deepinfer_cache=True
            )
        else:
            zero = pl.tile.full([1, 512], dtype=pl.BF16, value=0.0)
            pl.store(zero, [token, 0], latent)

    # 同一物理状态页只有一个 owner，读完全部旧状态后才可覆盖环形槽。
    for (entry,) in pl.while_(init_values=(pl.cast(1, pl.INDEX),)):
        pl.cond(entry <= count)
        descriptor = pl.cast(pl.tensor.read(plan, [base + entry, 0]), pl.INDEX)
        length = descriptor // TOKEN_BASE
        if length > 0:
            token = descriptor % TOKEN_BASE
            row = pl.cast(pl.tensor.read(plan, [base + entry, 3]), pl.INDEX)
            values = pl.load(kv, [token, 0], [RING, 512], valid_shape=[length, 512], target_memory=pl.Mem.Vec)
            scores = pl.load(gate, [token, 0], [RING, 512], valid_shape=[length, 512], target_memory=pl.Mem.Vec)
            pl.store(values, [row, 512], state)
            pl.store(scores, [row, 0], state)
        entry = pl.yield_(entry + pl.max(length, 1))
    return state, latent, cache


@pl.jit.inline(auto_scope=False)
def publish_compressor_rows(kv: pl.Tensor, gate: pl.Tensor, state: pl.Tensor, weight: pl.Tensor,
                            latent: pl.Tensor, cosine: pl.Tensor, sine: pl.Tensor, cache: pl.Tensor, plan: pl.Tensor):
    ring = pl.reshape(state, [pl.tensor.dim(state, 0) * RING, 1024])
    packed = pl.reshape(cache, [pl.tensor.dim(cache, 0) * C2A_STORAGE_ROWS, 288])
    workers = pl.tensor.dim(plan, 0) // PLAN_ROWS
    with pl.spmd(workers, name_hint="c2a_pair_publish"):
        _compress_rows(kv, gate, ring, weight, latent, cosine, sine, packed, plan)
    return state, latent, cache
