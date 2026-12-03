# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 的索引 K 投影和同页量化写回，供 96 个当前 token 的 C2A 路径使用。"""

import pypto.language as pl
from config import C2A_STORAGE_ROWS, INDEX_CACHE_GROUP, FLASH
from decode_indexer import INDEX_PROJ_K_TILE, publish_index_worker

HEAD_DIM = FLASH.head_dim
INDEX_DIM = FLASH.index_head_dim
INDEX_BYTES = INDEX_DIM // 2 + INDEX_DIM // INDEX_CACHE_GROUP
TOKEN_TILE = 96


@pl.jit.incore(level=pl.Level.AIC)
def _index_key_owner_cube(
    latent: pl.Tensor, weight: pl.Tensor, projected: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT32]
):
    pl.func_attr({"split_aiv": True})
    cluster = pl.tile.get_block_idx()
    # 每个簇独立投影全部 96 行，两个 AIV 按物理页分工，只消费所属的行。
    acc = pl.tile.create([TOKEN_TILE, INDEX_DIM], dtype=pl.FP32)
    for k in pl.range(0, HEAD_DIM, INDEX_PROJ_K_TILE):
        x = pl.load(
            latent,
            [0, k],
            [TOKEN_TILE, INDEX_PROJ_K_TILE],
            valid_shape=[pl.cast(active, pl.INDEX), INDEX_PROJ_K_TILE],
            target_memory=pl.Mem.Mat,
        )
        w = pl.load(
            weight,
            [k, 0],
            [INDEX_PROJ_K_TILE, INDEX_DIM],
            target_memory=pl.Mem.Mat,
            cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
        acc = pl.matmul_acc(acc, pl.set_validshape(x, TOKEN_TILE, INDEX_PROJ_K_TILE), w, init_cond=(k == 0))
    projected = pl.store(
        pl.set_validshape(acc, pl.cast(active, pl.INDEX), INDEX_DIM), [cluster * TOKEN_TILE, 0], projected
    )
    pl.system.set_intra_block(2, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
    pl.system.set_intra_block(18, pipe=pl.PipeType.FIX, core_type=pl.KernelType.AIC)
    return projected


@pl.jit.incore(level=pl.Level.AIV)
def _index_key_owner_vector(
    source: pl.Tensor,
    weight: pl.Tensor,
    cosine: pl.Tensor,
    sine: pl.Tensor,
    slots_matrix: pl.Tensor,
    page_bytes: pl.InOut[pl.Tensor],
    num_tokens: pl.Scalar[pl.INT32],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    cluster = pl.tile.get_block_idx()
    worker = cluster * 2 + pl.tile.get_subblock_idx()
    workers = pl.tile.get_block_num() * 2
    if pl.tile.get_subblock_idx() == 0:
        pl.system.wait_intra_block(2, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    else:
        pl.system.wait_intra_block(18, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIV)
    _written, _scales = publish_index_worker(
        source,
        weight,
        cosine,
        sine,
        slots_matrix,
        page_bytes,
        page_bytes,
        num_tokens,
        C2A_STORAGE_ROWS,
        worker,
        workers,
        cluster * TOKEN_TILE,
        True,
        C2A_STORAGE_ROWS,
    )
    return page_bytes


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _index_key_owner_group(
    latent: pl.Tensor,
    wk: pl.Tensor,
    gamma: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    slots: pl.Tensor,
    pages: pl.InOut[pl.Tensor],
    scratch: pl.InOut[pl.Tensor],
    active: pl.Scalar[pl.INT32],
):
    scratch = _index_key_owner_cube(latent, wk, scratch, active)
    pages = _index_key_owner_vector(scratch, gamma, cos, sin, slots, pages, active)
    return pages, scratch


@pl.jit.inline(auto_scope=False)
def project_publish_key(
    latent: pl.Tensor,
    wk: pl.Tensor,
    gamma: pl.Tensor,
    cos: pl.Tensor,
    sin: pl.Tensor,
    slots: pl.Tensor,
    cache: pl.Tensor,
    active: pl.Scalar[pl.INT32],
):
    workers = pl.min(8, pl.system.available_cluster_count())
    staged = pl.create_tensor([workers * TOKEN_TILE, INDEX_DIM], dtype=pl.BF16)
    ids = pl.reshape(slots, [1, pl.tensor.dim(slots, 0)])
    flat = pl.reshape(cache, [pl.tensor.dim(cache, 0), C2A_STORAGE_ROWS * INDEX_BYTES])
    with pl.spmd(workers, name_hint="index_key_page_owner"):
        _written, _projected = _index_key_owner_group(latent, wk, gamma, cos, sin, ids, flat, staged, active)
    return cache
