# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""将 FFN 前的归一化、四路投影与 Sinkhorn 编排在同一个 MIX 任务内。"""
"""A5 单卡 C2A：在 FlashMLA 的片上输出区完成逆 RoPE 和 OCP-MX32。"""

from pathlib import Path

import pypto.language as pl

from lightning_indexer import LI_INCLUDES

_SOURCE = Path(__file__).with_name("flash_mla") / "entry.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_SOURCE, aiv_source=_SOURCE,
               dual_aiv_dispatch=True, include_dirs=(*LI_INCLUDES, _SOURCE.parent))
def _flash_attention(
    query: pl.Tensor, window: pl.Tensor, window_indices: pl.Tensor,
    compressed: pl.Tensor, selected_indices: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, output: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    lse: pl.Out[pl.Tensor],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def fused_sparse_attention(
    query: pl.Tensor, window: pl.Tensor, window_indices: pl.Tensor,
    compressed: pl.Tensor, selected_indices: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, output: pl.Tensor, scales: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
):
    lse = pl.create_tensor([rows, 64], dtype=pl.FP32)
    with pl.spmd(32, sync_start=True, name_hint="c2a_flash_mla"):
        _flash_attention(query, window, window_indices, compressed, selected_indices, sink,
                         cos, sin, output, scales, lse)
