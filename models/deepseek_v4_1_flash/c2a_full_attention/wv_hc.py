# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""在 Simpler 上运行预打包路径的分页索引、稀疏注意力和输出投影。"""
import os
from pathlib import Path
import pypto.language as pl
from decode_indexer import deepseek_select_attention
from lightning_indexer import LI_INCLUDES
from config import FLASH as M

LOCAL_H = M.num_attention_heads
HEAD_DIM = M.head_dim

_NATIVE = Path(__file__).resolve().parent / "native"
_root = os.environ.get("DEEPGEMM_ASCEND_ROOT")
if not _root:
    raise RuntimeError("构建 deepinfer_packed 需要 DEEPGEMM_ASCEND_ROOT 指向 DeepGEMM-Ascend 源码根目录")
_DEEPGEMM = Path(_root).expanduser().resolve() / "deep_gemm" / "include"
if not (_DEEPGEMM / "deep_gemm" / "experimental" / "v41f_wv_o_proj.hpp").is_file():
    raise FileNotFoundError(f"未找到 DeepGEMM-Ascend 设备头，检查 DEEPGEMM_ASCEND_ROOT={_root}")
_INCLUDES = (*LI_INCLUDES, _DEEPGEMM, _NATIVE)

_SCORE_SOURCE = _NATIVE / "index_score.cpp"


@pl.jit.extern(core_type="mixed", aic_source=_SCORE_SOURCE, aiv_source=_SCORE_SOURCE,
               dual_aiv_dispatch=True, include_dirs=_INCLUDES)
def _batched_index_score(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor,
    table: pl.Tensor, request_ids: pl.Tensor, lengths: pl.Tensor, metadata: pl.Tensor,
    scores: pl.Out[pl.Tensor], active: pl.Scalar[pl.INT64],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def select_batched_index(
    query: pl.Tensor, query_scale: pl.Tensor, weights: pl.Tensor, key: pl.Tensor, key_scale: pl.Tensor,
    table: pl.Tensor, request_ids: pl.Tensor, lengths: pl.Tensor, metadata: pl.Tensor,
    indices: pl.Tensor, num_tokens: pl.Scalar[pl.INT32], sorted_index: pl.constexpr,
):
    """按 64 行页计算索引分数，并沿用模型的 Top512 并列顺序和物理页映射。"""
    tokens = pl.tensor.dim(query, 0)
    page_rows = pl.tensor.dim(key, 1)
    width = (pl.tensor.dim(table, 1) * page_rows + 255) // 256 * 256
    active_rows = pl.cast(num_tokens, pl.INT64)
    scores = pl.create_tensor([tokens, width], dtype=pl.BF16)
    with pl.spmd(32, name_hint="qli_score") as scored:
        _batched_index_score(query, query_scale, weights, key, key_scale, table, request_ids, lengths,
                             metadata, scores, active_rows)
    deepseek_select_attention(scores, lengths, table, request_ids, indices, num_tokens, page_rows, sorted_index)
    return scored


_WVO_SOURCE = Path(__file__).with_name("flash_mla") / "entry_wvo.cpp"

@pl.jit.extern(core_type="mixed", aic_source=_WVO_SOURCE, aiv_source=_WVO_SOURCE,
               dual_aiv_dispatch=True, include_dirs=(*LI_INCLUDES, _WVO_SOURCE.parent))
def _flash_attention_wvo(
    query: pl.Tensor, window: pl.Tensor, window_indices: pl.Tensor,
    compressed: pl.Tensor, selected_indices: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, output: pl.Out[pl.Tensor], scales: pl.Out[pl.Tensor],
    lse: pl.Out[pl.Tensor],
) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def fused_sparse_attention_wvo(
    query: pl.Tensor, window: pl.Tensor, window_indices: pl.Tensor,
    compressed: pl.Tensor, selected_indices: pl.Tensor, sink: pl.Tensor,
    cos: pl.Tensor, sin: pl.Tensor, output: pl.Tensor, scales: pl.Tensor,
    rows: pl.Scalar[pl.INDEX],
):
    lse = pl.create_tensor([rows, 64], dtype=pl.FP32)
    with pl.spmd(32, sync_start=True, name_hint="c2a_flash_mla"):
        _flash_attention_wvo(query, window, window_indices, compressed, selected_indices, sink,
                         cos, sin, output, scales, lse)


@pl.jit.extern(core_type="mixed", aic_source=_NATIVE / "wv_hc_entry.cpp", aiv_source=_NATIVE / "wv_hc_entry.cpp",
               dual_aiv_dispatch=True, include_dirs=_INCLUDES)
def _native_wv_o_hc(context: pl.Tensor, sf: pl.Tensor, wv: pl.Tensor, wv_sf: pl.Tensor, wo: pl.Tensor,
                    wo_sf: pl.Tensor, mid: pl.Out[pl.Tensor], mid_sf: pl.Out[pl.Tensor],
                    residual: pl.Tensor, post: pl.Tensor, mix: pl.Tensor, output: pl.Out[pl.Tensor],
                    function: pl.Tensor, partials: pl.Out[pl.Tensor]) -> pl.Tensor:
    ...


@pl.jit.inline(auto_scope=False)
def native_wv_o_hc(context: pl.Tensor, sf: pl.Tensor, wv: pl.Tensor, wv_sf: pl.Tensor, wo: pl.Tensor,
                   wo_sf: pl.Tensor, residual: pl.Tensor, post: pl.Tensor, mix: pl.Tensor, output: pl.Out[pl.Tensor],
                   function: pl.Tensor, partials: pl.Tensor):
    """输入按行、头、量化组排列的 scale，输出本层完整 FP32 残差。"""
    mid = pl.create_tensor([96, 8192], dtype=pl.FP8E4M3FN)
    mid_sf = pl.create_tensor([128, 96], dtype=pl.INT16)
    with pl.spmd(32, sync_start=True, name_hint="native_wv_o_hc"):
        _native_wv_o_hc(context, sf, wv, wv_sf, wo, wo_sf, mid, mid_sf, residual, post, mix, output, function, partials)
    return output


@pl.jit.inline(auto_scope=False)
def native_attention_tail(query: pl.Tensor, window_indices: pl.Tensor, window_cache: pl.Tensor, topk_indices: pl.Tensor,
    compressed_cache: pl.Tensor, attn_sink: pl.Tensor, rope_cos: pl.Tensor, rope_sin: pl.Tensor,
    wo_a: pl.Tensor, wo_a_scale: pl.Tensor, wo_b: pl.Tensor, wo_b_scale: pl.Tensor,
    x_hc: pl.Tensor, attn_post: pl.Tensor, attn_residual: pl.Tensor, attention_hidden: pl.Tensor,
    capacity: pl.Scalar[pl.INDEX], num_tokens: pl.Scalar[pl.INT32], function: pl.Tensor, partials: pl.Tensor,
):
    attn_payload = pl.create_tensor([capacity, LOCAL_H * HEAD_DIM], dtype=pl.FP8E4M3FN)
    flash_scales = pl.create_tensor([capacity, LOCAL_H * (HEAD_DIM // 32)], dtype=pl.FP8E8M0)
    fused_sparse_attention_wvo(query, window_cache, window_indices, compressed_cache, topk_indices, attn_sink,
                               rope_cos, rope_sin, attn_payload, flash_scales, capacity)
    native_wv_o_hc(attn_payload, flash_scales, wo_a, wo_a_scale, wo_b, wo_b_scale,
                   x_hc, attn_post, attn_residual, attention_hidden, function, partials)
