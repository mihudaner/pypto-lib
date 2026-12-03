# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 单卡第二层 C2A decode，从上一段 MoE 的残差更新至下一段 MoE 的 Sinkhorn。"""

import pypto.language as pl

from decode_c2a_full import (
    B_DYN, CACHE_ROWS_DYN, CMP_BLOCKS_DYN, COMPRESSED_CACHE_BYTES, D, HC_DIM, HC_MULT, HEAD_DIM,
    INDEX_BLOCKS_DYN, INDEX_CACHE_GROUP, INDEX_DIM, INDEX_H, INDEX_TOPK, LOCAL_H,
    LOCAL_O_GROUPS, LOCAL_O_WIDTH, MIX_HC, MX_GROUP, ORI_BLOCKS_DYN, O_GROUP_IN, O_LORA, Q_LORA,
    Q_START_DYN, ROPE_DIM, STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH, TABLE_DYN, T_DYN,
    WINDOW_CACHE_BYTES, decode_c2a_full,
)
from hc import PRE_NORM_STORE_T_TILE, hc_post, hc_pre_moe, hc_sinkhorn


@pl.jit
def c2a_full_attention_program(
    prev_sublayer: pl.Tensor[[T_DYN, D], pl.BF16],
    prev_residual: pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32],
    prev_post_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    prev_residual_mix: pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32],
    pre_mix: pl.Tensor[[T_DYN, HC_MULT], pl.FP32],
    hc_attn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_attn_scale: pl.Tensor[[3], pl.FP32],
    hc_attn_base: pl.Tensor[[MIX_HC], pl.FP32],
    attn_norm_weight: pl.Tensor[[D], pl.BF16],
    wq_a: pl.Tensor[[D, Q_LORA], pl.FP8E4M3FN],
    wq_a_scale: pl.Tensor[[D // MX_GROUP, Q_LORA], pl.FP8E8M0, pl.MX_B_NN],
    q_norm_weight: pl.Tensor[[Q_LORA], pl.BF16],
    wq_b: pl.Tensor[[Q_LORA, LOCAL_H * HEAD_DIM], pl.FP8E4M3FN],
    wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, LOCAL_H * HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    wkv: pl.Tensor[[D, HEAD_DIM], pl.FP8E4M3FN],
    wkv_scale: pl.Tensor[[D // MX_GROUP, HEAD_DIM], pl.FP8E8M0, pl.MX_B_NN],
    kv_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    attn_sink: pl.Tensor[[LOCAL_H], pl.FP32],
    wo_a: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN],
    wo_a_scale: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN // 32, O_LORA], pl.FP8E8M0],
    wo_b: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN],
    wo_b_scale: pl.Tensor[[LOCAL_O_WIDTH // MX_GROUP, D], pl.FP8E8M0, pl.MX_B_NN],
    rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    window_slots: pl.Tensor[[T_DYN], pl.INT64],
    window_indices: pl.Tensor[[T_DYN, 128], pl.INT32],
    window_cache: pl.InOut[pl.Tensor[[ORI_BLOCKS_DYN, 128, 1, WINDOW_CACHE_BYTES], pl.UINT8]],
    compressed_cache: pl.InOut[pl.Tensor[[CMP_BLOCKS_DYN, CACHE_ROWS_DYN, 1, COMPRESSED_CACHE_BYTES], pl.UINT8]],
    token_to_req_indices: pl.Tensor[[T_DYN], pl.INT32],
    compressed_lens: pl.Tensor[[T_DYN], pl.INT32],
    index_cache: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // 2], pl.UINT8]],
    index_cache_scale: pl.InOut[pl.Tensor[[INDEX_BLOCKS_DYN, CACHE_ROWS_DYN, 1, INDEX_DIM // INDEX_CACHE_GROUP], pl.FP8E8M0]],
    index_block_table: pl.Tensor[[B_DYN, TABLE_DYN], pl.INT32],
    position_ids: pl.Tensor[[T_DYN], pl.INT32],
    compressed_rope_cos: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressed_rope_sin: pl.Tensor[[T_DYN, ROPE_DIM // 2], pl.FP32],
    compressor_wkv: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    compressor_wgate: pl.Tensor[[D, HEAD_DIM], pl.BF16, pl.NZ],
    query_start_loc: pl.Tensor[[Q_START_DYN], pl.INT32],
    state_block_table: pl.Tensor[[B_DYN, 1], pl.INT32],
    state_cache: pl.InOut[pl.Tensor[[STATE_BLOCKS_DYN, STATE_CAPACITY, STATE_WIDTH], pl.FP32]],
    compressor_norm_weight: pl.Tensor[[HEAD_DIM], pl.BF16],
    compressed_slots: pl.Tensor[[T_DYN], pl.INT64],
    index_wk: pl.Tensor[[HEAD_DIM, INDEX_DIM], pl.BF16, pl.NZ],
    index_norm_weight: pl.Tensor[[INDEX_DIM], pl.BF16],
    index_wq_b: pl.Tensor[[Q_LORA, INDEX_H * INDEX_DIM], pl.FP8E4M3FN],
    index_wq_b_scale: pl.Tensor[[Q_LORA // MX_GROUP, INDEX_H * INDEX_DIM], pl.FP8E8M0, pl.MX_B_NN],
    index_weights_proj: pl.Tensor[[D, INDEX_H], pl.BF16, pl.NZ],
    topk_indices: pl.InOut[pl.Tensor[[T_DYN, INDEX_TOPK], pl.INT32]],
    hc_ffn_fn: pl.Tensor[[MIX_HC, HC_DIM], pl.FP32],
    hc_ffn_scale: pl.Tensor[[3], pl.FP32],
    hc_ffn_base: pl.Tensor[[MIX_HC], pl.FP32],
    ffn_norm_weight: pl.Tensor[[D], pl.BF16],
    attention_hidden: pl.Out[pl.Tensor[[T_DYN, HC_MULT, D], pl.FP32]],
    ffn_input: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    x_mixed: pl.Out[pl.Tensor[[T_DYN, D], pl.BF16]],
    next_pre_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    post_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT], pl.FP32]],
    residual_mix: pl.Out[pl.Tensor[[T_DYN, HC_MULT, HC_MULT], pl.FP32]],
):
    prev_sublayer.bind_dynamic(0, T_DYN)
    window_cache.bind_dynamic(0, ORI_BLOCKS_DYN)
    compressed_cache.bind_dynamic(0, CMP_BLOCKS_DYN)
    compressed_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache.bind_dynamic(0, INDEX_BLOCKS_DYN)
    index_cache.bind_dynamic(1, CACHE_ROWS_DYN)
    index_cache_scale.bind_dynamic(1, CACHE_ROWS_DYN)
    index_block_table.bind_dynamic(0, B_DYN)
    index_block_table.bind_dynamic(1, TABLE_DYN)
    query_start_loc.bind_dynamic(0, Q_START_DYN)
    state_cache.bind_dynamic(0, STATE_BLOCKS_DYN)
    capacity = pl.tensor.dim(prev_sublayer, 0)
    num_tokens = pl.cast(capacity, pl.INT32)
    x_hc = pl.create_tensor([capacity, HC_MULT, D], dtype=pl.FP32)
    hc_post(prev_sublayer, prev_residual, prev_post_mix, prev_residual_mix, x_hc, deps=None, dep_count=0)
    attn_pre_mix = pl.create_tensor([capacity, HC_MULT], dtype=pl.FP32)
    decode_c2a_full(
        x_hc, pre_mix,
        hc_attn_fn, hc_attn_scale, hc_attn_base,
        attn_norm_weight,
        wq_a, wq_a_scale, q_norm_weight, wq_b, wq_b_scale,
        wkv, wkv_scale, kv_norm_weight,
        attn_sink,
        wo_a, wo_a_scale, wo_b, wo_b_scale,
        rope_cos, rope_sin,
        window_slots, window_indices,
        window_cache,
        compressed_cache,
        token_to_req_indices, compressed_lens,
        index_cache, index_cache_scale, index_block_table,
        position_ids,
        compressed_rope_cos, compressed_rope_sin,
        compressor_wkv, compressor_wgate,
        query_start_loc, state_block_table, state_cache,
        compressor_norm_weight,
        compressed_slots,
        index_wk, index_norm_weight, index_wq_b, index_wq_b_scale, index_weights_proj,
        topk_indices,
        attention_hidden, attn_pre_mix,
        num_tokens,
    )
    inv_rms, partials = hc_pre_moe(
        attention_hidden, attn_pre_mix, ffn_norm_weight, ffn_input, x_mixed, num_tokens, hc_ffn_fn, PRE_NORM_STORE_T_TILE,
    )
    hc_sinkhorn(inv_rms, partials, hc_ffn_scale, hc_ffn_base, next_pre_mix, post_mix, residual_mix)
    return attention_hidden, ffn_input, x_mixed, next_pre_mix, post_mix, residual_mix


def compile_program(output_dir):
    """编译与批量及缓存页数无关的 A5 程序，同时导出运行端读取的张量描述。"""
    import ctypes
    import inspect
    import json
    from pathlib import Path

    from pypto.pypto_core import passes
    from pypto.runtime import ExecutionMode, RunConfig
    from pypto.backend import BackendType

    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    config = RunConfig(backend_type=BackendType.Ascend950, execution_mode=ExecutionMode.ONBOARD, save_kernels_dir=str(directory))
    runtime = passes.runtime_kind_from_name("host_build_graph_experimental")
    with passes.PassContext([], runtime=runtime):
        compiled = c2a_full_attention_program.compile(config=config)
    kernel = compiled.chip_callable
    if compiled.runtime_name != "host_build_graph":
        raise RuntimeError(f"需要 A5 host_build_graph，当前产物为 {compiled.runtime_name}")
    directory = compiled.output_dir
    (directory / "c2a_callable.bin").write_bytes(ctypes.string_at(kernel.buffer_ptr(), kernel.buffer_size()))
    dtypes = {
        pl.BF16: "bfloat16", pl.FP32: "float32", pl.INT32: "int32", pl.INT64: "int64",
        pl.UINT8: "uint8", pl.FP8E4M3FN: "float8_e4m3fn", pl.FP8E8M0: "float8_e8m0fnu",
    }
    metadata = json.loads((directory / "compiled_meta.json").read_text())
    annotations = inspect.signature(c2a_full_attention_program._func).parameters
    parameters = []
    for original, lowered in zip(metadata["params"], metadata["lowered_params"], strict=True):
        name = original["name"]
        if name != lowered["name"] or name not in annotations:
            raise ValueError(f"无法匹配降级后的参数 {name}")
        parameter = annotations[name]
        tensor = parameter.annotation
        shape = [value if isinstance(value, int) else value.name for value in tensor.shape]
        item = {"name": name, "dtype": dtypes[tensor.dtype], "shape": shape, "direction": original["direction"]}
        if original["shape"] != lowered["shape"]:
            if -1 in lowered["shape"]:
                raise ValueError(f"参数 {name} 的物理布局需要动态计算")
            item["storage_shape"] = lowered["shape"]
        parameters.append(item)
    (directory / "c2a_abi.json").write_text(json.dumps({"parameters": parameters}, indent=2) + "\n")
    return directory


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    print(compile_program(parser.parse_args().output_dir))
