# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""96 行 C2A 的 WV/O 一体化 MIX 任务，两次投影之间保留原有 BF16 与 MXFP8 舍入。"""

import pypto.language as pl
from o_proj import (
    D,
    HC_MULT,
    O_LORA,
    LOCAL_O_WIDTH,
    O_GROUP_IN,
    LOCAL_O_GROUPS,
    LOCAL_H,
    HEAD_DIM,
    POST_STRIDE,
    MX_GROUP,
    _oa_stream_vec_rows,
)


@pl.jit.incore(level=pl.Level.AIC)
def _wv_o_cube(
    payload: pl.Tensor,
    scale: pl.Tensor,
    wv: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ],
    wv_s: pl.Tensor,
    wo: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ],
    wo_s: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    mid_s: pl.InOut[pl.Tensor],
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    y: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INDEX],
):
    pl.func_attr({"split_aiv": True})
    wv_peer = pl.import_peer_buffer(name="wv_acc", peer_func="_wv_o_vector")
    wo_peer = pl.import_peer_buffer(name="wo_acc", peer_func="_wv_o_vector")
    pl.system.aic_initialize_pipe(wv_peer, dir_mask=1, slot_size=98304, slot_num=1, id=0)
    pl.system.aic_initialize_pipe(wo_peer, dir_mask=1, slot_size=61440, slot_num=1, id=1)
    pl.system.wait_intra_block(7, pipe=pl.PipeType.FIX)
    pl.system.wait_intra_block(23, pipe=pl.PipeType.FIX)
    worker = pl.tile.get_block_idx()
    group = worker // 4
    b_col = worker % 4 * 256
    packed_a = pl.tensor.view(scale, [rows, LOCAL_H * (HEAD_DIM // 32)], layout=pl.MX_A_ND)
    a_lo = pl.load(packed_a, [0, group * 64], [96, 64], valid_shape=[rows, 64], target_memory=pl.Mem.Mat)
    a_hi = pl.load(
        packed_a,
        [0, (LOCAL_O_GROUPS + group) * 64],
        [96, 64],
        valid_shape=[rows, 64],
        target_memory=pl.Mem.Mat,
    )
    packed_b = pl.tensor.view(wv_s, [LOCAL_O_WIDTH, 128])
    wb = pl.tensor.view(packed_b, [256, 128], offsets=[group * O_LORA + b_col, 0])
    bs = pl.tensor.view(wb, [128, 256], layout=pl.MX_B_NN)
    sb = pl.load(bs, [0, 0], [128, 256], target_memory=pl.Mem.Mat)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    wv_acc_tail = pl.create_tile([96, 256], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    for wv_event_tail in pl.unroll(2):
        pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, wv_event_tail, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, wv_event_tail, core_type=pl.KernelType.AIC)
    if 96 <= 128:
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
    wv_tail_group_count = 8
    wv_tail_step = 4 * 128
    if 96 <= 128:
        wv_tail_group_count = 4
        wv_tail_step = 8 * 128
    for wv_pair_tail in pl.range(wv_tail_group_count):
        wv_k_tail = wv_pair_tail * wv_tail_step
        if True:
            wv_payload_row_tail = 0
            wv_payload_k_tail = group * O_GROUP_IN + wv_k_tail
        else:
            wv_payload_row_tail = 0
            wv_payload_k_tail = wv_k_tail
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
        wv_a0_tail: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[0], pl.Mem.Mat] = (
            pl.load(
                payload, [wv_payload_row_tail, wv_payload_k_tail], [96, 2 * 128], target_memory=pl.Mem.Mat
            )
        )
        wv_b0_3d_tail: pl.Tile[
            [1, 2 * 128, 256], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[0], pl.Mem.Mat
        ] = pl.load(
            wv,
            [group, wv_k_tail, b_col],
            [1, 2 * 128, 256],
            target_memory=pl.Mem.Mat,
            cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
        wv_b0_tail = pl.reshape(wv_b0_3d_tail, [2 * 128, 256])
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
        wv_a1_tail: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[1], pl.Mem.Mat] = (
            pl.load(
                payload,
                [wv_payload_row_tail, wv_payload_k_tail + 2 * 128],
                [96, 2 * 128],
                target_memory=pl.Mem.Mat,
            )
        )
        wv_b1_3d_tail: pl.Tile[
            [1, 2 * 128, 256], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[1], pl.Mem.Mat
        ] = pl.load(
            wv,
            [group, wv_k_tail + 2 * 128, b_col],
            [1, 2 * 128, 256],
            target_memory=pl.Mem.Mat,
            cache=pl.CachePolicy.NOT_ALLOC_KEEP,
        )
        wv_b1_tail = pl.reshape(wv_b1_3d_tail, [2 * 128, 256])
        pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
        if 96 <= 128:
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
            wv_a2_tail: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[2], pl.Mem.Mat] = (
                pl.load(
                    payload,
                    [wv_payload_row_tail, wv_payload_k_tail + 4 * 128],
                    [96, 2 * 128],
                    target_memory=pl.Mem.Mat,
                )
            )
            wv_b2_3d_tail: pl.Tile[
                [1, 2 * 128, 256], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[2], pl.Mem.Mat
            ] = pl.load(
                wv,
                [group, wv_k_tail + 4 * 128, b_col],
                [1, 2 * 128, 256],
                target_memory=pl.Mem.Mat,
                cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            wv_b2_tail = pl.reshape(wv_b2_3d_tail, [2 * 128, 256])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
            wv_a3_tail: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[3], pl.Mem.Mat] = (
                pl.load(
                    payload,
                    [wv_payload_row_tail, wv_payload_k_tail + 6 * 128],
                    [96, 2 * 128],
                    target_memory=pl.Mem.Mat,
                )
            )
            wv_b3_3d_tail: pl.Tile[
                [1, 2 * 128, 256], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[3], pl.Mem.Mat
            ] = pl.load(
                wv,
                [group, wv_k_tail + 6 * 128, b_col],
                [1, 2 * 128, 256],
                target_memory=pl.Mem.Mat,
                cache=pl.CachePolicy.NOT_ALLOC_KEEP,
            )
            wv_b3_tail = pl.reshape(wv_b3_3d_tail, [2 * 128, 256])
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 3, core_type=pl.KernelType.AIC)
        else:
            wv_a2_tail = wv_a0_tail
            wv_b2_tail = wv_b0_tail
            wv_a3_tail = wv_a1_tail
            wv_b3_tail = wv_b1_tail
        for wv_bank_tail in pl.unroll(4):
            if wv_bank_tail < 2 or 96 <= 128:
                wv_panel_a_tail = wv_a0_tail
                wv_panel_b_tail = wv_b0_tail
                if wv_bank_tail == 1:
                    wv_panel_a_tail = wv_a1_tail
                    wv_panel_b_tail = wv_b1_tail
                if wv_bank_tail == 2:
                    wv_panel_a_tail = wv_a2_tail
                    wv_panel_b_tail = wv_b2_tail
                elif wv_bank_tail == 3:
                    wv_panel_a_tail = wv_a3_tail
                    wv_panel_b_tail = wv_b3_tail
                wv_panel_scales_tail = a_lo
                if wv_bank_tail % 2 == 1:
                    wv_panel_scales_tail = a_hi
                pl.system.wait_flag(
                    pl.PipeType.MTE2, pl.PipeType.MTE1, wv_bank_tail, core_type=pl.KernelType.AIC
                )
                for wv_piece_tail in pl.unroll(2):
                    wv_scale_index_tail = wv_k_tail // 128 + wv_bank_tail * 2 + wv_piece_tail
                    wv_scale_col_tail = wv_scale_index_tail * (128 // 32)
                    if True:
                        wv_left_scale_col_tail = (wv_scale_index_tail // 4 * 2 + wv_piece_tail) * (128 // 32)
                    else:
                        wv_left_scale_col_tail = wv_scale_col_tail
                    pl.system.wait_flag(
                        pl.PipeType.M, pl.PipeType.MTE1, wv_piece_tail, core_type=pl.KernelType.AIC
                    )
                    if wv_piece_tail == 0:
                        wv_left_tail: pl.Tile[
                            [96, 128], pl.FP8E4M3FN, pl.MemRef("wvo_left", slots=2)[0], pl.Mem.Left
                        ] = pl.tile.extract(wv_panel_a_tail, 0, 0, [96, 128], target_memory=pl.Mem.Left)
                        wv_right_tail: pl.Tile[
                            [128, 256], pl.FP8E4M3FN, pl.MemRef("wvo_r", slots=2)[0], pl.Mem.Right
                        ] = pl.tile.extract(wv_panel_b_tail, 0, 0, [128, 256], target_memory=pl.Mem.Right)
                        wv_left_scale_tail: pl.Tile[
                            [96, 128 // 32],
                            pl.FP8E8M0,
                            pl.MemRef("oa_left_scale", slots=2)[0],
                            pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            wv_panel_scales_tail,
                            0,
                            wv_left_scale_col_tail,
                            [96, 128 // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                        wv_right_scale_tail: pl.Tile[
                            [128 // 32, 256],
                            pl.FP8E8M0,
                            pl.MemRef("oa_right_scale", slots=2)[0],
                            pl.Mem.RightScale,
                        ] = pl.tile.extract(
                            sb, wv_scale_col_tail, 0, [128 // 32, 256], target_memory=pl.Mem.RightScale
                        )
                    else:
                        wv_left_tail: pl.Tile[
                            [96, 128], pl.FP8E4M3FN, pl.MemRef("wvo_left", slots=2)[1], pl.Mem.Left
                        ] = pl.tile.extract(wv_panel_a_tail, 0, 128, [96, 128], target_memory=pl.Mem.Left)
                        wv_right_tail: pl.Tile[
                            [128, 256], pl.FP8E4M3FN, pl.MemRef("wvo_r", slots=2)[1], pl.Mem.Right
                        ] = pl.tile.extract(wv_panel_b_tail, 128, 0, [128, 256], target_memory=pl.Mem.Right)
                        wv_left_scale_tail: pl.Tile[
                            [96, 128 // 32],
                            pl.FP8E8M0,
                            pl.MemRef("oa_left_scale", slots=2)[1],
                            pl.Mem.LeftScale,
                        ] = pl.tile.extract(
                            wv_panel_scales_tail,
                            0,
                            wv_left_scale_col_tail,
                            [96, 128 // 32],
                            target_memory=pl.Mem.LeftScale,
                        )
                        wv_right_scale_tail: pl.Tile[
                            [128 // 32, 256],
                            pl.FP8E8M0,
                            pl.MemRef("oa_right_scale", slots=2)[1],
                            pl.Mem.RightScale,
                        ] = pl.tile.extract(
                            sb, wv_scale_col_tail, 0, [128 // 32, 256], target_memory=pl.Mem.RightScale
                        )
                    pl.system.set_flag(
                        pl.PipeType.MTE1, pl.PipeType.M, wv_piece_tail, core_type=pl.KernelType.AIC
                    )
                    pl.system.wait_flag(
                        pl.PipeType.MTE1, pl.PipeType.M, wv_piece_tail, core_type=pl.KernelType.AIC
                    )
                    if wv_bank_tail == 0 and wv_piece_tail == 0 and (wv_pair_tail == 0):
                        pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
                        wv_acc_tail = pl.matmul_mx(
                            wv_left_tail, wv_left_scale_tail, wv_right_tail, wv_right_scale_tail
                        )
                    else:
                        wv_acc_tail = pl.matmul_mx_acc(
                            wv_acc_tail, wv_left_tail, wv_left_scale_tail, wv_right_tail, wv_right_scale_tail
                        )
                    pl.system.set_flag(
                        pl.PipeType.M, pl.PipeType.MTE1, wv_piece_tail, core_type=pl.KernelType.AIC
                    )
                pl.system.set_flag(
                    pl.PipeType.MTE1, pl.PipeType.MTE2, wv_bank_tail, core_type=pl.KernelType.AIC
                )
    if 96 <= 128:
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
    for wv_event_tail in pl.unroll(2):
        pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, wv_event_tail, core_type=pl.KernelType.AIC)
        pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, wv_event_tail, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    pl.system.tpush_to_aiv(wv_acc_tail, split=2, id=0)
    pl.system.set_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.FIX, pl.PipeType.M, 0, core_type=pl.KernelType.AIC)
    out_col = worker * 160
    ob = pl.load(wo_s, [0, out_col], [LOCAL_O_WIDTH // 32, 160], target_memory=pl.Mem.Mat)
    ob_b0: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[0], pl.Mem.Mat] = pl.load(
        wo, [0, out_col], [2 * 128, 160], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
    )
    ob_b1: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[1], pl.Mem.Mat] = pl.load(
        wo, [2 * 128, out_col], [2 * 128, 160], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
    )
    ob_b2: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[2], pl.Mem.Mat] = pl.load(
        wo, [4 * 128, out_col], [2 * 128, 160], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
    )
    ob_b3: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[3], pl.Mem.Mat] = pl.load(
        wo, [6 * 128, out_col], [2 * 128, 160], target_memory=pl.Mem.Mat, cache=pl.CachePolicy.NOT_ALLOC_KEEP
    )
    pl.system.barrier(pipe=pl.PipeType.ALL)
    pl.system.syncall(core_type=pl.KernelType.MIX)
    scale_rows = pl.tensor.dim(mid_s, 0)
    packed_mid = pl.tensor.view(mid_s, [96, LOCAL_O_WIDTH // 32], layout=pl.MX_A_ZZ)
    am = pl.load(packed_mid, [0, 0], [96, LOCAL_O_WIDTH // 32], target_memory=pl.Mem.Mat)
    ob_acc = pl.tile.create([96, 160], dtype=pl.FP32, target_memory=pl.Mem.Acc)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    ob_a0: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[0], pl.Mem.Mat] = pl.load(
        mid, [0, 0], [96, 2 * 128], target_memory=pl.Mem.Mat
    )
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
    ob_a1: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[1], pl.Mem.Mat] = pl.load(
        mid, [0, 2 * 128], [96, 2 * 128], target_memory=pl.Mem.Mat
    )
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
    ob_a2: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[2], pl.Mem.Mat] = pl.load(
        mid, [0, 4 * 128], [96, 2 * 128], target_memory=pl.Mem.Mat
    )
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 2, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
    ob_a3: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[3], pl.Mem.Mat] = pl.load(
        mid, [0, 6 * 128], [96, 2 * 128], target_memory=pl.Mem.Mat
    )
    pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 3, core_type=pl.KernelType.AIC)
    for ob_panel in pl.unroll(LOCAL_O_WIDTH // (2 * 128)):
        ob_bank = ob_panel % 4
        ob_panel_a = ob_a0
        ob_panel_b = ob_b0
        if ob_bank == 1:
            ob_panel_a = ob_a1
            ob_panel_b = ob_b1
        if ob_bank == 2:
            ob_panel_a = ob_a2
            ob_panel_b = ob_b2
        if ob_bank == 3:
            ob_panel_a = ob_a3
            ob_panel_b = ob_b3
        pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, ob_bank, core_type=pl.KernelType.AIC)
        for ob_fragment in pl.unroll(2):
            ob_slot = ob_fragment % 2
            ob_scale_col = (ob_panel * (2 * 128) + ob_fragment * 128) // MX_GROUP
            pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, ob_slot, core_type=pl.KernelType.AIC)
            ob_al: pl.Tile[[96, 128], pl.FP8E4M3FN, pl.MemRef("wvo_left", slots=2)[ob_slot], pl.Mem.Left] = (
                pl.tile.extract(ob_panel_a, 0, ob_fragment * 128, [96, 128], target_memory=pl.Mem.Left)
            )
            ob_br: pl.Tile[[128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_r", slots=2)[ob_slot], pl.Mem.Right] = (
                pl.tile.extract(ob_panel_b, ob_fragment * 128, 0, [128, 160], target_memory=pl.Mem.Right)
            )
            ob_sal: pl.Tile[
                [96, 128 // MX_GROUP],
                pl.FP8E8M0,
                pl.MemRef("ob_scale_a", slots=3)[2 * ob_slot],
                pl.Mem.LeftScale,
            ] = pl.tile.extract(am, 0, ob_scale_col, [96, 128 // MX_GROUP], target_memory=pl.Mem.LeftScale)
            ob_sbr: pl.Tile[
                [128 // MX_GROUP, 160],
                pl.FP8E8M0,
                pl.MemRef("ob_scale_b", slots=3)[2 * ob_slot],
                pl.Mem.RightScale,
            ] = pl.tile.extract(ob, ob_scale_col, 0, [128 // MX_GROUP, 160], target_memory=pl.Mem.RightScale)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, ob_slot, core_type=pl.KernelType.AIC)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, ob_slot, core_type=pl.KernelType.AIC)
            if ob_panel == 0 and ob_fragment == 0:
                ob_acc = pl.matmul_mx(ob_al, ob_sal, ob_br, ob_sbr)
            else:
                ob_acc = pl.matmul_mx_acc(ob_acc, ob_al, ob_sal, ob_br, ob_sbr)
            pl.system.set_flag(pl.PipeType.M, pl.PipeType.MTE1, ob_slot, core_type=pl.KernelType.AIC)
        pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, ob_bank, core_type=pl.KernelType.AIC)
        if ob_panel + 4 < LOCAL_O_WIDTH // (2 * 128):
            ob_next_k = (ob_panel + 4) * (2 * 128)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, ob_bank, core_type=pl.KernelType.AIC)
            if ob_bank == 0:
                ob_a0: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[0], pl.Mem.Mat] = (
                    pl.load(mid, [0, ob_next_k], [96, 2 * 128], target_memory=pl.Mem.Mat)
                )
                ob_b0: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[0], pl.Mem.Mat] = (
                    pl.load(
                        wo,
                        [ob_next_k, out_col],
                        [2 * 128, 160],
                        target_memory=pl.Mem.Mat,
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                )
            if ob_bank == 1:
                ob_a1: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[1], pl.Mem.Mat] = (
                    pl.load(mid, [0, ob_next_k], [96, 2 * 128], target_memory=pl.Mem.Mat)
                )
                ob_b1: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[1], pl.Mem.Mat] = (
                    pl.load(
                        wo,
                        [ob_next_k, out_col],
                        [2 * 128, 160],
                        target_memory=pl.Mem.Mat,
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                )
            if ob_bank == 2:
                ob_a2: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[2], pl.Mem.Mat] = (
                    pl.load(mid, [0, ob_next_k], [96, 2 * 128], target_memory=pl.Mem.Mat)
                )
                ob_b2: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[2], pl.Mem.Mat] = (
                    pl.load(
                        wo,
                        [ob_next_k, out_col],
                        [2 * 128, 160],
                        target_memory=pl.Mem.Mat,
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                )
            if ob_bank == 3:
                ob_a3: pl.Tile[[96, 2 * 128], pl.FP8E4M3FN, pl.MemRef("wvo_a", slots=4)[3], pl.Mem.Mat] = (
                    pl.load(mid, [0, ob_next_k], [96, 2 * 128], target_memory=pl.Mem.Mat)
                )
                ob_b3: pl.Tile[[2 * 128, 160], pl.FP8E4M3FN, pl.MemRef("wvo_b", slots=4)[3], pl.Mem.Mat] = (
                    pl.load(
                        wo,
                        [ob_next_k, out_col],
                        [2 * 128, 160],
                        target_memory=pl.Mem.Mat,
                        cache=pl.CachePolicy.NOT_ALLOC_KEEP,
                    )
                )
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, ob_bank, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.MTE1, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 1, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 2, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.MTE2, 3, core_type=pl.KernelType.AIC)
    pl.system.set_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    pl.system.wait_flag(pl.PipeType.M, pl.PipeType.FIX, 0, core_type=pl.KernelType.AIC)
    pl.system.tpush_to_aiv(ob_acc, id=1, split=1)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    return y


@pl.jit.incore(level=pl.Level.AIV)
def _wv_o_vector(
    payload: pl.Tensor,
    scale: pl.Tensor,
    wv: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ],
    wv_s: pl.Tensor,
    wo: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ],
    wo_s: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    mid_s: pl.InOut[pl.Tensor],
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    y: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INDEX],
):
    pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
    wv_buf = pl.reserve_buffer(name="wv_acc", size=49152)
    wo_buf = pl.reserve_buffer(name="wo_acc", size=30720)
    pl.system.aiv_initialize_pipe(c2v_consumer_buf=wv_buf, dir_mask=1, slot_size=98304, slot_num=1, id=0)
    pl.system.aiv_initialize_pipe(c2v_consumer_buf=wo_buf, dir_mask=1, slot_size=61440, slot_num=1, id=1)
    pl.system.set_intra_block(7, pipe=pl.PipeType.V)
    worker = pl.tile.get_block_idx()
    mid, mid_s = _oa_stream_vec_rows(mid, mid_s, worker, LOCAL_O_WIDTH, active, rows, 0, rows, 96, 256)
    pl.system.barrier(pipe=pl.PipeType.ALL)
    pl.system.syncall(core_type=pl.KernelType.MIX)
    lane = pl.tile.get_subblock_idx()
    start = lane * 48
    col = worker * 160
    streams = pl.tile.load(residual, [start * HC_MULT, col], [48 * HC_MULT, 160], target_memory=pl.Mem.Vec)
    post = pl.tile.load(
        post_mix, [start, 0], [48, POST_STRIDE], valid_shape=[48, HC_MULT], target_memory=pl.Mem.Vec
    )
    matrix = pl.tile.load(residual_mix, [start, 0], [48, HC_MULT * HC_MULT], target_memory=pl.Mem.Vec)
    streams_flat = pl.tile.reshape(streams, [48 * HC_MULT * 160])
    post_padded = pl.tile.set_validshape(post, 48, POST_STRIDE)
    post_flat = pl.tile.reshape(post_padded, [48 * POST_STRIDE])
    matrix_flat = pl.tile.reshape(matrix, [48 * HC_MULT * HC_MULT])
    received = pl.system.tpop_from_aic(shape=[48, 160], dtype=pl.FP32, split=1, id=1)
    rounded = pl.cast(received, target_type=pl.BF16, mode="rint")
    pl.system.tfree_to_aic(received, id=1)
    flat = pl.tile.reshape(rounded, [48 * 160])
    with pl.reg_scope():
        mask = pl.reg.full_mask(lanes=64)
        for local_row in pl.hardware_loop(48):
            row_offset = local_row * HC_MULT * 160
            # 先读完三个列区间，再写回有重叠的尾部列。
            raw_low = pl.reg.load(flat, local_row * 160, lanes=64)
            x_low = pl.reg.convert(raw_low, dtype=pl.FP32)
            r0_low = pl.reg.load(streams_flat, row_offset, lanes=64)
            r1_low = pl.reg.load(streams_flat, row_offset + 160, lanes=64)
            r2_low = pl.reg.load(streams_flat, row_offset + 2 * 160, lanes=64)
            r3_low = pl.reg.load(streams_flat, row_offset + 3 * 160, lanes=64)
            raw_mid = pl.reg.load(flat, local_row * 160 + 64, lanes=64)
            x_mid = pl.reg.convert(raw_mid, dtype=pl.FP32)
            r0_mid = pl.reg.load(streams_flat, row_offset + 64, lanes=64)
            r1_mid = pl.reg.load(streams_flat, row_offset + 160 + 64, lanes=64)
            r2_mid = pl.reg.load(streams_flat, row_offset + 2 * 160 + 64, lanes=64)
            r3_mid = pl.reg.load(streams_flat, row_offset + 3 * 160 + 64, lanes=64)
            raw_high = pl.reg.load(flat, local_row * 160 + 96, lanes=64)
            x_high = pl.reg.convert(raw_high, dtype=pl.FP32)
            r0_high = pl.reg.load(streams_flat, row_offset + 96, lanes=64)
            r1_high = pl.reg.load(streams_flat, row_offset + 160 + 96, lanes=64)
            r2_high = pl.reg.load(streams_flat, row_offset + 2 * 160 + 96, lanes=64)
            r3_high = pl.reg.load(streams_flat, row_offset + 3 * 160 + 96, lanes=64)
            for h in pl.hardware_loop(HC_MULT):
                post_weight = pl.reg.broadcast(
                    pl.reg.load(post_flat, local_row * POST_STRIDE + h, lanes=1), lanes=64, dtype=pl.FP32
                )
                out_low = pl.reg.mul(x_low, post_weight, mask)
                out_mid = pl.reg.mul(x_mid, post_weight, mask)
                out_high = pl.reg.mul(x_high, post_weight, mask)
                mix0_weight = pl.reg.broadcast(
                    pl.reg.load(matrix_flat, local_row * HC_MULT * HC_MULT + h, lanes=1),
                    lanes=64,
                    dtype=pl.FP32,
                )
                out_low = pl.reg.mula(out_low, r0_low, mix0_weight, mask)
                out_mid = pl.reg.mula(out_mid, r0_mid, mix0_weight, mask)
                out_high = pl.reg.mula(out_high, r0_high, mix0_weight, mask)
                mix1_weight = pl.reg.broadcast(
                    pl.reg.load(matrix_flat, local_row * HC_MULT * HC_MULT + HC_MULT + h, lanes=1),
                    lanes=64,
                    dtype=pl.FP32,
                )
                out_low = pl.reg.mula(out_low, r1_low, mix1_weight, mask)
                out_mid = pl.reg.mula(out_mid, r1_mid, mix1_weight, mask)
                out_high = pl.reg.mula(out_high, r1_high, mix1_weight, mask)
                mix2_weight = pl.reg.broadcast(
                    pl.reg.load(matrix_flat, local_row * HC_MULT * HC_MULT + 2 * HC_MULT + h, lanes=1),
                    lanes=64,
                    dtype=pl.FP32,
                )
                out_low = pl.reg.mula(out_low, r2_low, mix2_weight, mask)
                out_mid = pl.reg.mula(out_mid, r2_mid, mix2_weight, mask)
                out_high = pl.reg.mula(out_high, r2_high, mix2_weight, mask)
                mix3_weight = pl.reg.broadcast(
                    pl.reg.load(matrix_flat, local_row * HC_MULT * HC_MULT + 3 * HC_MULT + h, lanes=1),
                    lanes=64,
                    dtype=pl.FP32,
                )
                out_low = pl.reg.mula(out_low, r3_low, mix3_weight, mask)
                out_mid = pl.reg.mula(out_mid, r3_mid, mix3_weight, mask)
                out_high = pl.reg.mula(out_high, r3_high, mix3_weight, mask)
                _stored = pl.reg.store(streams_flat, row_offset + h * 160, out_low)
                _stored = pl.reg.store(streams_flat, row_offset + h * 160 + 64, out_mid)
                _stored = pl.reg.store(streams_flat, row_offset + h * 160 + 96, out_high)
    result = pl.tile.reshape(streams_flat, [48 * HC_MULT, 160])
    pl.tile.store(result, [start * HC_MULT, col], y)
    return mid, mid_s, y


@pl.jit.incore(level=pl.Level.CORE_GROUP)
def _wv_o_group(
    payload: pl.Tensor,
    scale: pl.Tensor,
    wv: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ],
    wv_s: pl.Tensor,
    wo: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ],
    wo_s: pl.Tensor,
    mid: pl.InOut[pl.Tensor],
    mid_s: pl.InOut[pl.Tensor],
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    y: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
    rows: pl.Scalar[pl.INDEX],
):
    y = _wv_o_cube(
        payload, scale, wv, wv_s, wo, wo_s, mid, mid_s, residual, post_mix, residual_mix, y, active, rows
    )
    return _wv_o_vector(
        payload, scale, wv, wv_s, wo, wo_s, mid, mid_s, residual, post_mix, residual_mix, y, active, rows
    )


@pl.jit.inline(auto_scope=False)
def c2a_wv_o(
    payload: pl.Tensor,
    scale: pl.Tensor,
    wv: pl.Tensor,
    wv_s: pl.Tensor,
    wo: pl.Tensor,
    wo_s: pl.Tensor,
    residual: pl.Tensor,
    post_mix: pl.Tensor,
    residual_mix: pl.Tensor,
    y: pl.Out[pl.Tensor],
    active: pl.Scalar[pl.INT32],
):
    rows = pl.tensor.dim(y, 0)
    wva: pl.Tensor[[LOCAL_O_GROUPS, O_GROUP_IN, O_LORA], pl.FP8E4M3FN, pl.NZ] = wv[:, :, :]
    wob: pl.Tensor[[LOCAL_O_WIDTH, D], pl.FP8E4M3FN, pl.NZ] = wo[:, :]
    mid = pl.create_tensor([rows, LOCAL_O_WIDTH], dtype=pl.FP8E4M3FN)
    mid_s = pl.create_tensor([96, LOCAL_O_WIDTH // 32], dtype=pl.FP8E8M0)
    residual_view = pl.reshape(residual, [rows * HC_MULT, D])
    matrix_view = pl.reshape(residual_mix, [rows, HC_MULT * HC_MULT])
    output_view = pl.reshape(y, [rows * HC_MULT, D])
    with pl.spmd(pl.system.available_cluster_count(), name_hint="c2a_wv_o_hc", sync_start=True):
        _mid_done, _scales_done, _output_done = _wv_o_group(
            payload,
            scale,
            wva,
            wv_s,
            wob,
            wo_s,
            mid,
            mid_s,
            residual_view,
            post_mix,
            matrix_view,
            output_view,
            active,
            rows,
        )
    return y
