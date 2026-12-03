# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# ci: no-sim
"""A5 第 2 层 C2A-full 的可选 WV/O 离线权重打包。"""
import torch

NATIVE_WVO_PARAMETERS = {
    "wo_a": ((8, 1024, 4096), "float8_e4m3fn"),
    "wo_a_scale": ((8, 64, 1024), "int16"),
    "wo_b": ((5120, 8192), "float8_e4m3fn"),
    "wo_b_scale": ((128, 5120), "int16"),
}


def prepare_wvo_weights(
    wo_a: torch.Tensor,
    wo_a_scale: torch.Tensor,
    wo_b: torch.Tensor,
    wo_b_scale: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """从原始 C2A ABI 的四个 CPU 张量生成原生融合核的连续存储，可跨调用复用。"""
    prepared = {}
    for name, weight, scales, shape in (
        ("wo_a", wo_a, wo_a_scale, (8, 4096, 1024)),
        ("wo_b", wo_b, wo_b_scale, (8192, 5120)),
    ):
        *batch, k, n = shape
        expected_scales = (*batch, k // 32, n)
        for tensor, expected, dtype, field in (
            (weight, shape, torch.float8_e4m3fn, name),
            (scales, expected_scales, torch.float8_e8m0fnu, name + "_scale"),
        ):
            if tensor.device.type != "cpu" or tensor.dtype != dtype or tuple(tensor.shape) != expected:
                raise ValueError(f"{field} 需要 CPU {dtype} 张量，形状为 {expected}")

        # NZ 的末四维为 [N/32, K/16, 16, 32]；转成融合核连续的 [N, K]。
        blocked = weight.contiguous().view(torch.uint8).reshape(*batch, n // 32, k // 16, 16, 32)
        dst = blocked.movedim(-1, -3).contiguous().reshape(*batch, n, k)
        prepared[name] = dst.view(torch.float8_e4m3fn)

        # MX_B_NN 的最后两个字节正好是相邻的 K 量化组，保持其低、高字节顺序。
        pairs = scales.contiguous().view(torch.uint8).reshape(*batch, n // 16, k // 64, 16, 2)
        words = pairs.view(torch.int16).squeeze(-1)
        prepared[name + "_scale"] = words.transpose(-3, -2).contiguous().reshape(*batch, k // 64, n)
    return prepared
