# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""运行第 2 层完整 C2A full，校验 eager、ACLGraph 连续两步并测量设备 stream 耗时。"""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

import torch
import torch_npu  # noqa: F401

from . import ARGUMENTS, CACHES, OUTPUTS, C2AFullAttention, prepare_wvo_weights
from .c2a_torch_fixture import DYNAMIC_INPUTS, cache_snapshot, load_case, validate


def copy_values(target, source, names):
    for name in names:
        # 通过字节视图保留 NZ、MX 和 FP4 的原始编码；拷贝在计时外完成。
        target[name].view(torch.uint8).copy_(source[name].view(torch.uint8))


def upload_inputs(inputs, device, *, pack_wvo=False):
    if pack_wvo and inputs["wo_a_scale"].dtype != torch.int16:
        weights = prepare_wvo_weights(*(inputs[k] for k in ("wo_a", "wo_a_scale", "wo_b", "wo_b_scale")))
        inputs = inputs | weights
    return {name: value.view(torch.uint8).to(device).view(value.dtype) for name, value in inputs.items()}


def run(artifact, fixture, output, device_id, *, validate_only=False):
    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    first, second = (load_case(fixture, step) for step in (1, 2))
    result = {
        "device": device_id,
        "job": os.environ.get("TASKQUEUE_TASK_ID"),
        "validation": {},
        "device_us": {},
    }
    graph = None
    snapshots = {}

    def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")

    def check(mode, step):
        stream.synchronize()
        actual = {
            name: values[name].view(torch.uint8).cpu().view(first[name].dtype) for name in CACHES + OUTPUTS
        }
        scores = validate(fixture, step, actual, previous=snapshots.get(mode) if step == 2 else None)
        if step == 1 and mode in ("eager", "replay"):
            snapshots[mode] = cache_snapshot(fixture, 1, actual)
        result["validation"][f"{mode}_{step}"] = scores
        save()
        errors = [key for key, item in scores.items() if not item["passed"]]
        if errors:
            raise ValueError(f"{mode} 第 {step} 步与 CPU 参考有差异：{errors}，详见 {output}")
        print(f"{mode} 第 {step} 步数值校验通过", flush=True)

    def reset():
        copy_values(values, first, (*CACHES, *OUTPUTS, *DYNAMIC_INPUTS))
        stream.synchronize()

    with torch.npu.stream(stream), C2AFullAttention(artifact, device) as op:
        values = upload_inputs(first, device, pack_wvo=op.wv_o_layout == "deepinfer_packed")
        ordered = tuple(values[name] for name in ARGUMENTS)
        stream.synchronize()
        op(**values)
        check("eager", 1)
        copy_values(values, second, DYNAMIC_INPUTS)
        op(**values)
        check("eager", 2)
        reset()
        op.prepare_capture()
        try:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                op(**values)
            graph.replay()
            check("replay", 1)
            copy_values(values, second, DYNAMIC_INPUTS)
            graph.replay()
            check("replay", 2)
        finally:
            if graph is not None:
                graph.reset()
        graph = None
        if validate_only:
            return

        try:
            for seg in ("A1", "B1", "B2", "A2"):
                if seg == "B1":
                    reset()
                    op.prepare_capture()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        op(**values)
                elif seg == "A2":
                    graph.reset()
                    graph = None
                # A 直接提交相同的模型程序，B 重放包含 PyTorch 算子的图。
                launch = graph.replay if graph is not None else lambda: op._runtime.run(ordered)
                reset()
                launch()
                stream.synchronize()
                readings = []
                for _ in range(5):
                    reset()
                    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                    start.record(stream)
                    launch()
                    end.record(stream)
                    end.synchronize()
                    readings.append(start.elapsed_time(end) * 1000)
                check(seg, 1)
                result["device_us"][seg] = readings
                save()
                print(f"{seg} {mean(readings):.2f} µs", flush=True)
        finally:
            if graph is not None:
                graph.reset()
    a, b = (mean(result["device_us"][s + "1"] + result["device_us"][s + "2"]) for s in ("A", "B"))
    result["means_us"] = {"direct": a, "replay": b}
    result["change_pct"] = 100 * (b / a - 1)
    save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int)
    parser.add_argument("--validate-only", action="store_true", help="只做两步 eager 和两步重放校验")
    args = parser.parse_args()
    allocated = os.environ.get("TASK_DEVICE")
    if allocated is not None and (
        not allocated.isdecimal() or args.device is not None and args.device != int(allocated)
    ):
        parser.error("本用例需要一张队列分配的 NPU")
    if allocated is None and args.device is None:
        parser.error("需要 TASK_DEVICE 或显式 --device")
    run(
        args.artifact,
        args.fixture,
        args.output,
        int(allocated) if allocated is not None else args.device,
        validate_only=args.validate_only,
    )
