# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""从 CANN profiler 的设备任务测量 A5 常驻 AIC/AIV 调度核的起止区间。"""

import argparse
import json
import os
from decimal import Decimal
from pathlib import Path
from statistics import mean

SEGMENTS = ("A1", "B1", "B2", "A2")
EAGER_MODEL = 2**32 - 1


def capture(artifact, fixture, directory, device_id):
    import torch
    import torch_npu  # noqa: F401
    from torch_npu.profiler import ProfilerActivity, profile
    from c2a_full_attention import ARGUMENTS, CACHES, OUTPUTS, C2AFullAttention
    from c2a_torch_fixture import DYNAMIC_INPUTS, load_case, validate
    from run_c2a_full_attention import copy_values

    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    first = load_case(fixture, 1)
    directory.mkdir(exist_ok=True, parents=True)
    graph = None
    with torch.npu.stream(stream), C2AFullAttention(artifact, device) as op:
        values = {n: first[n].view(torch.uint8).to(device).view(first[n].dtype) for n in ARGUMENTS}
        ordered = tuple(values[n] for n in ARGUMENTS)

        def reset():
            copy_values(values, first, (*CACHES, *OUTPUTS, *DYNAMIC_INPUTS))
            stream.synchronize()

        try:
            for segment in SEGMENTS:
                if segment == "B1":
                    op.prepare_capture()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=stream):
                        op(**values)
                elif segment == "A2":
                    graph.reset()
                    graph = None
                launch = graph.replay if graph is not None else lambda: op._runtime.run(ordered)
                reset()
                launch()
                stream.synchronize()
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
                    for _ in range(5):
                        reset()
                        launch()
                        stream.synchronize()
                prof.export_chrome_trace(str(directory / f"{segment}.json"))
                actual = {
                    n: values[n].view(torch.uint8).cpu().view(first[n].dtype) for n in (*CACHES, *OUTPUTS)
                }
                checks = validate(fixture, 1, actual)
                if any(not c["passed"] for c in checks.values()):
                    raise ValueError(f"{segment} 设备区间采集后的输出不匹配 {checks}")
        finally:
            if graph is not None:
                graph.reset()


def report(directory):
    result = {}
    for segment in SEGMENTS:
        trace = json.loads((directory / f"{segment}.json").read_text(), parse_float=Decimal)
        events = trace if isinstance(trace, list) else trace["traceEvents"]
        events = [event for event in events if event.get("ph") == "X"]

        def select(name, task_type):
            return sorted(
                (e for e in events if e["name"] == name and e["args"].get("Task Type") == task_type),
                key=lambda e: Decimal(e["ts"]),
            )

        kernels = select("aicore_kernel_0", "KERNEL_MIX_AIC")
        markers = select("MODEL_EXECUTE", "MODEL_EXECUTE")
        ends = select("MODEL_WAIT_COMPLETE", "MODEL_WAIT_COMPLETE")
        if len(kernels) != 5:
            raise ValueError(f"{segment} 需要五条 AIC/AIV 运行时主核任务，实际 {len(kernels)}")
        if segment.startswith("B"):
            if len(markers) != 5 or len(ends) != 5:
                raise ValueError(f"{segment} ACLGraph 重放次数不符")
            for start, k, end in zip(markers, kernels, ends, strict=True):
                key = (k["pid"], k["args"]["Model Id"])
                if key[1] == EAGER_MODEL or any(
                    (m["pid"], m["args"]["Model Id"]) != key for m in (start, end)
                ):
                    raise ValueError(f"{segment} 主核不属于该次图执行")
                kernel_end = Decimal(k["ts"]) + Decimal(k["dur"])
                if Decimal(k["ts"]) < Decimal(start["ts"]) or kernel_end > Decimal(end["ts"]) + Decimal(
                    end["dur"]
                ):
                    raise ValueError(f"{segment} 主核区间与图执行不符")
        elif any(k["args"]["Model Id"] != EAGER_MODEL for k in kernels):
            raise ValueError(f"{segment} 包含非 eager 的调度核")
        result[segment] = [float(k["dur"]) for k in kernels]
        if min(result[segment]) <= 0:
            raise ValueError(f"{segment} 缺少有效的设备时钟区间")
    a, b = (mean(result[k + "1"] + result[k + "2"]) for k in ("A", "B"))
    return dict(
        kernel="aicore_kernel_0",
        task_type="KERNEL_MIX_AIC",
        raw_us=result,
        segment_mean_us={k: mean(v) for k, v in result.items()},
        eager_mean_us=a,
        replay_mean_us=b,
        delta_percent=100 * (b / a - 1),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--trace-dir", type=Path, required=True)
    parser.add_argument("--read-only", action="store_true", help="从四份已采集的 trace 复算")
    args = parser.parse_args()
    if not args.read_only:
        allocation = os.environ.get("TASK_DEVICE", "")
        if not allocation.isdecimal() or args.fixture is None or args.artifact is None:
            parser.error("请通过队列申请单卡并设置 --artifact、--fixture")
        args.fixture, args.artifact, args.trace_dir = (
            path.resolve() for path in (args.fixture, args.artifact, args.trace_dir)
        )
        args.trace_dir.mkdir(parents=True, exist_ok=True)
        os.chdir(args.trace_dir)
        capture(args.artifact, args.fixture, args.trace_dir, int(allocation))
        meta = dict(device=int(allocation), job=os.environ.get("TASKQUEUE_TASK_ID"))
        (args.trace_dir / "allocation.json").write_text(json.dumps(meta))
    result = report(args.trace_dir)
    if (args.trace_dir / "allocation.json").exists():
        result.update(json.loads((args.trace_dir / "allocation.json").read_text()))
    print(json.dumps(result, indent=2))
