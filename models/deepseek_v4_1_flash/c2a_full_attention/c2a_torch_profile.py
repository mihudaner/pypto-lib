# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""测量两个 PyPTO 版本的首末 in-core 区间，或复现历史 CANN 调度核口径。"""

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
    from . import ARGUMENTS, CACHES, OUTPUTS, C2AFullAttention
    from .c2a_torch_fixture import DYNAMIC_INPUTS, load_case, validate
    from .run_c2a_full_attention import copy_values, upload_inputs

    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    first = load_case(fixture, 1)
    directory.mkdir(exist_ok=True, parents=True)
    graph = None
    with torch.npu.stream(stream), C2AFullAttention(artifact, device) as op:
        values = upload_inputs(first, device, pack_wvo=op.wv_o_layout == "deepinfer_packed")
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


def capture_incore(baseline, candidate, fixture, directory, device_id):
    import torch
    import torch_npu  # noqa: F401
    from . import CACHES, OUTPUTS, C2AFullAttention
    from .c2a_torch_fixture import DYNAMIC_INPUTS, cache_snapshot, load_case, validate
    from .run_c2a_full_attention import copy_values, upload_inputs

    device = torch.device(f"npu:{device_id}")
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    first, second = (load_case(fixture, step) for step in (1, 2))
    with torch.inference_mode(), torch.npu.stream(stream):
        ordinary = upload_inputs(first, device)
        packed = None
        for segment in SEGMENTS:
            artifact = baseline if segment.startswith("A") else candidate
            with C2AFullAttention(artifact, device) as op:
                values = ordinary
                if op.wv_o_layout == "deepinfer_packed" and first["wo_a_scale"].dtype != torch.int16:
                    if packed is None:
                        weights = {k: first[k] for k in ("wo_a", "wo_a_scale", "wo_b", "wo_b_scale")}
                        packed = ordinary | upload_inputs(weights, device, pack_wvo=True)
                    values = packed
                for i in range(6):
                    copy_values(values, first, (*CACHES, *OUTPUTS, *DYNAMIC_INPUTS))
                    stream.synchronize()
                    dest = directory / segment / ("warmup" if i == 0 else str(i))
                    dest.mkdir(parents=True, exist_ok=False)
                    op._runtime.config.enable_chip_swimlane = 2
                    op._runtime.config.output_prefix = str(dest)
                    op(**values)
                    stream.synchronize()
                    op._runtime.finish_eager()
                op._runtime.config.enable_chip_swimlane = 0
                previous = None
                for step in (1, 2):
                    if step == 2:
                        copy_values(values, second, DYNAMIC_INPUTS)
                        op(**values)
                        stream.synchronize()
                    actual = {n: values[n].view(torch.uint8).cpu().view(first[n].dtype) for n in (*CACHES, *OUTPUTS)}
                    checks = validate(fixture, step, actual, previous=previous)
                    (directory / segment / f"check_step{step}.json").write_text(json.dumps(checks, indent=2))
                    if any(not item["passed"] for item in checks.values()):
                        raise ValueError(f"{segment} 第 {step} 步数值校验失败")
                    if step == 1:
                        previous = cache_snapshot(fixture, step, actual)


def report_incore(directory):
    samples = {}
    for segment in SEGMENTS:
        samples[segment] = []
        for i in range(1, 6):
            path = directory / segment / str(i) / "chip_swimlane_records.json"
            data = json.loads(path.read_text())
            rows = data["aicore_tasks"]
            hz = data["metadata"]["clock_freq_hz"]
            if hz <= 0 or len({r[6] for r in rows}) != 1 or any(not 0 < r[3] <= r[4] for r in rows):
                raise ValueError(f"{path} 缺少单次执行的有效 AICore 记录")
            ticks = max(r[4] for r in rows) - min(r[3] for r in rows)
            samples[segment].append(ticks * 1e6 / hz)
    a, b = (mean(samples[side + "1"] + samples[side + "2"]) for side in ("A", "B"))
    return dict(metric="first_incore_start_to_last_incore_end", raw_us=samples,
                segment_mean_us={k: mean(v) for k, v in samples.items()}, baseline_mean_us=a,
                candidate_mean_us=b, delta_percent=100 * (b / a - 1))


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
    parser.add_argument("--baseline-artifact", type=Path, help="与 --artifact 同卡对照，以 L2 首末 in-core 任务计时")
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
        meta = dict(device=int(allocation), job=os.environ.get("TASKQUEUE_TASK_ID"))
        if args.baseline_artifact:
            baseline = args.baseline_artifact.resolve()
            meta.update(baseline=str(baseline), candidate=str(args.artifact),
                        history_tokens_per_request=json.loads((args.fixture / "manifest.json").read_text())["history"])
            capture_incore(baseline, args.artifact, args.fixture, args.trace_dir, int(allocation))
        else:
            os.chdir(args.trace_dir)
            capture(args.artifact, args.fixture, args.trace_dir, int(allocation))
        (args.trace_dir / "allocation.json").write_text(json.dumps(meta))
    if (args.trace_dir / "A1" / "1" / "chip_swimlane_records.json").is_file():
        result = report_incore(args.trace_dir)
    else:
        result = report(args.trace_dir)
    if (args.trace_dir / "allocation.json").exists():
        result.update(json.loads((args.trace_dir / "allocation.json").read_text()))
    print(json.dumps(result, indent=2))
