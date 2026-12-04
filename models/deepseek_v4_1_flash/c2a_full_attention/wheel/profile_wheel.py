# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare the installed Torch operator with direct submission of its own compiled program on one A5."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401
import c2a_full_attention as c2a

sys.path.append(str(Path(__file__).resolve().parents[1]))
from c2a_torch_fixture import DYNAMIC_INPUTS, load_case, validate
from c2a_torch_profile import SEGMENTS, report_incore


def profile_wheel(fixture, output, device_id, outer_trace):
    program = Path(c2a.__file__).resolve().parent / "a5"
    abi = json.loads((program / "c2a_abi.json").read_text())
    layout = abi.get("wv_o_layout", "pypto")
    first = load_case(fixture, 1)
    if layout == "deepinfer_packed" and first["wo_a_scale"].dtype != torch.int16:
        first.update(c2a.prepare_wvo_weights(*(first[k] for k in ("wo_a", "wo_a_scale", "wo_b", "wo_b_scale"))))
    device = torch.device("npu", device_id)
    torch.npu.set_device(device)
    output.mkdir(parents=True, exist_ok=False)
    stream = torch.npu.Stream(device=device)
    with torch.inference_mode(), torch.npu.stream(stream):
        values = {k: first[k].view(torch.uint8).to(device).view(first[k].dtype) for k in c2a.ARGUMENTS}
        ordered = tuple(values[k] for k in c2a.ARGUMENTS)

        def torch_op():
            torch.ops.pypto.dsv41_c2a_full_attention(**values)

        def reset():
            for name in (*c2a.CACHES, *c2a.OUTPUTS, *DYNAMIC_INPUTS):
                values[name].view(torch.uint8).copy_(first[name].view(torch.uint8))
            stream.synchronize()

        torch_op()
        stream.synchronize()
        runtime = c2a._DEFAULT_PLANS[device]._runtime
        runtime.finish_eager()
        config = runtime.config
        initial = config.enable_chip_swimlane, config.enable_dep_gen, config.output_prefix
        checks, hashes = {}, {}
        try:
            for segment in SEGMENTS:
                for i in range(6):
                    reset()
                    dest = output / segment / (str(i) if i else "warmup")
                    dest.mkdir(parents=True)
                    config.output_prefix = str(dest)
                    config.enable_chip_swimlane = 2
                    if segment.startswith("A"):
                        runtime.run(ordered)
                    else:
                        torch_op()
                    stream.synchronize()
                    runtime.finish_eager()
                actual = {n: values[n].view(torch.uint8).cpu().view(first[n].dtype)
                          for n in (*c2a.CACHES, *c2a.OUTPUTS)}
                checks[segment] = validate(fixture, 1, actual)
                hashes[segment] = {n: hashlib.sha256(t.view(torch.uint8).numpy()).hexdigest()
                                   for n, t in actual.items()}
            deps = output / "dependencies"
            deps.mkdir()
            config.enable_chip_swimlane = 0
            config.enable_dep_gen = True
            config.output_prefix = str(deps)
            reset()
            torch_op()
            stream.synchronize()
            runtime.finish_eager()
        finally:
            config.enable_chip_swimlane, config.enable_dep_gen, config.output_prefix = initial

        result = report_incore(output)
        manifest = json.loads((fixture / "manifest.json").read_text())
        result.update(device=device_id, job=os.getenv("TASKQUEUE_TASK_ID"), batch=manifest["batch"],
                      history=manifest["history"], active=sum(manifest["lengths"][0]), layout=layout,
                      installed_module=c2a.__file__, callable_sha256=hashlib.sha256(
                          (program / "c2a_callable.bin").read_bytes()).hexdigest(),
                      cpu_checks=checks, output_hashes=hashes,
                      all_segments_bitwise_equal=all(h == hashes["A1"] for h in hashes.values()))
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        if outer_trace:
            from torch_npu.profiler import ProfilerActivity, profile

            def trace(label, launch):
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.NPU]) as prof:
                    for _ in range(5):
                        reset()
                        launch()
                        stream.synchronize()
                prof.export_chrome_trace(str(output / (label + ".json")))

            trace("eager", torch_op)
            reset()
            runtime.finish_eager()
            graph = torch.npu.NPUGraph()
            try:
                with torch.npu.graph(graph, stream=stream):
                    torch_op()
                graph.replay()
                stream.synchronize()
                trace("replay", graph.replay)
            finally:
                graph.reset()

    failed = {s: [k for k, v in group.items() if not v["passed"]] for s, group in checks.items()}
    print("A/B segment means (us)", result["segment_mean_us"], "CPU reference failures", failed, flush=True)
    if not result["all_segments_bitwise_equal"] or any(failed.values()):
        raise ValueError(f"Numerical checks failed. See {output / 'result.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path, required=True, help="new output directory")
    parser.add_argument("--outer-trace", action="store_true", help="also record CANN eager and ACLGraph traces")
    args = parser.parse_args()
    device = os.getenv("TASK_DEVICE", "")
    if not device.isdecimal():
        parser.error("run on one allocated NPU with TASK_DEVICE set")
    profile_wheel(args.fixture.resolve(), args.trace_dir.resolve(), int(device), args.outer_trace)
