# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run two decode steps through the installed wheel and check them against a CPU fixture."""

import argparse
import os
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from c2a_full_attention import ARGUMENTS, CACHES, OUTPUTS

# The CPU reference lives in the source tree alongside the operator.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from c2a_torch_fixture import DYNAMIC_INPUTS, cache_snapshot, load_case, validate


def run(fixture, device_id, replay):
    device = torch.device("npu", device_id)
    torch.npu.set_device(device)
    stream = torch.npu.Stream(device=device)
    first = load_case(fixture, 1)
    with torch.inference_mode(), torch.npu.stream(stream):
        # Byte transfers preserve the packed FP4/MX/NZ representations.
        args = {
            name: first[name].view(torch.uint8).to(device).view(first[name].dtype)
            for name in ARGUMENTS
        }

        def launch():
            torch.ops.pypto.dsv41_c2a_full_attention(**args)

        graph = None
        previous = None
        try:
            if replay:
                launch()
                # Restore fixture state after warm-up writes to caches and outputs.
                for name in (*CACHES, *OUTPUTS):
                    args[name].view(torch.uint8).copy_(first[name].view(torch.uint8))
                stream.synchronize()
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    launch()
            for step in (1, 2):
                if step == 2:
                    second = load_case(fixture, step)
                    for name in DYNAMIC_INPUTS:
                        args[name].view(torch.uint8).copy_(second[name].view(torch.uint8))
                if replay:
                    graph.replay()
                else:
                    launch()
                stream.synchronize()
                actual = {
                    name: args[name].view(torch.uint8).cpu().view(first[name].dtype)
                    for name in (*CACHES, *OUTPUTS)
                }
                scores = validate(fixture, step, actual, previous=previous)
                failed = [name for name, score in scores.items() if not score["passed"]]
                if failed:
                    raise RuntimeError(f"step {step} failed reference checks for {failed}")
                print(f"step {step}: passed {len(scores)} output and cache checks")
                if step == 1:
                    previous = cache_snapshot(fixture, step, actual)
        finally:
            if graph is not None:
                graph.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--device", type=int, help="single NPU index (defaults to TASK_DEVICE)")
    parser.add_argument("--replay", action="store_true", help="capture once and replay both steps")
    options = parser.parse_args()
    allocated = os.environ.get("TASK_DEVICE")
    if allocated is not None:
        if not allocated.isdecimal() or options.device not in (None, int(allocated)):
            parser.error("use the single NPU allocated in TASK_DEVICE")
        options.device = int(allocated)
    if options.device is None:
        parser.error("provide --device or run with TASK_DEVICE")
    run(options.fixture, options.device, options.replay)
