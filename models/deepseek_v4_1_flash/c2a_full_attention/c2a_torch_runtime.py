# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""在 PyTorch 当前 NPU stream 上提交 A5 Simpler 多任务算子。"""

import json
from dataclasses import dataclass
from itertools import count
from math import prod
from pathlib import Path
from threading import RLock

import torch

_GENERATIONS = count(1)


class LiveGraphError(RuntimeError):
    """A replayable graph still owns the worker's native resources."""


@dataclass
class _Use:
    keys: list
    model: int
    stream: int
    retained: bool = False
    cancelled: bool = False
    model_released: bool = False


class C2ARuntime:
    """运行时拥有 Worker；调用方在销毁所有关联的 ACLGraph 后执行 close。"""

    def __init__(self, artifact_dir: Path, device: torch.device):
        from pypto import _torch_npu
        import torch_npu  # noqa: F401
        from simpler.task_interface import ArgDirection, CallConfig, ChipCallable, TensorArgType
        from simpler.worker import Worker

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index != torch.npu.current_device():
            raise ValueError("需要当前 NPU 的明确设备索引")
        self.native = _torch_npu
        self.context = self.native.borrow_context(self.device.index)
        chip = ChipCallable.from_bytes((Path(artifact_dir) / "c2a_callable.bin").read_bytes())
        access = {
            ArgDirection.IN: TensorArgType.INPUT,
            ArgDirection.OUT: TensorArgType.OUTPUT_EXISTING,
            ArgDirection.INOUT: TensorArgType.INOUT,
        }
        self.directions = [access[chip.sig(i)] for i in range(chip.sig_count)]
        abi = json.loads((Path(artifact_dir) / "c2a_abi.json").read_text())
        self.call_views = [
            (i, getattr(torch, arg["call_dtype"]), arg["call_shape"])
            for i, arg in enumerate(abi["parameters"]) if "call_dtype" in arg
        ]
        self.storage_shapes = [item.get("storage_shape") for item in abi["parameters"]]
        if len(self.directions) != len(self.storage_shapes):
            raise ValueError("PyPTO 程序和参数表长度不符")
        self.sources = {}
        self.pending = {}
        self.worker = Worker(level=2, platform="a5", runtime="host_build_graph", device_id=self.device.index)
        self.config = CallConfig()
        self.config.enable_chip_swimlane = self.config.enable_dump_args = self.config.enable_pmu = 0
        self.config.enable_scope_stats = self.config.enable_dep_gen = False
        self.handle = self.worker.register(chip)
        try:
            self.worker.init(borrowed_context_generation=next(_GENERATIONS))
        except BaseException:
            self.worker.close()
            raise
        self.lock = RLock()

    def _release(self, keys):
        while keys:
            key = keys[-1]
            entry = self.sources[key]
            if entry[2] == 1:
                self.worker.release_buffer(entry[0])
                del self.sources[key]
            else:
                entry[2] -= 1
            keys.pop()

    def _retire(self, ticket, use):
        from simpler.task_interface import RunPreparationRefused

        try:
            ticket.wait()
        except RunPreparationRefused:
            if not (use.cancelled and ticket.safe_to_release):
                raise
        finally:
            # 异步错误也可能已完成底层清理；仅在 Worker 证明安全后归还借用。
            if ticket.safe_to_release:
                self._release(use.keys)
                del self.pending[ticket]

    def _reap(self, wait_eager=False):
        synced = False
        for ticket, use in list(self.pending.items()):
            if use.model:
                native = ticket._native_submission
                if use.retained and not native._model_destroyed():
                    continue
                if not use.model_released:
                    if use.retained and not synced:
                        torch.npu.synchronize(self.device)
                        synced = True
                    use.cancelled = native._release_model_resources() or use.cancelled
                    use.model_released = True
                self._retire(ticket, use)
            elif wait_eager or ticket.safe_to_release or ticket.done:
                self._retire(ticket, use)

    def _capture_anchor(self, model, raw_stream):
        anchor = None
        for ticket, use in self.pending.items():
            if not use.model:
                # Poll warm-up to free its execution slot. Full retirement can synchronize
                # streams, so leave the ticket and its tensor owners for _reap outside capture.
                if not ticket.done:
                    raise RuntimeError("Synchronize eager C2A work before beginning ACLGraph capture")
            elif use.model == model and use.retained and not ticket._native_submission._model_destroyed():
                if use.stream != raw_stream:
                    raise ValueError("同一 ACLGraph 中的 C2A 调用需要使用同一录制流")
                anchor = ticket._native_submission
        return anchor

    def run(self, tensors):
        from simpler.buffer import Buffer
        from simpler.task_interface import TaskArgs, Tensor
        from simpler_setup.torch_interop import torch_dtype_to_datatype

        with self.lock:
            if self.worker is None:
                raise RuntimeError("C2A Worker 已关闭")
            if self.device.index != torch.npu.current_device():
                raise ValueError("当前 NPU 与 C2A Worker 不一致")
            stream = torch.npu.current_stream(self.device)
            raw = self.native.caller_stream(stream.stream_id, self.device.index)
            model = self.native.capture_model(stream.stream_id, self.device.index)
            anchor = self._capture_anchor(model, raw) if model else None
            if not model:
                self._reap()
            if self.call_views:
                tensors = list(tensors)
                for i, dtype, shape in self.call_views:
                    # 仅描述同一片字节的设备调用视图，预打包权重跨步复用。
                    tensors[i] = tensors[i].view(torch.uint8).view(dtype).view(shape)
            args, keys = TaskArgs(), []
            try:
                for tensor, direction, physical in zip(
                    tensors, self.directions, self.storage_shapes, strict=True
                ):
                    if tensor.device != self.device or not tensor.is_contiguous() or not tensor.numel():
                        raise ValueError("C2A 参数需要为同一 NPU 上的非空连续 Tensor")
                    shape = physical or tensor.shape
                    if prod(shape) != tensor.numel():
                        raise ValueError("C2A 参数与编译的存储形状不一致")
                    storage = tensor.untyped_storage()
                    key = (storage.data_ptr(), storage.nbytes())
                    if key not in self.sources:
                        buf = Buffer.wrap(address=key[0], nbytes=key[1], location=self.worker.device_location)
                        self.sources[key] = [buf, storage, 0]
                    entry = self.sources[key]
                    entry[2] += 1
                    keys.append(key)
                    args.add_tensor(
                        Tensor(
                            entry[0],
                            shapes=shape,
                            dtype=torch_dtype_to_datatype(tensor.dtype),
                            byte_offset=tensor.storage_offset() * tensor.element_size(),
                        ),
                        direction,
                    )
                ticket = self.worker.prepare_submission(
                    self.handle, args, self.config, caller_stream=raw, keepalive=(stream, tuple(tensors))
                )
            except BaseException:
                self._release(keys)
                raise
            # 登记模型通知也可失败，先保留票据与借用，之后可在捕获范围外回收。
            use = self.pending[ticket] = _Use(keys, model, raw)
            try:
                if model:
                    ticket._native_submission._register_model_destroy_notice(anchor)
                    use.retained = True
                self.native.enqueue(
                    list(tensors), stream.stream_id, self.device.index, self.context, ticket.native_handle
                )
            except BaseException as error:
                try:
                    use.cancelled = ticket._native_submission.cancel() if model else ticket.cancel()
                except BaseException as cleanup_error:
                    raise error from cleanup_error
                raise

    def finish_eager(self):
        """在进入 ACLGraph 捕获前退役已提交的 eager 调用。"""
        with self.lock:
            self._reap(wait_eager=True)

    def close(self):
        with self.lock:
            if self.worker is None:
                return
            self._reap(wait_eager=True)
            if self.pending:
                raise LiveGraphError("请先 reset 或销毁仍可重放的 ACLGraph")
            self.worker.close()
            self.worker = None
