# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A5 第 2 层 C2A full 的 PyTorch out 算子。参数顺序遵循编译产物的设备 ABI。"""

import atexit
import itertools
import json
import os
from pathlib import Path
from threading import Lock, RLock

import torch

from .c2a_wvo_weights import prepare_wvo_weights as prepare_wvo_weights

ARGUMENTS = tuple(
    """
    prev_sublayer prev_residual prev_post_mix prev_residual_mix pre_mix
    hc_attn_fn hc_attn_scale hc_attn_base attn_norm_weight
    wq_a wq_a_scale q_norm_weight wq_b wq_b_scale wkv wkv_scale kv_norm_weight
    attn_sink wo_a wo_a_scale wo_b wo_b_scale rope_cos rope_sin window_slots window_indices
    window_cache compressed_cache token_to_req_indices compressed_lens index_cache
    index_block_table position_ids compressed_rope_cos compressed_rope_sin compressor_wkv compressor_wgate
    query_start_loc state_block_table state_cache compressor_norm_weight compressed_slots
    index_wk index_norm_weight index_wq_b index_wq_b_scale index_weights_proj topk_indices
    hc_ffn_fn hc_ffn_scale hc_ffn_base ffn_norm_weight
    attention_hidden ffn_input x_mixed next_pre_mix post_mix residual_mix
""".split()
)
CACHES = ("window_cache", "compressed_cache", "index_cache", "state_cache")
OUTPUTS = (
    "topk_indices",
    "attention_hidden",
    "ffn_input",
    "x_mixed",
    "next_pre_mix",
    "post_mix",
    "residual_mix",
)
_WRITABLE = CACHES + OUTPUTS
_HANDLES = itertools.count(1)
_REGISTRY = {}
_LOCK = RLock()
_DEFAULT_PLANS = {}
_DEFAULT_LOCK = Lock()
_LIB = torch.library.Library("pypto", "FRAGMENT")


def _schema():
    args = ["int plan=0", "*"]
    for name in ARGUMENTS:
        tag = f"({chr(97 + _WRITABLE.index(name))}!)" if name in _WRITABLE else ""
        args.append(f"Tensor{tag} {name}")
    return "dsv41_c2a_full_attention(" + ", ".join(args) + ") -> ()"


def _open_default_plan(device):
    from .c2a_torch_runtime import LiveGraphError
    from pypto import _torch_npu
    from pypto.runtime.kernel.owner import _OwnerThread

    # Simpler requires init and close on the same thread, including at process exit.
    artifact = Path(__file__).resolve().parent / "a5"
    if not artifact.is_dir():
        # A source checkout may precede the installed wheel on PYTHONPATH.
        from importlib.metadata import PackageNotFoundError, distribution

        try:
            artifact = distribution("dsv41_c2a_full_attention").locate_file("c2a_full_attention/a5")
        except PackageNotFoundError as exc:
            raise RuntimeError("Install the C2A wheel or use C2AFullAttention(artifact_dir, device)") from exc
    context = _torch_npu.borrow_context(device.index)
    owner = _OwnerThread()

    def initialize():
        with torch.npu.device(device):
            _torch_npu.bind_context(context)
            return C2AFullAttention(artifact, device)

    try:
        plan = owner.call(initialize)
    except BaseException:
        owner.stop()
        raise

    def finalize():
        with torch.npu.device(device):
            _torch_npu.bind_context(context)
            plan.close()

    def shutdown(pid):
        if os.getpid() != pid:
            _torch_npu.retain_until_exit(plan)
            return
        try:
            owner.call(finalize)
        except LiveGraphError:
            # The framework may still replay a graph owned by another exit hook.
            _torch_npu.retain_until_exit(plan)
        except BaseException:
            _torch_npu.retain_until_exit(plan)
            raise
        finally:
            owner.stop()

    atexit.register(shutdown, os.getpid())
    return plan


def _launch(plan=0, **inputs):
    tensors = tuple(inputs[name] for name in ARGUMENTS)
    if plan:
        with _LOCK:
            prepared = _REGISTRY.get(plan)
        if prepared is None:
            raise RuntimeError("C2A 运行实例已关闭或未在本进程准备")
        prepared._run(tensors)
        return

    device = tensors[0].device
    with torch.npu.device(device):
        with _DEFAULT_LOCK:
            prepared = _DEFAULT_PLANS.get(device)
            if prepared is None:
                if torch.npu.is_current_stream_capturing():
                    raise RuntimeError("Run one eager C2A call on this NPU before ACLGraph capture")
                prepared = _open_default_plan(device)
                _DEFAULT_PLANS[device] = prepared
        prepared._run(tensors)


_LIB.define(_schema())
_LIB.impl("dsv41_c2a_full_attention", _launch, "PrivateUse1")
_LIB.impl("dsv41_c2a_full_attention", lambda plan=0, **inputs: None, "Meta")


class C2AFullAttention:
    """持有一个设备上的已编译程序。同一个实例供 eager 与 ACLGraph capture 调用。"""

    def __init__(self, artifact_dir, device):
        import torch_npu  # noqa: F401
        from .c2a_torch_runtime import C2ARuntime

        self.device = torch.device(device)
        if self.device.type != "npu" or self.device.index != torch.npu.current_device():
            raise ValueError("请传入当前 NPU 设备及其编号")
        root = Path(artifact_dir).resolve()
        metadata = json.loads((root / "c2a_abi.json").read_text())
        self.params = metadata["parameters"]
        self.wv_o_layout = metadata.get("wv_o_layout", "pypto")
        if self.wv_o_layout not in ("pypto", "deepinfer_packed"):
            raise ValueError(f"未知的 WV/O 权重布局 {self.wv_o_layout}")
        if self.wv_o_layout == "deepinfer_packed":
            if metadata.get("required_clusters", 32) != 32:
                raise ValueError("deepinfer_packed 产物须声明需要 32 个 AIC 簇")
            properties = torch.npu.get_device_properties(self.device.index)
            if (properties.cube_core_num, properties.vector_core_num) != (32, 64):
                raise ValueError(
                    f"deepinfer_packed 需要 32 个 AIC 和 64 个 AIV，当前设备有 "
                    f"{properties.cube_core_num} 个 AIC、{properties.vector_core_num} 个 AIV"
                )
        self.fixed_dimensions = metadata.get("fixed_dimensions", {})
        if tuple(p["name"] for p in self.params) != ARGUMENTS:
            raise ValueError("编译产物与第 2 层 C2A full 算子签名不匹配")
        if {p["name"] for p in self.params if p["direction"] != "In"} != set(_WRITABLE):
            raise ValueError("PyTorch 的原地写入声明与编译产物不匹配")
        self._lock = RLock()
        self._runtime = C2ARuntime(root, self.device)
        self.handle = next(_HANDLES)
        with _LOCK:
            _REGISTRY[self.handle] = self

    def _run(self, tensors):
        with self._lock:
            if self._runtime is None:
                raise RuntimeError("C2A 运行实例已关闭")
            dims = self.fixed_dimensions.copy()
            spans = []
            for name, param, value in zip(ARGUMENTS, self.params, tensors, strict=True):
                shape = param["shape"]
                dtype = getattr(torch, param["dtype"])
                if value.device != self.device or value.dtype != dtype or not value.is_contiguous():
                    raise ValueError(
                        f"{name} 需要当前 NPU 上连续的 {dtype}，得到 {value.device}/{value.dtype}"
                    )
                if len(shape) != value.ndim or any(
                    (dims.setdefault(m, n) if isinstance(m, str) else m) != n
                    for m, n in zip(shape, value.shape)
                ):
                    raise ValueError(f"{name} 形状 {tuple(value.shape)} 与编译签名 {shape} 不匹配")
                if value.numel() == 0:
                    raise ValueError(f"{name} 的存储容量必须为正")
                start = value.data_ptr()
                spans.append((start, start + value.numel() * value.element_size(), name))
            args = dict(zip(ARGUMENTS, tensors, strict=True))
            batches = args["index_block_table"].shape[0]
            if (
                args["query_start_loc"].numel() != batches + 1
                or args["state_block_table"].shape[0] != batches
            ):
                raise ValueError("请求页表与 query_start_loc 的 batch 容量不匹配")
            for start, end, name in spans:
                if name in _WRITABLE and any(
                    other != name and start < y and x < end for x, y, other in spans
                ):
                    raise ValueError(f"可写张量 {name} 与其他参数的地址区间重叠")
            self._runtime.run(tuple(tensors))

    def __call__(self, **tensors):
        """所有页表、位置、缓存、Top512 和输出缓冲由调用方传入。"""
        torch.ops.pypto.dsv41_c2a_full_attention(self.handle, **tensors)

    def prepare_capture(self):
        """在进入 torch.npu.graph 之前回收此前 eager 调用持有的执行槽。"""
        with self._lock:
            if self._runtime is None:
                raise RuntimeError("C2A 运行实例已关闭")
            self._runtime.finish_eager()

    def close(self):
        """使用完毕且外部图已释放后，回收当前实例的运行资源。"""
        with self._lock:
            if self._runtime is not None:
                self._runtime.close()
                self._runtime = None
                with _LOCK:
                    _REGISTRY.pop(self.handle, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()
