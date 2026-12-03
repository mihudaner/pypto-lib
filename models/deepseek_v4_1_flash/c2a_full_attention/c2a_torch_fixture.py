# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""构造连续两步的 C2A full 输入，用主线 CPU 算法验证缓存、索引及 mHC 边界。"""

import argparse
import json
import math
import shutil
from pathlib import Path

import torch


CACHE_NAMES = ("window_cache", "compressed_cache", "index_cache", "state_cache")
OUTPUT_NAMES = ("attention_hidden", "ffn_input", "x_mixed", "next_pre_mix", "post_mix", "residual_mix")
DYNAMIC_INPUTS = (
    "prev_sublayer",
    "prev_residual",
    "prev_post_mix",
    "prev_residual_mix",
    "pre_mix",
    "query_start_loc",
    "token_to_req_indices",
    "position_ids",
    "compressed_lens",
    "compressed_slots",
    "window_slots",
    "window_indices",
    "rope_cos",
    "rope_sin",
    "compressed_rope_cos",
    "compressed_rope_sin",
)


def _write(directory, name, tensor):
    value = tensor.detach().contiguous()
    value.view(torch.uint8).numpy().tofile(directory / (name + ".bin"))
    return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}


def _read(directory, name, layout):
    dtype = getattr(torch, layout["dtype"])
    size = math.prod(layout["shape"]) * torch.empty((), dtype=dtype).element_size()
    path = directory / (name + ".bin")
    if path.stat().st_size != size:
        raise ValueError(f"张量 {name} 的字节数与布局不符")
    return (
        torch.from_file(str(path), shared=False, size=size, dtype=torch.uint8)
        .view(dtype)
        .reshape(layout["shape"])
    )


def load_case(directory, step):
    """加载 CPU 端参数初值。连续重放仅替换第二步的 DYNAMIC_INPUTS。"""
    directory = Path(directory)
    spec = json.loads((directory / "manifest.json").read_text())
    return {
        name: _read(directory / (f"step{step}" if name in DYNAMIC_INPUTS else "initial"), name, layout)
        for name, layout in spec["tensors"].items()
    }


def _index_fields(cache):
    """一个索引页先存所有 token 的 FP4 payload，再存所有 token 的 E8M0 scale。"""
    p, r, _, _ = cache.shape
    payload, scales = cache.reshape(p, r * 68).split((r * 64, r * 4), dim=-1)
    return payload.view(p, r, 1, 64), scales.view(p, r, 1, 4)


def _use_native_caches(v):
    from quant import encode_e8m0

    window = v["window_cache"]
    window_scale = window[..., 512:].contiguous().view(torch.bfloat16)
    v["window_cache"] = torch.cat([window[..., :512], encode_e8m0(window_scale)], dim=-1)
    compressed = v["compressed_cache"]
    scale = compressed[..., 256:].contiguous().view(torch.bfloat16).to(torch.float8_e4m3fn)
    v["compressed_cache"] = torch.cat([compressed[..., :256], scale.view(torch.uint8)], dim=-1)
    index = v["index_cache"]
    scales = v.pop("index_cache_scale").view(torch.uint8)
    v["index_cache"] = torch.cat([index.flatten(1), scales.flatten(1)], dim=1).reshape(*index.shape[:-1], 68)
    v["state_cache"] = v["state_cache"].unflatten(-1, (2, 512)).flip((-2,))


def _unpack_native_for_cpu(v):
    from quant import decode_e8m0, pack_quantized_cache

    window = v["window_cache"]
    compressed = v["compressed_cache"]
    payload, scale = _index_fields(v["index_cache"])
    return dict(
        window_cache=pack_quantized_cache(window[..., :512].view(torch.float8_e4m3fn), decode_e8m0(window[..., 512:]).bfloat16()),
        compressed_cache=pack_quantized_cache(
            compressed[..., :256], compressed[..., 256:].contiguous().view(torch.float8_e4m3fn).bfloat16()
        ),
        index_cache=payload.contiguous(),
        index_cache_scale=scale.contiguous().view(torch.float8_e8m0fnu),
        state_cache=v["state_cache"].flip((-2,)).flatten(-2),
    )


def _native_compressed_quantize(value):
    """先按存储的 E4M3 因子反乘归一化，再用 ties-to-even 写 FP4。"""
    from quant import _nearest_fp4_indices, _pack_fp4

    groups = value.float().unflatten(-1, (-1, 16))
    amax = groups.abs().amax(dim=-1)
    scale = (amax * (1 / 6)).clamp(2**-9, 448).to(torch.float8_e4m3fn)
    normalized = (groups * scale.float().reciprocal().unsqueeze(-1)).clamp(-6, 6)
    codes = _nearest_fp4_indices(normalized, round_to_even=True)
    return _pack_fp4(codes.flatten(-2)), scale.bfloat16()


def _inputs(batch, history, seed):
    from decode_c2a_full import build_c2a_specs, l2_decode_c2a_full
    from quant import pack_bf16_nz, pack_fp8_nz, pack_mx_b_scale, pack_quantized_cache
    from quant import unpack_fp8_nz
    from utils import compact_window_table

    t = batch * 6
    g = torch.Generator().manual_seed(seed)
    # 复用模型权重、滑窗和状态的布局；压缩历史按真实页数单独分配。
    specs = build_c2a_specs(
        "full",
        t,
        batch,
        seed=seed,
        start_pos=[128] * batch,
        query_lens=[6] * batch,
        param_names=l2_decode_c2a_full.param_names,
    )
    v = {s.name: s.init_value() for s in specs if s.name != "num_tokens"}
    del v["x_hc"], v["output"]
    # 设置稳定的 Top512 分数边界，避免同分浮动使无关 token 在阈值处互换。
    # 保留随机 Q/KV/输出主投影，固定 WqA 的一个通道和 Index-Q 的读取通道。
    wa = unpack_fp8_nz(v["wq_a"])
    wa[:, 0] = 1
    v["wq_a"] = pack_fp8_nz(wa)
    wb = torch.zeros(1280, 32, 128, dtype=torch.float32)
    wb[0, :, :64] = 1
    v["index_wq_b"] = pack_fp8_nz(wb.flatten(1).to(torch.float8_e4m3fn))
    v["index_wq_b_scale"] = pack_mx_b_scale(torch.full((40, 4096), 127, dtype=torch.uint8)).view(
        torch.float8_e8m0fnu
    )
    w = torch.zeros(5120, 32, dtype=torch.bfloat16)
    w[0, :] = 1
    v["index_weights_proj"] = pack_bf16_nz(w)

    rows = 64
    cols = (history + 12 + 2 * rows - 1) // (2 * rows)
    pages = 1 + batch * cols
    table = (1 + torch.randperm(batch * cols, generator=g)).int().reshape(batch, cols)
    v["index_block_table"] = table
    dictionary = torch.randn(4096, 512, generator=g).bfloat16()
    encoded = pack_quantized_cache(*_native_compressed_quantize(dictionary))
    pool = torch.empty(pages, rows, 1, 320, dtype=torch.uint8)
    for start in range(0, pages, 256):
        block = pool[start : start + 256]
        block.copy_(encoded[torch.randint(len(encoded), block.shape[:-1], generator=g)])
    v["compressed_cache"] = pool
    keys = torch.randint(0, 256, (pages, rows, 1, 64), generator=g, dtype=torch.uint8)
    scales = torch.full((pages, rows, 1, 4), 122, dtype=torch.uint8)
    for request in range(batch):
        # 每个请求在完整历史的压缩位置中随机散布 512 个强键；键位置可直接用页表复核。
        logical = torch.randperm(history // 2, generator=g)[:512]
        physical = table[request, logical // rows].long() * rows + logical % rows
        keys.reshape(-1, 64)[physical] = 0x66
        scales.reshape(-1, 4)[physical] = 132
    v["index_cache"] = keys
    v["index_cache_scale"] = scales.view(torch.float8_e8m0fnu)
    window_table, win_pages = compact_window_table([history] * batch, [12] * batch)
    source = v["window_cache"]
    v["window_cache"] = source[torch.arange(win_pages) % source.shape[0]].clone()
    for name, shape in (("hc_ffn_fn", (24, 4 * 5120)), ("hc_ffn_scale", (3,)), ("hc_ffn_base", (24,))):
        v[name] = torch.randn(shape, generator=g)
    v["hc_ffn_fn"] /= (4 * 5120) ** 0.5
    v["ffn_norm_weight"] = (1 + 0.1 * torch.randn(5120, generator=g)).bfloat16()
    for name, shape, dtype in (
        ("attention_hidden", (t, 4, 5120), torch.float32),
        ("ffn_input", (t, 5120), torch.bfloat16),
        ("x_mixed", (t, 5120), torch.bfloat16),
        ("post_mix", (t, 4), torch.float32),
        ("residual_mix", (t, 4, 4), torch.float32),
    ):
        v[name] = torch.zeros(shape, dtype=dtype)
    _use_native_caches(v)
    return v, window_table


def _step(v, window_table, lengths, prefix, seed):
    from utils import paged_slots, window_metadata
    from rope_tables import precompute_rope_tables

    g = torch.Generator().manual_seed(seed)
    t = len(lengths) * 6
    requests = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths))
    pos = torch.cat([torch.arange(prefix, prefix + length) for length in lengths])
    active = len(pos)

    def pad(a, value):
        return torch.cat((a, a.new_full((t - active, *a.shape[1:]), value)))

    cos, sin = precompute_rope_tables(prefix + 6, compressed_attention=True)
    pair = (pos + 1) % 2 == 0
    win_slots, win_indices, _ = window_metadata(pos, requests, window_table)
    v.update(
        prev_sublayer=(0.8 + 0.45 * torch.randn(t, 5120, generator=g)).bfloat16(),
        prev_residual=0.6 + 0.35 * torch.randn(t, 4, 5120, generator=g),
        prev_post_mix=2 * torch.rand(t, 4, generator=g),
        prev_residual_mix=torch.randn(t, 4, 4, generator=g).softmax(-1),
        pre_mix=torch.randn(t, 4, generator=g).softmax(-1),
        query_start_loc=torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32),
        token_to_req_indices=pad(requests.int(), 0),
        position_ids=pad(pos.int(), -1),
        compressed_lens=pad(((pos + 1) // 2).int(), 0),
        compressed_slots=pad(paged_slots(pos, requests, v["index_block_table"], 64, 2, True), -1),
        window_slots=pad(win_slots, -1),
        window_indices=pad(win_indices, -1),
        rope_cos=pad(cos[pos], 1.0),
        rope_sin=pad(sin[pos], 0.0),
        compressed_rope_cos=pad(cos[(pos - 1).clamp_min(0)].masked_fill(~pair[:, None], 1), 1),
        compressed_rope_sin=pad(sin[(pos - 1).clamp_min(0)].masked_fill(~pair[:, None], 0), 0),
    )


def _reference(v, active):
    from decode_c2a_full import golden_c2a
    from hc import golden_hc_mixes, golden_hc_collapse, golden_hc_head_norm, golden_hc_post

    v["x_hc"] = golden_hc_post(
        v["prev_sublayer"], v["prev_residual"], v["prev_post_mix"], v["prev_residual_mix"]
    )
    v["output"] = torch.empty_like(v["attention_hidden"])
    v["num_tokens"] = active
    native = v["window_cache"].shape[-1] == 528
    if native:
        logical = dict(v, **_unpack_native_for_cpu(v))
        golden_c2a(logical, compressed_quantize=_native_compressed_quantize)
        _use_native_caches(logical)
        v.update(logical)
    else:
        golden_c2a(v)
    v["attention_hidden"] = v.pop("output")
    hidden = v["attention_hidden"]
    pre = v["next_pre_mix"]
    v["x_mixed"] = golden_hc_collapse(hidden, pre).bfloat16()
    v["ffn_input"] = golden_hc_head_norm(hidden, pre, v["ffn_norm_weight"])
    v["next_pre_mix"], v["post_mix"], v["residual_mix"] = golden_hc_mixes(
        hidden,
        v["hc_ffn_fn"],
        v["hc_ffn_scale"],
        v["hc_ffn_base"],
    )


def prepare(directory, batch=16, history=131072, seed=41):
    """生成完整物理页池、两步输入和独立的 CPU 参考；manifest 最后发布。"""
    if batch < 1 or history < 1024 or history % 2:
        raise ValueError("此长历史用例需要正的 batch 和至少 1024 的偶数历史长度")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("initial", "step1", "step2", "gold1", "gold2"):
        (directory / name).mkdir(exist_ok=True)
    v, window_table = _inputs(batch, history, seed)
    lengths = [[6] * batch, [1 + i % 6 for i in range(batch)]]
    layouts = {}
    for i, qlens in enumerate(lengths, start=1):
        _step(v, window_table, qlens, history + (i - 1) * 6, seed + i)
        if i == 1:
            for name, value in v.items():
                if name not in DYNAMIC_INPUTS:
                    layouts[name] = _write(directory / "initial", name, value)
        for name in DYNAMIC_INPUTS:
            layouts[name] = _write(directory / f"step{i}", name, v[name])
        print(f"第 {i} 步 CPU 参考 B={batch} 历史={history} 有效行={sum(qlens)}", flush=True)
        _reference(v, sum(qlens))
        for name in (*OUTPUT_NAMES, *CACHE_NAMES, "topk_indices"):
            _write(directory / f"gold{i}", name, v[name])
    manifest = dict(batch=batch, history=history, seed=seed, lengths=lengths, tensors=layouts)
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def convert_legacy_fixture(source, directory):
    """保留原输入和权重，将历史缓存改为设备页布局，并重新生成连续两步的 CPU 参考。"""
    source, directory = Path(source), Path(directory)
    spec = json.loads((source / "manifest.json").read_text())
    if source.resolve() == directory.resolve() or (directory / "manifest.json").exists():
        raise ValueError("请指定新 fixture 输出目录")
    if "index_cache_scale" not in spec["tensors"]:
        raise ValueError("输入已经使用合并的索引页")
    for name in ("initial", "step1", "step2", "gold1", "gold2"):
        (directory / name).mkdir(parents=True, exist_ok=True)
    v = load_case(source, 1)
    _use_native_caches(v)
    initial = directory / "initial"
    del spec["tensors"]["index_cache_scale"]
    for name in spec["tensors"]:
        if name in DYNAMIC_INPUTS:
            for step in ("step1", "step2"):
                shutil.copyfile(source / step / (name + ".bin"), directory / step / (name + ".bin"))
        elif name in CACHE_NAMES:
            spec["tensors"][name] = _write(initial, name, v[name])
        else:
            shutil.copyfile(source / "initial" / (name + ".bin"), initial / (name + ".bin"))
    for step, lengths in enumerate(spec["lengths"], start=1):
        for name in DYNAMIC_INPUTS:
            v[name] = _read(directory / f"step{step}", name, spec["tensors"][name])
        _reference(v, sum(lengths))
        for name in (*OUTPUT_NAMES, *CACHE_NAMES, "topk_indices"):
            _write(directory / f"gold{step}", name, v[name])
        print(f"第 {step} 步完成，有效行 {sum(lengths)}", flush=True)
    (directory / "manifest.json").write_text(json.dumps(spec, indent=2) + "\n")


def _close(actual, expected, atol, rtol, fraction=0.0, *, per_row=False):
    a = actual.float()
    e = expected.float()
    delta = (a - e).abs()
    bad_finite = ~torch.isfinite(a) | ~torch.isfinite(e)
    bad_error = delta > atol + rtol * e.abs()
    nonfinite = bad_finite.sum().item()
    outside = bad_error.sum().item()
    result = {
        "passed": nonfinite == 0 and outside <= fraction * a.numel(),
        "elements": a.numel(),
        "outside": outside,
        "nonfinite": nonfinite,
        "max_abs": delta.max().item(),
        "atol": atol,
        "rtol": rtol,
        "allowed_fraction": fraction,
    }
    if per_row:
        error_rows = bad_error.flatten(1)
        failed = bad_finite.flatten(1).any(1) | (error_rows.sum(1) > fraction * error_rows.shape[1])
        result["failed_rows"] = failed.nonzero(as_tuple=True)[0].tolist()
        result["passed"] &= not result["failed_rows"]
    return result


def _row_bytes(name, tensor, rows=None):
    if name == "index_cache" and tensor.shape[-1] == 68:
        payload, scales = _index_fields(tensor)
        if rows is not None:
            page, offset = rows // tensor.shape[1], rows % tensor.shape[1]
            return torch.cat([payload[page, offset, 0], scales[page, offset, 0]], dim=-1)
        tensor = torch.cat([payload, scales], dim=-1)
    if name == "state_cache" and tensor.ndim == 4:
        tensor = tensor.flatten(-2)
    raw = tensor.view(torch.uint8).flatten(0, -2)
    return raw if rows is None else raw[rows]


def _check_packed(name, actual, expected, slots):
    a = _row_bytes(name, actual)
    e = _row_bytes(name, expected)
    keep = torch.zeros(a.shape[0], dtype=torch.bool)
    keep[slots] = True
    # 全部未触及页逐字节检查，包括页表未映射的哨兵页。
    unchanged = True
    for begin in range(0, len(keep), 8192):
        sl = slice(begin, begin + 8192)
        inactive = ~keep[sl]
        if not torch.equal(a[sl][inactive], e[sl][inactive]):
            unchanged = False
            break
    a, e = a[slots], e[slots]
    if name == "index_cache_scale":
        payload = _close(a, e, 0.0, 0.0)
        scale = {"passed": True}
    elif name == "window_cache":
        payload = _close(
            a[:, :512].contiguous().view(torch.float8_e4m3fn),
            e[:, :512].contiguous().view(torch.float8_e4m3fn),
            2**-9,
            2**-3,
        )
        scale = _close(a[:, 512:], e[:, 512:], 0, 0)
    else:
        width = 256 if name == "compressed_cache" else 64
        pa, pe = a[:, :width].int(), e[:, :width].int()
        bad_level = 0
        for shift in (0, 4):
            va, ve = (pa >> shift) & 15, (pe >> shift) & 15
            sign_change = ((va ^ ve) & 8) != 0
            if name == "index_cache" or actual.shape[-1] == 288:
                sign_change &= ((va | ve) & 7) != 0
            bad_level += (sign_change | (((va & 7) - (ve & 7)).abs() > 1)).sum().item()
        differences = (pa != pe).sum().item()
        payload = dict(
            passed=bad_level == 0 and differences <= 0.005 * pa.numel(),
            different_bytes=differences,
            total_bytes=pa.numel(),
            invalid_levels=bad_level,
        )
        if actual.shape[-1] in (288, 68):
            scale = _close(a[:, width:], e[:, width:], 0, 0)
        elif name == "compressed_cache":
            scale = _close(
                a[:, width:].contiguous().view(torch.bfloat16),
                e[:, width:].contiguous().view(torch.bfloat16),
                0,
                2**-7,
            )
        else:
            scale = {"passed": True}
    return {
        "passed": unchanged and payload["passed"] and scale["passed"],
        "untouched_exact": unchanged,
        "rows_checked": len(keep),
        "written_rows": len(slots),
        "payload": payload,
        "scales": scale,
    }


def _step_writes(directory, spec, step):
    layouts = spec["tensors"]
    dynamic = directory / f"step{step}"
    win = _read(dynamic, "window_slots", layouts["window_slots"])
    cmp = _read(dynamic, "compressed_slots", layouts["compressed_slots"])
    active = sum(spec["lengths"][step - 1])
    ids = _read(dynamic, "token_to_req_indices", layouts["token_to_req_indices"])[:active].long()
    pos = _read(dynamic, "position_ids", layouts["position_ids"])[:active].long()
    state_table = _read(directory / "initial", "state_block_table", layouts["state_block_table"])
    capacity = layouts["state_cache"]["shape"][1]
    state = state_table[ids, 0].long() * capacity + pos % capacity
    win, cmp = win[win >= 0].unique(), cmp[cmp >= 0].unique()
    writes = dict(window_cache=win, compressed_cache=cmp, index_cache=cmp, state_cache=state.unique())
    if "index_cache_scale" in layouts:
        writes["index_cache_scale"] = cmp
    return writes


def cache_snapshot(directory, step, actual):
    """仅留存本次写入行，供下一步逐字节检查应保留的前一步设备值。"""
    d = Path(directory)
    spec = json.loads((d / "manifest.json").read_text())
    result = {}
    for name, rows in _step_writes(d, spec, step).items():
        data = actual[name].detach()
        result[name] = (rows, _row_bytes(name, data, rows.to(data.device)).cpu().clone())
    return result


def validate(directory, step, actual, previous=None):
    """比较本步有效输出和完整持久缓存。actual 可包含 CPU 或 NPU 回读张量。"""
    d = Path(directory)
    spec = json.loads((d / "manifest.json").read_text())
    if step not in (1, 2):
        raise ValueError("step 必须为 1 或 2")
    layouts = spec["tensors"]
    active = sum(spec["lengths"][step - 1])
    writes = [_step_writes(d, spec, i) for i in range(1, step + 1)]
    touched = {name: torch.cat([w[name] for w in writes]).unique() for name in writes[0]}
    checks = {}
    for name in (*OUTPUT_NAMES, "topk_indices", *touched):
        a = actual[name].detach().cpu()
        gold = _read(d / f"gold{step}", name, layouts[name])
        if a.shape != gold.shape or a.dtype != gold.dtype:
            raise ValueError(
                f"{name} 形状或类型不匹配，得到 {a.shape}/{a.dtype}，需要 {gold.shape}/{gold.dtype}"
            )
        if name == "topk_indices":
            # 物理 Top512 交付给 sparse attention，核内不同扫描次序可得到相同的选择集合。
            equal_rows = (a[:active].sort().values == gold[:active].sort().values).all(-1).sum().item()
            checks[name] = {
                "passed": equal_rows == active,
                "exact_set_rows": equal_rows,
                "active_rows": active,
                "exact_order_rows": int((a[:active] == gold[:active]).all(-1).sum()),
            }
        elif name == "state_cache":
            checks[name] = _close(a, gold, 1e-3, 1e-3, 0.005)
            state_written = torch.zeros(a.shape[0] * a.shape[1], dtype=torch.bool)
            state_written[touched[name]] = True
            # 比较原始字节，+0/-0 的变化也能观测到。
            untouched = torch.equal(
                _row_bytes(name, a)[~state_written],
                _row_bytes(name, gold)[~state_written],
            )
            checks[name]["untouched_exact"] = untouched
            checks[name]["passed"] &= untouched
        elif name in touched:
            slots = touched[name]
            checks[name] = _check_packed(name, a, gold, slots)
        else:
            atol, rtol = (
                (2.5e-5, 0.005) if name in ("next_pre_mix", "post_mix", "residual_mix") else (0.01, 1 / 128)
            )
            checks[name] = _close(a[:active], gold[:active], atol, rtol, 0.005, per_row=True)
        if previous is not None and name in touched:
            rows, before = previous[name]
            retain = ~torch.isin(rows, writes[-1][name])
            equal = torch.equal(_row_bytes(name, a, rows[retain]), before[retain])
            checks[name].update(prior_rows_retained_exact=equal, prior_retained_rows=int(retain.sum()))
            checks[name]["passed"] &= equal
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--history", type=int, default=131072)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--convert-from", type=Path, help="复用旧布局 fixture 的权重、输入和页表")
    args = parser.parse_args()
    torch.set_num_threads(8)
    if args.convert_from:
        convert_legacy_fixture(args.convert_from, args.directory)
    else:
        prepare(args.directory, args.batch, args.history, args.seed)
