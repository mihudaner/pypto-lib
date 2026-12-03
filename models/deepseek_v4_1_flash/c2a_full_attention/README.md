# A5 上的独立 PyTorch C2A full attention 算子

`torch.ops.pypto.dsv41_c2a_full_attention` 运行 DeepSeek V4.1 Flash 第 2 层（从 0 编号）的单卡 decode。一次 PyTorch 调用提交一个多任务 PyPTO 程序，由 Simpler A5 HBG 执行。框架入口和模型计算分别见 [PyTorch 算子](__init__.py) 和 [PyPTO 编排](c2a_torch_program.py)。

## 输入、输出与持久状态

入口从上一段 MoE 合并完的 BF16 `prev_sublayer[T,5120]`、原 FP32 四路 residual、post mix 和 residual mix 开始。上一段生成的 `pre_mix` 也由调用方传入。程序执行上一段的 `hc_post`、完整 `decode_c2a_full`（压缩比 2、滑窗 128、物理 Top‑512），然后执行下一段 MoE 的 `hc_pre_moe` 和 FFN 侧 Sinkhorn。专家计算、gate 与跨卡通信在调用方一侧。

- 调用方预分配 `attention_hidden[T,4,5120]`、`ffn_input[T,5120]`、`x_mixed[T,5120]`、`next_pre_mix[T,4]`、`post_mix[T,4]` 和 `residual_mix[T,4,4]`。其中 `ffn_input` 是下一段 gate 可直接消费的 BF16 归一化输入，`x_mixed` 是归一化前的 BF16 合并结果。算子同时写入供 reuse 层使用的 `int32 topk_indices[T,512]`。
- 滑窗 FP8 KV、压缩 FP4 KV、Indexer K 和 scale、Compressor state 五个缓冲由调用方持有，原地更新。外部传入页表、两组 RoPE、`window_slots`、`window_indices`、`compressed_slots`、压缩长度、位置、token 到请求的映射及 `query_start_loc`。物理槽须属于对应请求且在页池内。每次调用的打分调度信息由模型依据这些输入计算。
- 全部 59 个 Tensor 的名、顺序、dtype、逻辑维度和需要的物理存储形状由编译产物 `c2a_abi.json` 给出。使用 PyPTO-lib 的 NZ 权重与 MX scale 打包函数，在连续的 NPU Tensor 内传递打包字节。四个 BF16 NZ 权重在提交时按编译器导出的物理形状解释。可写参数须拥有彼此独立、与输入不重叠的存储。
- T 是本图的 token 容量。每个请求有 1～6 个有效 token，按请求紧凑排列。有效行的末尾取 `query_start_loc[-1]`；图内使用同址更新的设备 Tensor。尾部 padding 的两类写槽和窗口索引取 −1，压缩有效长度为 0，位置取 −1。业务输出按有效行消费。完整构造见[两步输入与 CPU 参考](c2a_torch_fixture.py)。

## 从仓库根目录复现

编译环境需要 PyPTO、PTOAS 和相配的 Simpler A5 SDK。运行环境需要匹配的 `torch`、`torch_npu`、Simpler 及 PyPTO 的原生 `pypto._torch_npu` 模块，构建该可选模块使用 `PYPTO_BUILD_TORCH_NPU=ON`。此处直接把编译的 callable 提交给借用 PyTorch 设备上下文的 Simpler Worker。两侧可用各自 ABI 匹配的 Python 解释器。

实测编译端为 PyPTO `91a15d499`、PTOAS 0.79；运行端为 CANN Toolkit 9.3.0、Torch 2.9.0、torch_npu 2.9.0.post9。使用了 PyPTO `97672fd27` 的原生 Torch 适配器、Simpler `6029dcf98` 的 Worker 接口和 `6fe66a7cd` 的 A5 HBG 运行库。编译端和运行端需使用兼容的 ChipCallable ABI。

激活编译环境后执行以下命令，产物与测试输入均写入所选的数据目录。

```bash
export C2A_MODEL="$(git rev-parse --show-toplevel)/models/deepseek_v4_1_flash"
export C2A_RUN="$(pwd)/build_output/c2a_full_torch"
export PYTHONPATH="$C2A_MODEL:$(git rev-parse --show-toplevel)${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$C2A_RUN"
python -m c2a_full_attention.c2a_torch_program --output-dir "$C2A_RUN/artifact"
python -m c2a_full_attention.c2a_torch_fixture "$C2A_RUN/b16" --batch 16 --history 262144
```

切换到运行环境。在已分配的单卡任务内运行下面的完整示例，设备由 `TASK_DEVICE` 提供。驱动负责加载权重、创建输入与输出、连续运行两步、验证整个缓存和收集 A/B/B/A 计时。指定 `--validate-only` 可单做功能验证。不同 B 可以复用已编译的程序，每次图捕获使用固定的 Tensor 地址和容量。

```bash
python -m c2a_full_attention.run_c2a_full_attention \
    --artifact "$C2A_RUN/artifact" --fixture "$C2A_RUN/b16" --output "$C2A_RUN/b16-result.json"
```

下面是在 PyTorch 进程中调用的最小例子；同一组设备缓冲可跨步保留。该示例使用上述命令生成的数据。

```python
import os
from pathlib import Path

import torch
import torch_npu

from c2a_full_attention import C2AFullAttention
from c2a_full_attention.c2a_torch_fixture import DYNAMIC_INPUTS, load_case

root = Path(os.environ["C2A_RUN"])
device = torch.device("npu", int(os.environ["TASK_DEVICE"]))
torch.npu.set_device(device)
stream = torch.npu.Stream(device=device)
step1 = load_case(root / "b16", 1)
step2 = load_case(root / "b16", 2)
with torch.npu.stream(stream), C2AFullAttention(root / "artifact", device) as op:
    args = {k: t.view(torch.uint8).to(device).view(t.dtype) for k, t in step1.items()}
    op.prepare_capture()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph, stream=stream):
            op(**args)
        graph.replay()
        for name in DYNAMIC_INPUTS:
            args[name].view(torch.uint8).copy_(step2[name].view(torch.uint8))
        graph.replay()
        stream.synchronize()
        active = int(step2["query_start_loc"][-1])  # 调用方已有的 CPU 元数据
        print(args["ffn_input"][:active].shape)
    finally:
        graph.reset()
```

`op(**args)` 在普通 stream 上是异步 eager 调用。若之前运行过 eager，进入 capture 前调用 `op.prepare_capture()`，以退役 Simpler 持有的提交票据。图可重放期间保留算子实例和缓冲；先销毁图，再关闭实例。[完整验证与计时程序](run_c2a_full_attention.py)

## A5 实测

2026-12-03，使用相同的已编译程序，分别在五个 B 下验证每请求 262,144 个历史 token。第一步全部请求为 6 行，第二步按请求循环取 1～6 行。两步之间保留完整的缓存和状态；在同一图、同一缓冲地址上更新输入后重放。

| B | 队列分配的设备 | 第一步 / 第二步有效行 | Eager 与 ACLGraph 重放 |
|---:|---:|---:|---|
| 8 | 1 | 48 / 24 | 均通过 |
| 16 | 3 | 96 / 52 | 均通过 |
| 32 | 3 | 192 / 108 | 均通过 |
| 48 | 1 | 288 / 168 | 均通过 |
| 64 | 2 | 384 / 220 | 均通过 |

逐步对照模型 CPU 数学参考，覆盖六个输出、物理 Top‑512 集合、五组持久缓冲及未写区域。测试使用确定性构造的权重与随机分页数据，每请求在完整压缩历史中分散放置 512 个高分键，使选择边界可独立验证。数据分布及结果针对这个子图，未使用模型 checkpoint。

B=16、T=96 的两组计时各在一次单卡分配内完成，A 为直接向 Simpler 提交同一 PyPTO 模型程序，B 为重放包含该 PyTorch 算子的 ACLGraph。A1、B1、B2、A2 各 5 次，均值分别取 A 与 B 的 10 次读数。输入与状态恢复、正确性回读、预热和图捕获均在正式计时外。

| 设备计时口径（µs） | 卡 | A1 | B1 | B2 | A2 | A 均值 | B 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CANN profiler 常驻 AIC/AIV 调度核起止 | 2 | 656.12 | 562.15 | 561.78 | 773.53 | 714.83 | 561.97 |
| PyTorch 当前 stream 两个 Event 的间隔 | 3 | 8392.15 | 1531.72 | 1573.07 | 8063.98 | 8228.07 | 1552.40 |

硬件区间对应 `aicore_kernel_0 / KERNEL_MIX_AIC`，含 Simpler 核内调度与等待；A2 有一次 1308.91 µs 的长尾，计入均值。stream Event 区间还包含主机提交期间的设备空闲和运行时的其他工作。这两组使用同一套核内代码，差值对应执行方式。计时任务分别为 `task_20261203_100201_203078121647` 与 `task_20261203_100255_208421820495`。重新采集硬件四段并从 trace 复算可运行下列命令。[硬件事件筛选与计时](c2a_torch_profile.py)

```bash
python -m c2a_full_attention.c2a_torch_profile \
    --artifact "$C2A_RUN/artifact" --fixture "$C2A_RUN/b16" --trace-dir "$C2A_RUN/profile"
python "$C2A_MODEL/c2a_full_attention/c2a_torch_profile.py" --trace-dir "$C2A_RUN/profile" --read-only
```
