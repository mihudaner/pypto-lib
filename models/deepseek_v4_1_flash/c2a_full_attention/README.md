# A5 上的独立 PyTorch C2A full attention 算子

`torch.ops.pypto.dsv41_c2a_full_attention` 运行 DeepSeek V4.1 Flash 第 2 层（从 0 编号）的单卡 decode。一次 PyTorch 调用提交一个多任务 PyPTO 程序，由 Simpler A5 HBG 执行。框架入口和模型计算分别见 [PyTorch 算子](__init__.py) 和 [PyPTO 编排](c2a_torch_program.py)。

安装 `dsv41_c2a_full_attention` wheel 并导入仓里的 `c2a_full_attention` 模块后，可直接调用 `torch.ops.pypto.dsv41_c2a_full_attention(**inputs)`。包按设备管理执行实例。下文指定产物目录的 `C2AFullAttention` 示例也使用同一个 Torch 注册。参见[安装与调用说明](wheel/README.md)和[连续两步调用示例](wheel/example_wheel.py)。

## 输入、输出与持久状态

入口从上一段 MoE 合并完的 BF16 `prev_sublayer[T,5120]`、原 FP32 四路 residual、post mix 和 residual mix 开始。上一段生成的 `pre_mix` 也由调用方传入。程序执行上一段的 `hc_post`、完整 `decode_c2a_full`（压缩比 2、滑窗 128、物理 Top‑512），然后执行下一段 MoE 的 `hc_pre_moe` 和 FFN 侧 Sinkhorn。专家计算、gate 与跨卡通信在调用方一侧。

- 调用方预分配 `attention_hidden[T,4,5120]`、`ffn_input[T,5120]`、`x_mixed[T,5120]`、`next_pre_mix[T,4]`、`post_mix[T,4]` 和 `residual_mix[T,4,4]`。其中 `ffn_input` 是下一段 gate 可直接消费的 BF16 归一化输入，`x_mixed` 是归一化前的 BF16 合并结果。算子同时写入供 reuse 层使用的 `int32 topk_indices[T,512]`。
- 滑窗 FP8 KV、压缩 FP4 KV、页内合并的 Indexer K/scale、Compressor state 四个缓冲由调用方持有，原地更新。外部传入页表、两组 RoPE、`window_slots`、`window_indices`、`compressed_slots`、压缩长度、位置、token 到请求的映射及 `query_start_loc`。物理槽须属于对应请求且在页池内。每次调用的打分调度信息由模型依据这些输入计算。
- 全部 58 个 Tensor 的名、顺序、dtype、逻辑维度和需要的物理存储形状由编译产物 `c2a_abi.json` 给出。使用 PyPTO-lib 的 NZ 权重与 MX scale 打包函数，在连续的 NPU Tensor 内传递打包字节。四个 BF16 NZ 权重在提交时按编译器导出的物理形状解释。可写参数须拥有彼此独立、与输入不重叠的存储。
- T 是本图的 token 容量。每个请求有 1～6 个有效 token，按请求紧凑排列。有效行的末尾取 `query_start_loc[-1]`；图内使用同址更新的设备 Tensor。尾部 padding 的两类写槽和窗口索引取 −1，压缩有效长度为 0，位置取 −1。业务输出按有效行消费。完整构造见[两步输入与 CPU 参考](c2a_torch_fixture.py)。

### DeepInfer 缓存布局

| 参数 | 形状 | 物理存储 |
|---|---|---|
| `window_cache` | `[页数,128,1,528]` UINT8 | 每行 512 字节 E4M3 数据，随后 16 字节 UE8M0 scale |
| `compressed_cache` | `[页数,64,1,288]` UINT8 | 每行 256 字节 E2M1 数据，随后 32 字节 E4M3 scale |
| `index_cache` | `[页数,64,1,68]` UINT8 | 每页前 4096 字节存 64 行 E2M1 数据，后 256 字节存对应的 UE8M0 scale |
| `state_cache` | `[页数,8,2,512]` FP32 | 分量 0 存 gate，分量 1 存 KV |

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
python -m c2a_full_attention.c2a_torch_fixture "$C2A_RUN/b16" --batch 16 --history 131072
```

切换到运行环境。在已分配的单卡任务内运行下面的完整示例，设备由 `TASK_DEVICE` 提供。驱动负责加载权重、创建输入与输出、连续运行两步、验证整个缓存和收集 A/B/B/A 计时。指定 `--validate-only` 可单做功能验证。不同 B 可以复用已编译的程序，每次图捕获使用固定的 Tensor 地址和容量。

```bash
python -m c2a_full_attention.run_c2a_full_attention \
    --artifact "$C2A_RUN/artifact" --fixture "$C2A_RUN/b16" --output "$C2A_RUN/b16-result.json"
```

### 可选的 WV/O 权重预打包

A5 单卡 32 个 AIC、64 个 AIV、96 个存储行时，可以在模型加载阶段重排 WV/O 权重，启用融合输出投影。第二个 decode 步仍可在同一容量内使用较少的有效行。其他容量（例如 B8 的 48 行）使用默认产物。

B16、Dspark=5 的预打包入口也使用分批分页打分。每个计算簇的 AIC 算出首块后立即交给 AIV，随后两条 AIV 轮流接收最多三个块，在归约当前批时写回上一批。索引仍使用四个 E8M0 的逐组 scale、按头 BF16 累加和原有的 Top512 并列顺序。

构建可选产物时设置 `DEEPGEMM_ASCEND_ROOT`，指向 DeepGEMM-Ascend 源码根目录，设备头使用经验证的版本 `fd5d22d85e`。默认构建和已编译产物的执行都不需要此环境变量。

```bash
export DEEPGEMM_ASCEND_ROOT=/path/to/DeepGEMM-Ascend
python -m c2a_full_attention.c2a_torch_program \
    --wv-o-layout deepinfer_packed --output-dir "$C2A_RUN/artifact-packed"
python -m c2a_full_attention.run_c2a_full_attention \
    --artifact "$C2A_RUN/artifact-packed" --fixture "$C2A_RUN/b16" \
    --output "$C2A_RUN/packed-result.json" --validate-only
```

在业务进程中，对原始 CPU 权重调用下列函数，再将返回的四个同名张量上传至 NPU，供每个 decode 步复用。转换只移动 FP8 权重和 E8M0 scale 的原始字节。切换 checkpoint 时重新准备这四个张量。其余 54 个参数沿用普通布局。

```python
from c2a_full_attention import prepare_wvo_weights

# step1 是 load_case(fixture, 1) 返回的 CPU 输入。
weights = prepare_wvo_weights(*(step1[k] for k in ("wo_a", "wo_a_scale", "wo_b", "wo_b_scale")))
step1.update(weights)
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

## 128K 首末 in-core 性能对照

B=16、Dspark=5 时有 96 个当前 token。该路径用 96 行分块执行 Q/KV 与输出投影；WV 在处理一块时预取后续权重并复用量化 scale。其它 token 容量沿用原分块。性能以 Simpler L2 的设备时间戳计算，起点是任一 AIC/AIV 上首个业务核开始，终点是所有业务核中的最后一次结束，包含中间的调度间隙。

在同一次单卡分配中执行下面的命令。`C2A_BASELINE` 为优化前、使用相同 58 参数 ABI 的编译产物。提供 `--baseline-artifact` 后，两侧均走 eager。程序在 A1、B1、B2、A2 每段预热一次、测五次，并按 CPU 参考校验连续两步的输出和 KV 状态。

```bash
python -m c2a_full_attention.c2a_torch_profile \
    --baseline-artifact "$C2A_BASELINE" --artifact "$C2A_RUN/artifact" \
    --fixture "$C2A_RUN/b16" --trace-dir "$C2A_RUN/incore-$TASKQUEUE_TASK_ID"
```

实测使用 A5 卡 0、官方第 2 层权重、合成激活和每请求 131072 个历史 token。单位为 µs。

| A1 基线 | B1 优化 | B2 优化 | A2 基线 | 基线均值 | 优化均值 |
|---:|---:|---:|---:|---:|---:|
| 345.45 | 302.27 | 295.85 | 345.86 | 345.65 | **299.06** |

10 次优化读数范围为 292.70–304.49 µs。B16 主路径及 B8 的原分块路径均通过连续两步 eager 校验。

### 完整子图在 128K 下的 DeepInfer 对照

96 行路径先准备索引查询，并保留前端原有的 FP32 乘加次序。在 A5 的 32 个计算簇上，WV、O 和 HC post 共用一个 MIX 任务；它提前搬运 O 权重，两次投影间保留 BF16 和 MXFP8 舍入。FFN 侧的 HC 投影、归一化和 Sinkhorn 使用后续的一个 MIX。其他 token 容量沿用通用入口。以此前的 96 行分块版本为 A，本版本为 B，在设备 6 上按 A/B/B/A 各测 5 次，A 平均 303.85 µs，B 平均 280.87 µs。B16 与 B8 均通过连续两步的输出、Top512 及缓存校验。

对比两套框架时，两侧均使用第 2 层官方权重、B16、Dspark=5、每请求 131072 个历史 token、同一份合成激活与物理 KV 初始字节。DeepInfer 取两个 mHC 核的首尾时间，PyPTO 取所有 AIC/AIV 上的首末核内任务时间。每行使用自动分配的同一张卡，按 A/B/B/A 顺序各采五次，排除预热。单位为 µs。

| eager 提交方式 | DeepInfer A1 | PyPTO B1 | PyPTO B2 | DeepInfer A2 | DeepInfer 均值 | PyPTO 均值 |
|---|---:|---:|---:|---:|---:|---:|
| 常规调用，卡 7 | 2786.34 | 281.89 | 278.57 | 2984.95 | 2885.65 | 280.23 |
| 本次下发完成后由设备通知放行，卡 4 | 258.70 | 280.65 | 280.23 | 257.56 | 258.13 | 280.44 |

常规 eager 下，DeepInfer 的 21 个业务核覆盖 263.65 µs，另有 2622.00 µs 是首末核之间所有流都无业务核运行的空档。预提交后其空档为 1.88 µs。从输出投影开始至 FFN 侧 mHC 结束的时间窗，DeepInfer 为 40.22 µs，PyPTO 为 59.99 µs。

两侧 FFN 输出的余弦相似度为 0.999918，96 行 Top512 中有 83 行集合完全一致。两侧 96 行均通过各自参考校验。DeepInfer 额外产出 MoE 量化输入，PyPTO 额外产出未归一化的折叠值。

### 压缩器的两路 BF16 投影共享输入

在 96 行路径上，8 个 AIC 分别处理 64 个输出列。每个 AIC 将同一块 BF16 输入搬入 L1 一次，再分别对 Wkv 与 Wgate 累加。第 9 个 AIC 计算索引头权重。此前 17 个 AIC 分别读取输入，这个改动也为同期的 Q 投影腾出计算簇。两路投影各自保留原来的 FP32 累加顺序。

对照双方采用前述 128K 首末核计时方法，单位为 µs。A 为上节的融合版，B 增加输入复用。

| 自动分配卡 | A1 | B1 | B2 | A2 | A 均值 | B 均值 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 279.86 | 272.18 | 273.33 | 282.50 | 281.18 | **272.76** |

B16 和 B8 分别通过连续两步的输出和缓存校验。另对两步真实输入及一组含分块边界的随机输入比较压缩 KV、gate 与索引头权重，共 304,128 个中间结果逐位一致。

同一张 A5 卡（设备 2）上，以已对齐 KV 布局、尚未做核内优化的 PTO 为基线，分别测两种历史长度。每种规格的 A/B/B/A 四段各取五次，预热单列。两版都通过了连续两步的输出与四份缓存校验。

| 每请求历史 | A1 基线 | B1 当前 | B2 当前 | A2 基线 | PTO 基线均值 | 当前 PTO 均值 |
|---|---:|---:|---:|---:|---:|---:|
| 128K | 348.82 | 272.92 | 273.17 | 348.32 | 348.57 | 273.05 |
| 256K | 414.83 | 336.47 | 336.57 | 415.39 | 415.11 | 336.52 |

在设备 0 上另行配对测量 128K，两框架均由设备通知放行。DeepInfer 四段中的两段均值为 258.25、259.23 µs，当前 PTO 为 269.90、272.19 µs，总均值分别为 258.74 和 271.04 µs。

## 256K 历史数据（DeepInfer 布局）

第 2 层，B=16、每请求 6 个当前 token、262144 个历史 token，使用官方 checkpoint 权重和合成历史缓存。连续两步分别有 96、52 个有效 token；eager 和 ACLGraph replay 均通过 CPU 参考，Top512 集合逐行一致。缓存未写区域及第二步应保留的旧行均逐字节一致。

以下为设备侧 ACLGraph 从 MODEL_EXECUTE 开始到 MODEL_WAIT_COMPLETE 结束的耗时，单位 µs。每行是独立的同卡对照，四段各 5 次，已排除预热和还原缓存。DeepInfer 的原生 WV/O 核使用独立 NPU 流，流间等待计入耗时。

| 对照（A → B） | 自动分配卡 | A1 | B1 | B2 | A2 | A 均值 | B 均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧布局 PyPTO → 新布局 PyPTO | 5 | 600.53 | 597.85 | 600.90 | 599.58 | 600.06 | 599.38 |
| 新布局 PyPTO → DeepInfer | 0 | 593.12 | 324.04 | 322.59 | 584.20 | 588.66 | 323.32 |

## 旧布局的 A5 历史数据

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
