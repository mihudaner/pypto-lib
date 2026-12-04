# A5 C2A full attention 算子包

安装包名为 `dsv41_c2a_full_attention`，Python 导入沿用仓里的模块名 `c2a_full_attention`。源码与 wheel 共用一个 Torch 算子 `torch.ops.pypto.dsv41_c2a_full_attention`。

一次调用覆盖 DeepSeek V4.1 Flash 第 2 层（从 0 编号）的单卡 decode，从上一段 MoE 的残差更新到下一段 FFN 的 Sinkhorn。调用方按名字传入 58 个 Tensor。算子在当前 NPU stream 上执行，原地更新 4 份缓存和 7 个输出缓冲（含 Top512），返回 `None`。[参数与布局](../README.md#输入输出与持久状态)

## 注册与调用

- 导入 `c2a_full_attention` 时，`torch.library.Library("pypto", "FRAGMENT")` 定义一次 schema，并分别绑定 `PrivateUse1` 和 `Meta`。Meta 调用不创建设备实例。[注册代码](../__init__.py)
- 直接传 `**inputs` 时，默认按设备加载并复用随包发布的 `a5/c2a_callable.bin` 和 `a5/c2a_abi.json`。显式指定产物目录的 `C2AFullAttention(artifact_dir, device)` 也走同一入口，使用该实例的 handle。底层手工调用可写成 `op(handle, **inputs)`。58 个 Tensor 均按关键字传递，原先将它们按位置展开的调用可改用 `**dict(zip(ARGUMENTS, tensors, strict=True))`。[算子入口](../__init__.py)
- 设备计算由 `compile_program` 编译，运行时用 `ChipCallable.from_bytes` 加载，由 Simpler Worker 提交到当前 Torch NPU stream。[编译入口](../c2a_torch_program.py) · [运行时](../c2a_torch_runtime.py)

## 编译和出包

在仓库工作树中运行以下命令。分支验证过的编译环境为 PyPTO `91a15d499`、PTOAS 0.79，以及兼容的 Simpler A5 SDK。

```bash
REPO=$(git rev-parse --show-toplevel)
MODEL="$REPO/models/deepseek_v4_1_flash"
WHEEL="$MODEL/c2a_full_attention/wheel"
OUT="$REPO/build_output/c2a_full_torch"
mkdir -p "$OUT"
PYTHONPATH="$MODEL:$REPO${PYTHONPATH:+:$PYTHONPATH}" \
    python -m c2a_full_attention.c2a_torch_program --output-dir "$OUT/artifact"
```

上述命令生成默认的 `pypto` 权重布局，以下校验示例使用该布局。若需发布可选的 `deepinfer_packed` 布局，按[权重预打包说明](../README.md#可选的-wvo-权重预打包)编译对应产物，调用方在加载权重时执行 `prepare_wvo_weights`。

已有当前版本的两个配套产物时，可直接执行打包步骤。先在打包环境中安装一次构建工具。

```bash
python -m pip install "setuptools>=68" wheel
python "$WHEEL/build_wheel.py" --artifact "$OUT/artifact"
```

[出包脚本](build_wheel.py)将注册模块、运行时、权重转换函数和两个设备产物放入同一 wheel。[包配置](pyproject.toml)

默认输出到 `$WHEEL/dist/`，可以传 `--dist DIR` 指定其他目录。打包源码随分支管理，生成的 `dist/` 和 `build_output/` 由 Git 忽略。

## 安装和调用

目标机使用 Linux aarch64 和 Ascend A5。已验证的运行环境为 Python 3.11、Torch 2.9.0、`torch_npu` 2.9.0.post9 和 CANN 9.3.0。目标机还需配置 PyPTO 运行时（`97672fd27`，含原生适配器 `pypto._torch_npu` 和 Worker 生命周期线程 `pypto.runtime.kernel.owner`）、Simpler Worker 接口（`6029dcf98`）及 A5 HBG 运行库（`6fe66a7cd`），并加载 CANN 环境变量。计算程序已预编译在 wheel 里。

```bash
python -m pip install "$WHEEL/dist/dsv41_c2a_full_attention-0.1.0.dev3-py3-none-linux_aarch64.whl"
```

若环境中装过旧的 `bytenn-pto3-mega-attention` 测试包，应先卸载旧包，再安装上面的 wheel。两个分发包曾使用同一个 Python 模块目录。

下面以一次 decode 为例。`inputs` 是调用方准备的 Tensor 字典，包括预分配的输出和缓存。算子和同一条 NPU stream 上的后续操作按提交顺序执行。

```python
import torch
import torch_npu
import c2a_full_attention

def decode(inputs):
    torch.ops.pypto.dsv41_c2a_full_attention(**inputs)
    return inputs["ffn_input"]
```

使用 ACLGraph 时，先在目标设备上做一次 eager 预热，再用同一个调用录图。预热也会写入缓存和输出，校验示例会先恢复初始值。重放时保持缓冲区地址稳定，使用完后释放图。

## 运行两步校验示例

先在编译环境生成 B8 的两步输入和 CPU 参考值。第一步每个请求有 128K 历史 token 和 6 个当前位置。

```bash
PYTHONPATH="$MODEL:$REPO${PYTHONPATH:+:$PYTHONPATH}" \
    python -m c2a_full_attention.c2a_torch_fixture "$OUT/b8-128k" --batch 8 --history 131072
```

在安装好 wheel 的环境中，用分配到的一张卡执行。示例默认读取 `TASK_DEVICE`，也支持显式指定 `--device N`。以下两个命令分别走 eager 和 ACLGraph replay，每种模式都连续运行两步，每步将 6 个输出、Top512 及 4 份缓存与 CPU 参考结果逐项对照。

```bash
python "$WHEEL/example_wheel.py" --fixture "$OUT/b8-128k"
python "$WHEEL/example_wheel.py" --fixture "$OUT/b8-128k" --replay
```

在提交 `0b7a477d` 上，以上 B8 示例的 eager 和 replay 均通过两步全部 11 项校验。

将 fixture 参数改为 `--batch 16 --history 262144` 可复现 256K 长历史用例。默认布局、默认种子 41 的单卡对照中，wheel 和该提交的原始 Torch 入口在 eager 和 replay 下，两步的 11 个输出及缓存均逐字节相同。与 CPU 参考相比，两步各通过 10/11 项。第 1 步第 2 行、第 2 步第 7 行的 `residual_mix` 各有 1 个元素超出逐行容差（行号从 0 起）。示例读取这组 B16 输入时会报告该差异。

## 用完整 Torch 入口测 AICore 首尾

在已装好 wheel 的运行环境中，使用单卡队列分配的 `TASK_DEVICE`。请从安装目录导入 `c2a_full_attention`，并选一个新的输出目录。下面复用前文的 B8 输入。要测 B16、128K 或 256K，换成对应的 fixture 即可。

```bash
python "$WHEEL/profile_wheel.py" --fixture "$OUT/b8-128k" \
    --trace-dir "$OUT/wheel-profile-b8" --outer-trace
```

[计时脚本](profile_wheel.py)先在当前 NPU 上直接调用 `torch.ops.pypto.dsv41_c2a_full_attention(**inputs)` 预热。然后让 A 直接向这个实例的 `C2ARuntime.run` 提交 58 个 Tensor，让 B 从同一个 Torch 算子入口提交。两者共用编译产物、Worker、stream 和缓冲地址。按 A1、B1、B2、A2 排列，每段预热一次、正式采五次，每次先恢复相同的第一步输入和缓存。恢复、同步和 CPU 校验均不计入核内区间。

- 核内读数保存在 `result.json`。每次从 `A1/1/chip_swimlane_records.json` 等 L2 记录中取同一 `run_epoch` 的所有 AIC 和 AIV 业务任务。首尾时间（µs）等于 `(最大 end_tick - 最小 start_tick) × 1e6 / clock_freq_hz`。内部的调度空档计入首尾时间。
- 在 B1 或 B2 中选一次正式采样。原始泳道可以用 VS Code 的 PyPTO3 Toolkit 打开。任务名可用同一构建的 `kernel_config.py` 与 `dependencies/deps.json` 解析，跨流或跨核时按设备时间戳找首末任务。
- `--outer-trace` 额外生成 `eager.json` 和 `replay.json`。这两次采集关闭 chip swimlane。用 CANN 事件看 `aicore_kernel_0 / KERNEL_MIX_AIC` 外层主核，图重放看同一模型的 `MODEL_EXECUTE` 起点到 `MODEL_WAIT_COMPLETE` 终点。与核内区间比较时要标注采集方式，两个区间的差值包含多种开销。
- `result.json` 还保存每段 11 个输出及缓存的字节哈希、CPU 校验结果和产物 SHA-256。校验异常会在结果落盘后报告。比较不同提交的内核优化时，也要对齐权重布局、历史长度、输入和硬件。
