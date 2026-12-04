# SKEL-new 自动实验工程

在保留 ImageBind、PSE、SSCL、TSLS 主体的前提下，自动运行轻量改动、组合筛选、完整训练、三种子确认及最终测试。默认一张 24GB RTX 4090、96 小时预算；支持两张卡并行跑独立实验，以及训练批次和整个实验队列的断点恢复。

**代码已实现，启动后不需要 AI 逐项介入。** 这是一套待在真实数据上验证的实验工程，不包含已经涨点的结论。原始方案与原版实现备份在 `docs/原始评审方案.md` 和 `legacy/`。

## Linux 首次准备

将整个 `SKEL-new` 文件夹上传到服务器。已有数据与 ImageBind 权重不必复制进来，可在命令中指定绝对路径。

```bash
cd /your/path/SKEL-new
bash scripts/setup_linux.sh
```

需要 Python 3.10～3.12、NVIDIA 驱动和联网安装依赖。安装脚本使用独立 `.venv`，固定 PyTorch 2.5.1 / torchvision 0.20.1 / torchaudio 2.5.1 的 CUDA 11.8 wheels，并运行测试。若系统 `python3` 版本不合适：

```bash
SKEL_BOOTSTRAP_PYTHON=python3.10 bash scripts/setup_linux.sh
```

默认 PyTorch 与原仓库的 2.0.1 不同，所有比较必须在同一环境中重跑；不能把版本、AMP 或选模协议差异当作方法收益。

## 一条命令启动所有阶段

```bash
bash run_experiments.sh \
  --data-root /your/data/ovave_dataset_preprocessed \
  --weights /your/weights/imagebind_huge.pth
```

默认输出为 `experiments/4090_balanced`。推荐在 tmux / screen 中运行，避免 SSH 断开。如果将同样路径写入 `configs/server.json`，以后只需执行：

```bash
bash run_experiments.sh
```

双卡运行：

```bash
bash run_experiments.sh --gpus 0,1 \
  --data-root /your/data/ovave_dataset_preprocessed \
  --weights /your/weights/imagebind_huge.pth
```

`--gpus` 是当前环境可见的 CUDA 卡索引。每卡一个独立实验，单个实验 batch size 保持 32。默认 AMP 为 bf16，用于 24GB 显存与吞吐；如要全 FP32，修改 `base_overrides.amp` 为 `none` 并使用新输出目录。

## 中断与继续

Ctrl-C 会请求训练 worker 保存。控制进程意外退出而 worker 仍在运行时，重启会验证并接管该 worker。再次运行相同命令，自动跳过完成项，从未完成实验最近的已提交训练步恢复。无需手动指定 checkpoint。

```bash
# 完全相同的命令即为恢复命令
bash run_experiments.sh

# 96 小时预算用完后，把累计总预算提高到 120 小时
bash run_experiments.sh --budget-hours 120

# 修复外部环境问题后重试失败项
bash run_experiments.sh --retry-failed
```

重新启动时继续提供原来的数据和权重路径，或提前写入配置。代码、数据标识或科学实验配置变化会拒绝混用旧结果；应选择新的 `--output-root`。

## 启动前与运行中的检查

```bash
# 仅生成初始计划，不需要 GPU 或 PyTorch
python3 -m skel_exp.suite --plan-only

# 不需要真实数据和权重的全流程自检；成绩仅为合成数据
bash run_experiments.sh --smoke

# 查看状态
bash run_experiments.sh --status

# 从已保存的产物重建报告
.venv/bin/python -m skel_exp.report experiments/4090_balanced
```

`--smoke` 的结果单独保存到 `experiments/smoke`。不要将其与真实训练结果混用。

## 默认会运行什么

1. 固定分层子集上的核心单项、每个核心两两组合、全开和逐项去除，以及全部次级单项。
2. 按验证成绩自动生成核心与次级的联合实验，并在最佳候选附近搜索参数。
3. B0 与筛选赢家从头进行完整训练。
4. B0 与完整训练赢家使用三个共同种子确认。
5. 在验证集上搜索背景偏置、轻量时序平滑和原始文本混合的全部小网格组合。
6. 冻结选择后才执行 Test，生成原始结果、后处理结果、均值、标准差及配对差值。

完整操作定义、每个开关的语义、算法变化、依赖条件、预算与恢复边界见 **[执行规范](docs/执行规范.md)**。可修改的资源与阶段预算位于 `configs/server.json`，实验因素位于 `skel_exp/catalog.py`。

代码文件和配置字段逐一对应见 [代码与配置索引](docs/代码与配置索引.md)，交付时实际完成的检查见 [验证记录](docs/验证记录.md)。

默认首轮为 72 个不同配置；之后按预设规则生成联合实验、参数搜索和完整训练。更省预算的预设保留全部首轮假设，缩小筛选子集及进入完整训练的候选数：

```bash
bash run_experiments.sh --config configs/server_compact.json \
  --data-root /your/data/ovave_dataset_preprocessed \
  --weights /your/weights/imagebind_huge.pth
```

该预设预算为 72 小时，默认方案为 96 小时；都可设为 120 小时。二者输出目录独立，不能中途切换配置复用成绩。

如需更广的组合覆盖：

```bash
bash run_experiments.sh --profile full \
  --output-root experiments/full_coverage --budget-hours 120
```

`full` 首轮为 551 个不同配置，覆盖全部 256 种核心组合及兼容的两因素组合；不保证能在 120 小时内跑完。预算到达时明确暂停，保留所有进度。

## 结果位置

- `REPORT.md`：人可读的最终汇总，原始与后处理成绩分开。
- `results.csv`：所有实际训练运行及配置、阶段、验证成绩、耗时。
- `coverage.csv`：每个单项或组合的实际状态，包括失败和未完成。
- `screen_effects.json`：筛选阶段单项收益、联合收益及交互量。
- `summary.json`：Seen / Unseen / Total 的三项指标、种子方差和配对差值。
- `runs/run_<hash>/`：单个实验的日志、逐步损失、梯度诊断、checkpoint、验证历史。
- `selection.json`、`postprocess_frozen.json`：在访问 Test 分数前冻结的模型与后处理选择。
- `suite_state.json`、`runtime.json`、`environment.json`：队列恢复和复现所需记录。

相同命令的输出目录由内容身份校验保护。没有真实完成的指标不会用估计值填充；筛选阶段结果不会被包装成最终测试成绩。
