# SKEL 6.3astra · 第八轮独立单卡实验

在服务器的项目根目录激活原训练环境，运行 **`bash run_abcd.sh`**。默认只用第一张可见卡，依次训练 **R8B → R8D → R8C → R8A → R8E**。每组都是一个新进程，从原始 ImageBind Huge 权重开始，随机种子 54321，各跑 5 个 epoch，共 25 个。组间不复用模型、优化器、聚类结果或前几轮的训练状态。

| 顺序 | 单独训练命令 | 相对第六轮 AT-S4-BG 的改动 | 开始生效 |
|---|---|---|---|
| 1 | `bash run_abcd.sh R8B` | 学生前景与背景成对排序 | 第 2 轮 |
| 2 | `bash run_abcd.sh R8D` | 同一秒的音画类别一致性调整背景分数 | 第 2 轮，含评测 |
| 3 | `bash run_abcd.sh R8C` | 全程事件与易混淆纯背景共同指导 PSE 提示词 | 第 2 轮 |
| 4 | `bash run_abcd.sh R8A` | 仅对连续前景段追加教师间隔蒸馏 | 第 2 轮 |
| 5 | `bash run_abcd.sh R8E` | 降低高置信正确背景秒的分类权重 | 第 4 轮 |

使用完整组名。单字母 A、B、C、D 仍指第一轮。基线复跑与 R8F 均不在本轮队列中。第六轮、七轮等历史组仍可显式运行。

[本轮实现、统计口径及复测](ROUND8.md) · [第七轮](ROUND7.md) · [第六轮](ROUND6.md) · [第五轮](ROUND5.md) · [第四轮](ROUND4.md) · [第三轮](ROUND3.md) · [队列](run_experiments.py) · [训练入口](train.py)

## 服务器启动

使用 Git 时先更新实验分支。使用 ZIP 时进入解压后包含 `run_abcd.sh` 的目录，跳过本段。

```bash
git switch SKEL-6.3astra
git pull --ff-only origin SKEL-6.3astra
```

沿用原训练环境和路径。上轮服务器使用以下配置，其他机器请换成实际路径。

```bash
export SKEL_DATA_DIR="/home/liuchi/OV-AVEL/ovave_dataset_preprocessed"
export SKEL_IMAGEBIND="/home/liuchi/OV-AVEL/checkpoint/imagebind_huge.pth"
bash run_abcd.sh --dry-run
bash run_abcd.sh --check
```

`--dry-run` 只预览队列。确认五条命令在同一张卡上，均有 `--exp_a --exp_t --train_ce_scale 4 --pure_bg_weight 0.75`，没有 `--resume`。`--check` 检查训练入口依赖、train/test 下的 audio、video 目录、权重文件和 CUDA 分配，未加载完整权重和数据。也可传 `--data-dir`、`--weights`，或用 `PYTHON=/path/to/python bash run_abcd.sh` 选择解释器。

### 一次跑完五组

前台运行和后台运行任选一种。集群已分配设备时保留现有的 `CUDA_VISIBLE_DEVICES`。手动指定空闲卡可用 `CUDA_VISIBLE_DEVICES=0 bash run_abcd.sh`。

```bash
bash run_abcd.sh
```

后台运行适合退出终端。按 Ctrl+C 只结束 `tail`。

```bash
log="round8_$(date +%Y%m%d_%H%M%S).log"
nohup bash run_abcd.sh > "$log" 2>&1 &
echo "PID=$! LOG=$log"
tail -f "$log"
```

按上两轮同一台服务器实测，每组约 191 分钟，五组预计约 16 小时。额外排队、磁盘写入与新损失的开销可能延长总用时。脚本不会按时钟提前停止。若每份权重仍约 4.92 GB，最多 25 份约 123 GB，建议预留至少 130 GB。

### 单独训练和补跑

```bash
bash run_abcd.sh R8D                     # 只训练 R8D
bash run_abcd.sh R8C R8A R8E             # 按给定顺序补跑
bash run_abcd.sh AT-S4-BG                # 单独复跑第六轮基线
bash run_abcd.sh R7A R7B R7C R7D         # 第七轮
bash run_abcd.sh AT AT-S4 AT-BG AT-S4-BG # 第六轮
```

每次启动训练都创建新的 `ExpResults/ABCD_时间戳/`，也可用 `--output` 指定父目录。单组报错退出后队列继续下一组，结束时统一返回非零状态。重跑任何组都从头开始。第一轮只有基线，R8E 前三轮也只有基线。调试时只跑一轮无法验证新增效果。

## 输出与复测

| 文件 | 内容 |
|---|---|
| `plan.json` | 训练命令、路径和所分配的 GPU |
| `summary.csv` | 每组状态、最佳轮次、百分制 Avg、分项、对应权重文件名 |
| 各组 `console.log` 与 `result.json` | 训练详情与未舍入的最佳值（0–1） |
| 各组 `epoch_metrics.csv` | 每轮总分、分组表现、背景误差、同一权重下的修复与破坏数量 |
| 各组 `predictions_01.npz` 等 | 逐秒预测、真值、类别划分、两路候选、修正前预测和背景间隔 |

**只复测一组的最佳权重**，将 `run` 换成本次输出目录，目录内应有 `summary.csv`。每次执行下面任一条复测命令，只加载指定组，不启动训练。

```bash
run="ExpResults/ABCD_实际时间戳"
bash run_abcd.sh R8B --evaluate "$run"
bash run_abcd.sh R8D --evaluate "$run"
bash run_abcd.sh R8C --evaluate "$run"
bash run_abcd.sh R8A --evaluate "$run"
bash run_abcd.sh R8E --evaluate "$run"
```

也可以直接指定保留的某一份权重。保留原始文件名中的组名和轮次。R8D 第 1 轮复测自动关闭修正，第 2 轮起自动开启。组名不符或缺少轮次会报错。复测沿用数据、预训练权重环境变量，也可以重复传入原路径参数。

```bash
bash run_abcd.sh R8D --evaluate "$run/R8D/task_FullySupervised_best_model_实际时间戳_R8D_epoch02.pth.tar"
```

沿用种子 54321、K-Means 随机状态 42、Adam 初始学习率 2e-5、批大小 32、梯度裁剪 0.8、K=10、中心丢弃率 0.7、提示词 M=4。每轮使用 total / v1 评测，按测试集 Acc、Segment F1、Event F1 均值选轮。前两轮可能额外保存权重。回传结果时保留 CSV、日志、JSON 和 NPZ，权重可留在服务器。

开发测试使用 `python -m unittest -v test_abcd test_round3 test_round4 test_parallel test_round5 test_round6 test_round7 test_round8`。

---

# SKEL: A Shared Knowledge Extraction and Learning Framework for Open-Vocabulary Audio-Visual Event Localization

## Abstract
Open-Vocabulary Audio-Visual Event Localization
(OV-AVEL) aims to recognize both seen and unseen sounding
event categories and localize their temporal intervals in videos.
Existing methods usually ignore transferable shared knowledge
among related event categories, making unseen foreground events
more likely to be misclassified as background. Meanwhile, inter
category shared knowledge has been demonstrated to facilitate
generalization to unseen categories in open-vocabulary settings.
However, these shared-knowledge-based methods cannot be di
rectly applied to the OV-AVEL task: (1) existing inter-category
shared knowledge extraction methods are insufficient to charac
terize the complex audio-visual features of events, resulting in un
reliable task-relevant shared knowledge; and (2) external priors
are difficult to support scalable transfer of shared knowledge to
continuously expanding unseen categories. To address these limi
tations, we propose a Shared Knowledge Extraction and Learning
(SKEL) framework for the OV-AVEL task, which consists of
three key components: a Prompt Semantic Enhancement (PSE)
module, a Superclass Semantic Center Learning (SSCL) module,
and a Teacher-Student Learning Strategy (TSLS). The PSE and
SSCL aim to extract reliable task-relevant shared knowledge
by deriving superclass semantic centers through multimodal
prompting and semantic clustering. To further enhance the scala
bility of shared knowledge transfer, TSLS employs distillation to
embed shared knowledge into the student branch and facilitate
its generalization from seen categories to continuously emerging
unseen categories. Extensive experiments demonstrate that SKEL
effectively improves the localization and recognition of unseen
events and outperforms state-of-the-art baselines.

## Data Preparation
### Dataset
The proposed OV-AVEBench dataset is available now. You may directly download the preprocessed audio (.wav) and visual (.png) files from [this link](https://mailhfuteducn-my.sharepoint.com/personal/2018110964_mail_hfut_edu_cn/_layouts/15/onedrive.aspx?id=%2Fpersonal%2F2018110964%5Fmail%5Fhfut%5Fedu%5Fcn%2FDocuments%2FOV%2DAVEBench%2Fovave%5Fdataset%5Fpreprocessed%2Etar%2Egz&parent=%2Fpersonal%2F2018110964%5Fmail%5Fhfut%5Fedu%5Fcn%2FDocuments%2FOV%2DAVEBench&ga=1) to develop your own models for OV-AVEL task. The raw videos are also available at [here](https://mailhfuteducn-my.sharepoint.com/personal/2018110964_mail_hfut_edu_cn/_layouts/15/onedrive.aspx?id=%2Fpersonal%2F2018110964%5Fmail%5Fhfut%5Fedu%5Fcn%2FDocuments%2FOV%2DAVEBench%2FOV%2DAVEBench%5Fraw%5Fvideos%2Etar%2Egz&parent=%2Fpersonal%2F2018110964%5Fmail%5Fhfut%5Fedu%5Fcn%2FDocuments%2FOV%2DAVEBench&ga=1). Please put the downloaded preprocessed data into `ovave_dataset_preprocessed' directory. Our trained weights are available [here](https://1drv.ms/u/c/399ea6c2c5b5e289/IQC470IfzCvVR52lTEHepuqRAR4rId-UlroxufK5fyy0JVM?e=UUHcSw).

### pretrained backbone
Download the ImageBind_Huge from https://github.com/facebookresearch/ImageBind/tree/main

## Train

    bash run.sh
