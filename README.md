# SKEL 6.3astra · 第四轮训练

**运行 `bash run_abcd.sh` 即可在单卡上连续训练 ATVN → ATVNE → ATVNS → ATVNP。** 每组启动一个独立进程，重新载入同一份 ImageBind Huge 预训练权重。第一组是论文基线候选，其余三组分别在第一组上改变一个因素。

| 顺序 | 单独训练 | 变化 | 重点观察 |
|---|---|---|---|
| 1 | `bash run_abcd.sh ATVN` | 在上一轮 ATV 上，限制跨越背景的远距离投票 | 总分、未见类、混合视频、全前景视频 |
| 2 | `bash run_abcd.sh ATVNE` | 仅增加真实边界两侧的排序损失 | 一秒停顿填平率、混合视频 Avg、短事件召回 |
| 3 | `bash run_abcd.sh ATVNS` | 从第 2 轮起把 20% 分类监督直接分给学生分支 | 未见类、含事件视频命中数、后期掉分 |
| 4 | `bash run_abcd.sh ATVNP` | 用整段视频的候选事件路径修正逐秒分数 | Event F1、跨类别错误、短事件与纯背景 |

[第四轮原理、公式、依据与判读方法](ROUND4.md) · [第三轮方案](ROUND3.md) · [实验参数](run_experiments.py) · [训练入口](train.py)

## 服务器启动

进入服务器仓库，激活原有 CUDA 环境，例如 `conda activate ovave`。已通过 Git 获取代码时先更新实验分支。若使用 ZIP，解压并进入包含 `run_abcd.sh` 的目录，跳过下面两行。

```bash
git switch SKEL-6.3astra
git pull --ff-only origin SKEL-6.3astra
```

已有环境变量时沿用它们。首次按原服务器目录设置时可用以下命令。

```bash
export SKEL_DATA_DIR="$HOME/OV-AVEL/ovave_dataset_preprocessed"
export SKEL_IMAGEBIND="$HOME/OV-AVEL/checkpoint/imagebind_huge.pth"
```

数据目录下需要 `train/audio`、`train/video`、`test/audio`、`test/video`。也可用 `--data-dir` 和 `--weights` 指定路径，命令行优先。相对路径以项目目录为准。指定解释器可用 `PYTHON=/path/to/env/bin/python bash run_abcd.sh`。依赖见 [pip-requirements.txt](pip-requirements.txt)。

### 单卡连续跑四组

```bash
# 前两条只预览和检查，不会开始训练
bash run_abcd.sh --dry-run
bash run_abcd.sh --check

# 正式训练，前台运行
bash run_abcd.sh
```

需要退出终端时，改用下方后台命令。前台和后台选一种启动即可。

```bash
log="round4_$(date +%Y%m%d_%H%M%S).log"
nohup bash run_abcd.sh > "$log" 2>&1 &
echo "PID=$! LOG=$log"
tail -f "$log"
```

- 默认只使用首张可见卡。作业平台已指定 GPU 时保留原设置。自行指定物理卡时可用 `CUDA_VISIBLE_DEVICES=0 bash run_abcd.sh`。
- 确认输出有 `Queue: ATVN -> ATVNE -> ATVNS -> ATVNP`，且 `Independent GPU slots` 只列一张卡。总日志记录排队和完成情况，逐轮明细在各组 `console.log`。退出 `tail -f` 不会终止后台训练。
- 上轮单卡四组共约 12 小时 49 分钟，本轮运行时间以实测为准。若沿用上次每份约 4.92 GB 的检查点，5 轮 × 4 组最多写 20 份，建议为本轮预留约 100 GB 以上可用空间。
- 正式训练前自动检查依赖、输入目录、权重文件和 CUDA 张量分配。检查不加载完整模型，也不逐条读取样本。

### 单独复跑、补跑和换种子

以下每条命令独立使用。无参数时只跑上表的四组，不自动增加旧对照或其他种子。

```bash
bash run_abcd.sh ATVN                  # 只跑候选基线
bash run_abcd.sh ATVNS ATVNP           # 单卡只补跑第三、四组
bash run_abcd.sh ATV ATVN              # 同一设置复跑上轮 ATV 和本轮候选
bash run_abcd.sh ATVN --seed 12345     # 后续稳定性测试示例，另起一次训练
bash run_abcd.sh ATC10 ATLR ATV ATX    # 第三轮
bash run_abcd.sh AT AH ATH AC          # 第二轮
bash run_abcd.sh A B C D               # 第一轮
bash run_abcd.sh BASE                  # 原始设置
```

保留此前的两卡独立排队功能。仅在希望两张卡同时各跑一个实验时使用 `CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2`。本轮默认单卡串行。

默认每组 5 轮，种子 54321，K-Means 随机状态 42，Adam 初始学习率 2e-5，训练和评测 batch 均为 32，梯度裁剪 0.8，K=10，中心丢弃率 0.7，提示词数 M=4。四组的学习率在默认五轮内都不变。单独使用 `--epochs 1` 只能检查流程，ATVNS 要等第 1 轮结束产生聚类中心后才会与 ATVN 分开。旧版 `bash run.sh` 仍为原训练入口。

## 输出与复核

每次启动新建 `ExpResults/ABCD_时间戳/`。可用 `--output` 指定父目录。四组分别写入 `ATVN/`、`ATVNE/`、`ATVNS/`、`ATVNP/`。某组进程报错退出时，后续组继续，最后有失败时总退出码非零。补跑时另建目录，从预训练权重重新开始。回传结果时请保留 CSV、JSON、日志与 NPZ，权重可留在服务器。

| 文件 | 用途 |
|---|---|
| `plan.json` | 全部命令、种子参数、数据与权重路径、实际卡号 |
| `summary.csv` | 组名、状态、退出码、最佳轮次、百分制 Avg 与分项、最佳权重文件名 |
| 各组的 `console.log`、`result.json` | 每轮实际学习率、训练明细、未取整的最佳分数（0–1） |
| 各组的 `epoch_metrics.csv` | 每轮总分、Seen / Unseen、错误和子集统计、各阶段改判数 |
| 各组的 `predictions_01.npz` 等 | 每轮逐视频预测、真值、各阶段预测和分数证据，字段见[诊断说明](ROUND4.md#诊断字段) |

沿用原版 `total` 和 `v1`，每轮按 test 上 Acc、Seg F1、Event F1 的平均分选择检查点。前两轮会额外保留权重，最佳文件请看 `summary.csv`。测试集参与选轮，报告结果时应注明此设置。第 2 轮与第 5 轮的未见类表现可单独比较，所有报告在同一行的指标应取自同一份权重。

### 只评测一份已训练好的权重

队列训练时已自动进行评测。以下是事后复测 ATVN 的示例，将路径换成实际的最佳文件。复测 ATVNE 或 ATVNS 时也使用相同开关。**复测 ATVNP 要追加 `--exp_path`**。若复测第三轮 ATV，应移除 `--exp_n`。

```bash
ckpt="ExpResults/ABCD_时间戳/ATVN/实际文件名.pth.tar"
python train.py --evaluate --resume "$ckpt" --snapshot_pref "$(dirname "$ckpt")/" \
  --seed 54321 --model fine_tune_baseline_v1_train_fully \
  --train_batch_size 32 --val_batch_size 32 --test_batch_size 32 \
  --test_data_type total --val_data_type total --test_strategy_type v1 \
  --num_clusters 10 --center_dropout 0.7 --manifold_token_num 4 \
  --exp_a --exp_t --exp_v --exp_n
```

复测使用训练时的数据路径与环境，输出到终端和权重目录的评测日志，不重写队列汇总。开发时可用 `python -m unittest -v test_abcd test_round3 test_round4 test_parallel` 在 CPU 上运行测试。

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
