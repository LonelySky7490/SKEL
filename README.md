# SKEL 6.3astra · 第三轮训练

单卡执行 **`bash run_abcd.sh`**。双卡执行 **`CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2`**，每张卡独立训练一组。默认队列为 **ATC10 → ATLR → ATV → ATX**。四组都从同一份 ImageBind Huge 权重开始，每组只在 AT 上改变一个因素。

| 方向 | 单独训练 | 相对 AT 的变化 | 重点观察 |
|---|---|---|---|
| 延续 | `bash run_abcd.sh ATC10` | 开启全前景提示词引导，内部系数 0.10 | 前景漏检下降时，背景误报有没有反弹 |
| 延续 | `bash run_abcd.sh ATLR` | 前三轮保持 2e-5，第 4、5 轮改用 5e-6 | 第 3 轮后的 Avg、未见类别和整段漏检 |
| 探索 | `bash run_abcd.sh ATV` | 用同一视频其余 9 秒的前景共识辅助当前秒 | 修正多少秒，是否填掉真实停顿 |
| 探索 | `bash run_abcd.sh ATX` | 训练学生分支在同一批次中双向匹配前景音频和画面 | 前景类别混淆、含事件视频的 Event F1 |

详见[第三轮实验设计、公式、风险和判读方法](ROUND3.md)。目标为 Total Avg 60 分，实际表现以训练结果为准。

## 服务器启动

在原 CUDA 训练环境中进入仓库目录。已有 Git 工作副本可先更新实验分支。使用压缩包时直接进入解压后的目录，跳过 Git 命令。

```bash
git switch SKEL-6.3astra
git pull --ff-only origin SKEL-6.3astra
```

沿用上次的数据和预训练权重路径。默认数据目录是项目内的 `ovave_dataset_preprocessed`，权重沿用原服务器路径或 `.checkpoints/imagebind_huge.pth`。如果已在环境中设置好路径，可跳过下方两行示例。

```bash
export SKEL_DATA_DIR="/data/ovave_dataset_preprocessed"
export SKEL_IMAGEBIND="/data/checkpoint/imagebind_huge.pth"
```

数据目录下需要 `train/audio`、`train/video`、`test/audio`、`test/video`。也可传入 `--data-dir` 和 `--weights`，命令行参数优先。相对路径以项目目录为准。可用 `PYTHON=/path/to/env/bin/python bash run_abcd.sh` 指定解释器。依赖版本见 [pip-requirements.txt](pip-requirements.txt)。

### 两张卡同时跑不同实验

```bash
# 预览命令和检查运行环境，两条命令均不训练
CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2 --dry-run
CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2 --check

# 后台启动四组，只需启动一次
CUDA_VISIBLE_DEVICES=0,1 nohup bash run_abcd.sh --gpus 2 > "round3_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $!
```

- 0 号卡先跑 ATC10，1 号卡先跑 ATLR。先空闲的卡接 ATV，下一张空闲的卡接 ATX。两个进程各自只看见一张卡，因此它们在程序内都会使用 `cuda:0`。
- `--gpus` 表示同时训练的组数上限，默认 1，最多 2。若调度器已设置 `CUDA_VISIBLE_DEVICES`，直接执行 `bash run_abcd.sh --gpus 2`。指定一组时仅使用首张可见卡。每卡都需要能容纳原单卡训练，双卡会同时读取数据。
- 正式训练前自动检查依赖、输入目录、权重文件和所选卡能否分配 CUDA 张量。检查不加载完整模型，也不会扫描所有样本。可见卡不足时直接退出。

### 单卡、指定组和复跑

以下每条命令独立使用。

```bash
bash run_abcd.sh                                      # 单卡按顺序跑四组
CUDA_VISIBLE_DEVICES=1 bash run_abcd.sh ATC10 ATLR     # 1 号卡顺序跑前两组
CUDA_VISIBLE_DEVICES=2,5 bash run_abcd.sh --gpus 2 ATV ATX
bash run_abcd.sh AT                                   # 单独复核 AT 对照
bash run_abcd.sh AT AH ATH AC                         # 第二轮，AC 的系数仍为 0.25
bash run_abcd.sh A B C D                              # 第一轮
bash run_abcd.sh BASE                                 # 关闭实验开关
python -m unittest -v test_abcd test_round3 test_parallel
```

默认每组 5 轮，种子 54321，K-Means 随机状态 42，Adam 初始学习率 2e-5，训练与评测 batch 均为 32，梯度裁剪 0.8，K=10，中心丢弃率 0.7，M=4。只有 ATLR 修改后期学习率。设置 `--epochs 3` 或更少轮次时，ATLR 尚未触发学习率变化。旧版 `bash run.sh` 仍是原模型单次训练入口。

## 输出与补跑

每次运行新建 `ExpResults/ABCD_时间戳/`，也可用 `--output` 指定父目录。四组分别写入 `ATC10/`、`ATLR/`、`ATV/`、`ATX/`。某组失败后其他组继续，最后有失败时总退出码非零。只补跑 ATX 时使用 `bash run_abcd.sh ATX`，会另建目录并从预训练权重开始。

| 文件 | 用途 |
|---|---|
| `plan.json` | 实际命令、卡号、数据和权重路径。每组启动后更新 `gpu_by_experiment` |
| `summary.csv` | 按完成顺序记录组名、设备、状态、退出码、最佳轮次、百分制 Avg 与分项、权重文件名 |
| 每组的 `console.log`、`result.json` | 每轮实际学习率、训练明细和未取整的最佳分数（0–1） |
| 每组的 `epoch_metrics.csv` | 每轮总分、分项、Seen / Unseen、前景漏检、类别混淆、背景误报及视频子集诊断 |
| 每组的 `predictions_01.npz` 等 | 视频 ID、真值、预测、分差及[新增分数证据](ROUND3.md#逐轮诊断)。用 `numpy.load(path, allow_pickle=False)` 读取 |

沿用原版 `v1` 和 `total`，按 test 上 Acc、Seg F1、Event F1 的平均分选轮。早期还会额外保存权重，按 `summary.csv` 选择文件。测试集参与选轮，比较时应注明这一点。回传日志做分析时可保留 CSV、JSON、日志和 NPZ，完整权重留在服务器。

**单独加载权重评测时**，四组都需要 `--exp_a --exp_t`，ATV 还需要 `--exp_v`。ATC10 的 C、ATLR 的学习率和 ATX 的对比损失只影响训练。队列训练中的评测已自动使用对应设置。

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
