# SKEL 6.3astra · 第七轮单卡实验

**在原服务器环境中运行 `bash run_abcd.sh`，单卡依次训练 R7A → R7B → R7C → R7D。** 每组独立启动，从同一份 ImageBind Huge 预训练权重开始，种子均为 54321。每组 5 个 epoch，合计 20 个。

本轮以第六轮 AT-S4-BG 为基础。四组都保留按类别取提示词的 A、时间距离偏置 T 和纯背景分类权重 0.75，关闭 V、N、P 与第五轮的四个开关。所有新增监督仅用于训练。推理沿用学生分支直接逐秒分类。

| 方案 | 单独训练 | 分类尺度 | 连续段蒸馏 | 注意力监督 |
|---|---|---:|---|---|
| A · 提高分类尺度 | `bash run_abcd.sh R7A` | 6 | 关闭 | 关闭 |
| B · 同段教师指导 | `bash run_abcd.sh R7B` | 4 | 第 2 轮起 0.05 | 关闭 |
| C · 前景范围监督 | `bash run_abcd.sh R7C` | 4 | 关闭 | 第 1 轮起 0.01 |
| D · 联合训练 | `bash run_abcd.sh R7D` | 4 | 第 2 轮起 0.05 | 第 1 轮起 0.01 |

**单跑请使用表内完整组名。** 命令中的裸字母 `A`、`B`、`C`、`D` 仍会启动第一轮历史实验。

[第七轮设计、日志和判读](ROUND7.md) · [第六轮存档](ROUND6.md) · [第五轮存档](ROUND5.md) · [第四轮存档](ROUND4.md) · [第三轮存档](ROUND3.md) · [队列](run_experiments.py) · [训练入口](train.py)

## 服务器启动

进入项目根目录并激活已有训练环境。用 Git 部署时更新实验分支，使用 ZIP 时直接进入解压后包含 `run_abcd.sh` 的目录。

```bash
git switch SKEL-6.3astra
git pull --ff-only origin SKEL-6.3astra
```

已配置的数据路径和权重路径可以沿用。首次设置可参考以下命令。

```bash
export SKEL_DATA_DIR="$HOME/OV-AVEL/ovave_dataset_preprocessed"
export SKEL_IMAGEBIND="$HOME/OV-AVEL/checkpoint/imagebind_huge.pth"
```

数据目录下应包含 `train/audio`、`train/video`、`test/audio`、`test/video`。也可传入 `--data-dir` 与 `--weights`，命令行优先。相对路径以项目根目录为准。需要指定解释器时用 `PYTHON=/path/to/env/bin/python bash run_abcd.sh`。

### 单卡串行

```bash
bash run_abcd.sh --dry-run
bash run_abcd.sh --check
bash run_abcd.sh
```

第一条预览四条命令。第二条检查依赖、数据目录、权重路径和 CUDA 分配，不读取整个数据集或加载完整权重。第三条开始训练。预览时确认队列为 `R7A -> R7B -> R7C -> R7D`，四条命令使用同一张卡，均有 `--exp_a --exp_t` 和 `--pure_bg_weight 0.75`。

需要退出终端时，可用下面的后台命令代替第三条，避免重复启动。

```bash
log="round7_$(date +%Y%m%d_%H%M%S).log"
nohup bash run_abcd.sh > "$log" 2>&1 &
echo "PID=$! LOG=$log"
tail -f "$log"
```

默认使用首张可见卡。作业平台已分配 GPU 时保留环境变量。自行指定空闲卡时可用 `CUDA_VISIBLE_DEVICES=0 bash run_abcd.sh`。总日志记录队列进度，每组的训练细节在自己的 `console.log`。按 Ctrl+C 结束 `tail` 不会终止后台任务。

### 单独训练与历史对照

```bash
bash run_abcd.sh R7B                   # 单跑本轮第二组
bash run_abcd.sh R7C R7D               # 按给定顺序补跑后两组
bash run_abcd.sh AT-S4-BG              # 单独复跑第六轮 D 对照
bash run_abcd.sh AT AT-S4 AT-BG AT-S4-BG  # 第六轮
bash run_abcd.sh ATDIV ATFG ATCL ATMASK  # 第五轮
bash run_abcd.sh ATVN ATVNE ATVNS ATVNP  # 第四轮
bash run_abcd.sh ATC10 ATLR ATV ATX    # 第三轮
bash run_abcd.sh AT AH ATH AC          # 第二轮
bash run_abcd.sh A B C D               # 第一轮
bash run_abcd.sh BASE                  # 原始设置
```

指定组名时只训练所列各组。直接运行 `bash run_abcd.sh` 会在单卡上依次跑完表中四组。第 1 轮 R7B 与 AT-S4-BG、R7D 与 R7C 分别使用相同的目标。要观察同段蒸馏至少需要跑到第 2 轮。原仓库 `run.sh` 保持不变。

四组沿用种子 54321、K-Means 随机状态 42、Adam 初始学习率 2e-5、训练与评测批大小 32、梯度裁剪 0.8、K=10、中心丢弃率 0.7、M=4。默认 5 轮内学习率不变。每轮评测一次，沿用原训练和选轮设置。

## 输出与复测

每次启动新建 `ExpResults/ABCD_时间戳/`。`--output` 可指定父目录。每组拥有独立目录。若某组训练进程报错退出，后面的组继续运行，队列最终返回非零状态。再次启动会创建新目录并从预训练权重开始。每组最多保存 5 份权重，若单份仍约 4.92 GB，建议预留至少 100 GB 可用空间。

| 文件 | 内容 |
|---|---|
| `plan.json` | 各组完整命令、路径、GPU 分配 |
| `summary.csv` | 退出状态、最佳轮次、百分制 Avg 和对应分项、权重文件名 |
| 各组 `console.log`、`result.json` | `Train terms` 记录原有损失与漏判计数，新增项按组记录 `Run KD` 和 `Run attention`。JSON 保存未舍入最佳结果（0–1） |
| 各组 `epoch_metrics.csv` | 逐轮总分、Seen / Unseen、未见类分时长结果、多余切换、漏掉的切换和全程正确视频数等 |
| 各组 `predictions_01.npz` 等 | 视频 ID、类别划分、逐秒预测和真值、分数差及 F1 |

评测继续使用 `total` 和 `v1`，每轮按测试集 Acc、Segment F1、Event F1 的均值选最佳权重。前两轮可能额外保存权重，请按 `summary.csv` 取对应文件。汇报时注明选轮方式，建议同时看固定末轮。回传 CSV、JSON、日志和 NPZ 即可，权重留在服务器。

四组使用同一条复测命令，只传共同的 AT 开关。将下面的 `ckpt` 换成对应目录中 `summary.csv` 记录的权重路径。若训练时通过命令行传入数据和预训练权重路径，复测前将它们分别导出为 `SKEL_DATA_DIR` 和 `SKEL_IMAGEBIND`。

```bash
ckpt="ExpResults/ABCD_时间戳/R7D/实际文件名.pth.tar"
python train.py --evaluate --resume "$ckpt" --snapshot_pref "$(dirname "$ckpt")/" \
  --seed 54321 --model fine_tune_baseline_v1_train_fully \
  --train_batch_size 32 --val_batch_size 32 --test_batch_size 32 \
  --test_data_type total --val_data_type total --test_strategy_type v1 \
  --num_clusters 10 --center_dropout 0.7 --manifold_token_num 4 \
  --exp_a --exp_t
```

复测沿用原环境和数据路径，日志写入权重目录。无需传入分类尺度、背景权重、连续段蒸馏或注意力监督参数。旧版第四轮权重的推理开关见 [第四轮文档](ROUND4.md)。开发测试可运行 `python -m unittest -v test_abcd test_round3 test_round4 test_parallel test_round5 test_round6 test_round7`。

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
