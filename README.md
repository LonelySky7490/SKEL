# SKEL 6.3astra · A/B/C/D 训练

在已能运行原版 SKEL 的 Linux CUDA 环境中，进入本目录后执行 **`bash run_abcd.sh`**。默认依次完成 **A → B → C → D** 四次独立训练。每组只开一个开关，启动新的 Python 进程，从同一份 ImageBind 权重初始化。原来的 `bash run.sh` 仍是原版单次训练入口。

## 服务器启动

压缩包包含训练代码、标注和 BPE 词表。复用服务器上的原版环境、音视频数据与 ImageBind Huge 权重。依赖版本见 [pip-requirements.txt](pip-requirements.txt)。默认数据目录为 `./ovave_dataset_preprocessed`。权重按原版顺序查找 `/home/liuchi/OV-AVEL/checkpoint/imagebind_huge.pth`、`./.checkpoints/imagebind_huge.pth`。

```bash
# 如果使用默认位置，直接运行这一条
bash run_abcd.sh
```

若数据和权重已放在其他位置，可用下面这组命令。把两条示例路径换成服务器上的绝对路径。环境变量只需在本次终端会话设置一次。

```bash
export SKEL_DATA_DIR="/data/ovave_dataset_preprocessed"
export SKEL_IMAGEBIND="/data/checkpoint/imagebind_huge.pth"
export CUDA_VISIBLE_DEVICES=0

# 可选检查。不会训练
bash run_abcd.sh --check

# 在后台连续跑四组，断开 SSH 后可从日志查看进度
nohup bash run_abcd.sh > "abcd_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $!
```

数据目录下应有 `train/audio`、`train/video`、`test/audio`、`test/video`，再按类别和视频 ID 存放 wav 与帧图片。训练脚本沿用原版数据划分，仍按 `test_dataloader` 的三项平均分挑选最佳轮次。比较结果时请注明这一点，不能当作独立留出测试集成绩。没有加入背景偏置、推理重排或其他免训练改动。

启动时会检查数据目录、权重文件、训练依赖导入及 CUDA 是否可用。检查不会读取每个样本或完整加载权重。也可以通过 `--data-dir`、`--weights` 传路径，命令行参数优先。相对路径以项目目录为准。指定解释器可使用 `PYTHON=/path/to/env/bin/python bash run_abcd.sh`。

## 四个独立实验

| 单跑命令 | 对应开关 | 改动与位置 |
|---|---|---|
| `bash run_abcd.sh A` | `--exp_a` | [project_prompts](abcd.py#L7) 按类别取前 4 个提示词，修复原有引导损失的索引 |
| `bash run_abcd.sh B` | `--exp_b` | [pool_text](abcd.py#L22) 保留句末位置，忽略其后的补齐位置。训练、聚类和评测都走这条文本路径 |
| `bash run_abcd.sh C` | `--exp_c` | [full_foreground_pull](abcd.py#L34) 给全前景视频新增拉近项，系数 0.25，外层权重仍为 0.1071 |
| `bash run_abcd.sh D` | `--exp_d` | [fuse_similarities](abcd.py#L44) 对应原方案 D3。训练和评测都用 `0.5*(a+v) - 0.25*abs(a-v)`，后续归一化不变 |

A 只调整原有混合视频的提示词引导。为了让 C 能独立验证，单跑 C 时，原有混合视频损失仍走旧索引，新增的全前景项单独取本类别的正确提示词。AC 同开时复用同一份正确投影。若当前批没有全前景视频，新增项为零。B、D 都不会自动打开 A。

[train.py](train.py) 负责开关、C 的损失和 D 的训练与评测调用。[模型文件](imagebind_finetune/models/imagebind_model.py) 负责接入 A、B 和 C 的提示词。四项计算函数集中在 [abcd.py](abcd.py)，没有新增可训练参数。[run_experiments.py](run_experiments.py) 负责串行调度、记录日志和汇总。

```bash
# 以下各行是独立示例，按需运行
bash run_abcd.sh --dry-run             # 只打印四条训练命令
bash run_abcd.sh A C                   # 两次独立训练
bash run_abcd.sh AC                    # 一次训练，同时开启 A、C
bash run_abcd.sh BASE                  # 四项全部关闭，复跑原模型
bash run_abcd.sh BASE A B C D          # 原版对照 + 四个单项，共五次
bash run_abcd.sh ABCD                  # 一次训练，同时开启四项
bash run_abcd.sh --epochs 10 --batch-size 16 --seed 54321
python -m unittest -v test_abcd        # CPU 单元测试，无需实际数据和权重
```

默认沿用原版 `run.sh` 的 5 轮、种子 54321、Adam 学习率 2e-5、训练与评测 batch 32、梯度裁剪 0.8、K=10、中心丢弃率 0.7、M=4 和 v1 指标。`--batch-size` 仅调整训练批量。组合命令中的空格区分不同训练任务，连写字母表示同一任务同时开启多项。

## 结果和失败恢复

每次启动建立独立的 `ExpResults/ABCD_时间戳/`。可用 `--output /data/results` 指定其他父目录。原版会保存多份完整权重，连续训练前请预留磁盘空间。

- `plan.json` 记录每一组的命令、设备设置、数据和权重路径。
- `A/console.log` 至 `D/console.log` 是每组的实时训练日志，开头可核对四个布尔开关。用 `tail -f` 跟随启动输出中显示的实际日志路径。
- 各组的 `result.json` 保存原始最佳平均分（0–1），同目录存放原版训练产生的检查点。
- `summary.csv` 每完成一组立即增加一行，给出状态、退出码、最佳轮次（从 1 开始）、百分制 Avg、Acc、Seg F1、Event F1 及对应权重文件名。Avg 来自 `result.json`，分项来自日志，可能有舍入差。原版还会保存早期权重，按汇总表中的 `checkpoint` 找最佳文件。
- 公共环境检查失败时不启动训练。某组返回错误后继续下一组，最终有失败则脚本返回非零。若只有 B 失败，修复后运行 `bash run_abcd.sh B`。若服务器在 C 中途停止，运行 `bash run_abcd.sh C D`。补跑会从预训练权重重新开始并创建新目录，保留以前的结果。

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
