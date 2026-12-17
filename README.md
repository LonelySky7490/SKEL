# SKEL 6.3astra · 第二轮训练

在已经能运行第一轮实验的 CUDA 环境中，进入项目目录。**单卡**用 `bash run_abcd.sh` 顺序跑完四组。**双卡**用 `CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2`，每张卡独立训练一组实验。每组都从同一份 ImageBind Huge 权重初始化。

## 两张卡同时跑不同实验

```bash
# 使用已经配置好的数据、权重和 Python 环境。以下命令按需选用。
CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2 --dry-run
CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2 --check

# 一次启动四组，最多同时运行两组
CUDA_VISIBLE_DEVICES=0,1 nohup bash run_abcd.sh --gpus 2 > "round2_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $!

# 只同时跑指定的两组，分别使用 2 号和 5 号卡
CUDA_VISIBLE_DEVICES=2,5 bash run_abcd.sh --gpus 2 ATH AC

# 只用指定的一张卡跑 AT
CUDA_VISIBLE_DEVICES=1 bash run_abcd.sh AT
```

- 默认队列为 **AT → AH → ATH → AC**。使用 `0,1` 两张卡时，0 号卡先跑 AT，1 号卡先跑 AH。哪张卡先空闲，哪张就接 ATH，下一张空闲的卡接 AC。某组训练失败后，其他组照常运行，脚本最后返回非零退出码。
- `--gpus` 设置同时运行的实验上限，默认 1，最多 2。只指定一组时使用第一张可见卡。调度器已设置 `CUDA_VISIBLE_DEVICES` 时可直接运行 `bash run_abcd.sh --gpus 2`。未设置时默认按 0、1 的顺序选卡。脚本只管理本次启动的任务，请选择已分配给你的卡。
- 每个训练进程只看到一张卡，进程内都使用 `cuda:0`。每组独立使用完整的数据、模型和优化器，默认 batch 32、种子 54321、学习率 2e-5、5 轮。每张卡都需要能跑下原来的单卡训练。两组同时训练时会共用主机内存和磁盘带宽。
- `--check` 会检查所选卡能否分别分配 CUDA 张量，正式运行前也会自动检查。检查不加载完整模型。可见卡不足时会在启动训练前退出。单卡及双卡共用下方的数据和权重配置。

## 四组实验

| 顺序 | 单独运行 | 开关 | 与 A 相比的变化 |
|---|---|---|---|
| 1 | `bash run_abcd.sh AT` | `--exp_a --exp_t` | 在音频和视觉自注意力中加入时间距离偏置 |
| 2 | `bash run_abcd.sh AH` | `--exp_a --exp_h` | 全程标签一致的视频加权最难的两秒 |
| 3 | `bash run_abcd.sh ATH` | `--exp_a --exp_t --exp_h` | 同时启用上述两项 |
| 4 | `bash run_abcd.sh AC` | `--exp_a --exp_c` | 全前景视频参与提示词引导，沿用 0.25 系数 |

- **A** 沿用[第一轮的提示词索引修正](abcd.py#L7)。四组都开启 A，均使用原融合方式，B 和 D 默认关闭。
- **T** 启用[原时序层的距离偏置](layers/temporal_av_attn_layer.py#L11)，初始值 `gamma=0.6`、`bias=0.2`，仍然可学习。局部掩码保持关闭。训练与评测使用同样的时序计算。单独加载权重评测时也要给 AT、ATH 传入 `--exp_t`。
- **H** 仅改[训练分类损失](abcd.py#L51)。对全前景和全背景视频，按“最强错误类得分减真类得分”取最大的两秒，计算 `0.85 × 十秒平均交叉熵 + 0.15 × 两秒平均交叉熵`。有前景也有背景的视频保留十秒平均交叉熵。评测不使用标签加权。
- **C** 沿用[全前景提示词拉近项](abcd.py#L34)。AC 共用正确的类别投影，内部系数 0.25，外层权重 0.1071。本轮没有使用备选的 0.10。

## 运行方法

在服务器上沿用第一次训练的数据和权重路径。默认数据为项目内的 `ovave_dataset_preprocessed`，权重依次查找 `/home/liuchi/OV-AVEL/checkpoint/imagebind_huge.pth`、`./.checkpoints/imagebind_huge.pth`。已配置好路径时无需再次设置。依赖版本见 [pip-requirements.txt](pip-requirements.txt)。

```bash
# 使用其他位置时，把示例路径替换为本机路径
export SKEL_DATA_DIR="/data/ovave_dataset_preprocessed"
export SKEL_IMAGEBIND="/data/checkpoint/imagebind_huge.pth"
export CUDA_VISIBLE_DEVICES=0

# 查看四组的真实命令，随后检查目录、依赖、权重文件及 CUDA
bash run_abcd.sh --dry-run
bash run_abcd.sh --check

# 后台连续训练四组
nohup bash run_abcd.sh > "round2_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $!
```

数据目录下应有 `train/audio`、`train/video`、`test/audio`、`test/video`。检查只确认输入目录和权重文件存在，不扫描全部样本。支持 `--data-dir` 和 `--weights`，命令行参数优先。相对路径以本项目目录为准。可通过 `PYTHON=/path/to/env/bin/python bash run_abcd.sh` 指定解释器。

```bash
# 以下命令各自独立，按需使用
bash run_abcd.sh AT AH        # 连续训练前两组
bash run_abcd.sh ATH AC       # 只跑后两组
bash run_abcd.sh A            # 复跑本轮的 A 对照
bash run_abcd.sh BASE         # 关闭所有实验开关
bash run_abcd.sh A B C D      # 明确复跑第一轮的四个单项
python -m unittest -v test_abcd test_parallel  # 含独立进程调度测试，无需显卡
```

默认仍为种子 54321、K-Means 随机状态 42、5 轮、Adam 学习率 2e-5、训练和评测 batch 32、梯度裁剪 0.8、K=10、中心丢弃率 0.7、M=4。训练脚本保持 v1 和 total 评测，仍按 test 上 Acc、片段 F1、事件 F1 的平均分选最佳轮。报告分数时应注明这种选轮方式。旧版 `bash run.sh` 仍是原模型单次训练入口。

## 输出与补跑

每次启动建立独立的 `ExpResults/ABCD_时间戳/`。目录前缀延续第一轮，组名分别为 `AT/`、`AH/`、`ATH/`、`AC/`。可用 `--output` 更换父目录。原版会保存多份完整权重，请预留磁盘空间。

| 文件 | 用途 |
|---|---|
| `plan.json` | 每组命令、所选卡号、数据和权重路径。每组启动后更新 `gpu_by_experiment`，记录实际卡号 |
| `summary.csv` | 按完成顺序写入组名、卡号 `gpu`、状态、退出码、最佳轮次、百分制 Avg 与分项、对应权重文件名 |
| 各组的 `console.log`、`result.json` | 完整日志与原始最佳分数（0–1）。优先按汇总表找权重，早期额外保存的权重也可能带有 best 字样 |
| 各组的 `epoch_metrics.csv` | 每轮一行，轮次从 1 开始，保留未四舍五入的总体指标，并记录下列诊断数据 |
| 各组的 `predictions_01.npz` 等 | 每轮的 `vid_name`、`cls_type`、逐秒 `pred` 和 `truth`、`bg_id`、前两名分差 `top2_gap`、逐视频 `seg_f1` 与 `event_f1`。用 `numpy.load(path, allow_pickle=False)` 读取 |

[逐轮诊断](utils/epoch_report.py) 仅记录已有评测的结果，不增加模型前向、不修改预测或参与选轮。总分继续使用原版聚合方式。Seen 和 Unseen 根据视频 ID 关联 `close/open`，在相同的 68 类候选中按视频等权统计。带 `_pct` 的列为百分制，无有效样本的诊断项留空。

- `fg_one_second_holes` 统计同一真实前景段内，前后两秒正确、中间一秒错误的次数。
- `pure_bg_false_alarm_pct` 统计全背景视频中出现过前景误报的视频比例。
- `singleton_recall_pct` 统计仅持续一秒的真实事件中，在该秒命中正确类别的比例，包含首尾。
- `one_second_pause_filled_pct` 统计同一类两段前景之间的一秒停顿被填平的比例，要求停顿前后都命中真实类别。

公共环境检查失败时不启动训练。某组返回错误后队列继续，最终有失败则脚本返回非零。仅 AH 失败时运行 `bash run_abcd.sh AH`。补跑会重启该组并另建目录，保留以前的日志和模型。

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
