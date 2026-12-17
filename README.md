# SKEL 6.3astra · 第二轮训练

在已经能运行第一轮实验的 CUDA 环境中，进入项目目录。单卡执行 **`bash run_abcd.sh`**，单机双卡执行 **`CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2`**。两种模式都按 **AT → AH → ATH → AC** 依次独立训练，每组都从同一份 ImageBind Huge 权重初始化。

## 单卡与双卡

双卡使用 PyTorch DDP。两张卡同时训练同一组实验，每步同步梯度，完成这一组后再开始下一组。脚本内部调用当前 Python 环境的 `torch.distributed.run`，只需启动一次脚本。已有数据和权重路径可直接沿用，首次配置见下方运行方法。

```bash
# 单卡，默认使用第一张可见卡
bash run_abcd.sh                       # 四组顺序跑
CUDA_VISIBLE_DEVICES=1 bash run_abcd.sh ATH    # 指定一张卡，只跑 ATH

# 双卡，以下命令各自独立
CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2 --check
CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2 AT
CUDA_VISIBLE_DEVICES=0,1 bash run_abcd.sh --gpus 2 ATH AC
CUDA_VISIBLE_DEVICES=0,1 nohup bash run_abcd.sh --gpus 2 > "round2_ddp_$(date +%Y%m%d_%H%M%S).log" 2>&1 &
echo $!
```

- 若调度器已分配两卡并设置 `CUDA_VISIBLE_DEVICES`，直接执行 `bash run_abcd.sh --gpus 2`。手动选卡时可将示例中的 `0,1` 改成实际卡号。单卡默认 `--gpus 1`。只设置两张卡可见时，仍需传 `--gpus 2` 才会启用并行。
- `--check` 会检查可见卡数，双卡还会启动两个进程做一次 NCCL 求和通信。看到 `NCCL all-reduce OK` 表示通信成功。正式训练前自动执行同样的检查，检查失败会退出。检查不加载大模型，不能保证训练时的显存一定够用。每卡都需要容纳一份模型。
- `--batch-size` 表示全局训练批量，默认 32，双卡各 16，学习率保持 2e-5。双卡要求全局批量和训练集样本数为偶数。原训练集 13,182 条，每轮 412 步，最后一步每卡 15 条。训练数据每轮重新打乱，两卡分别取不同的视频，各自使用完整的文本类别表。
- 基础种子仍为 54321，K-Means 仍用 42。双卡模型初始化使用同一基础种子，训练时各卡的 CUDA 随机流使用基础种子加进程序号，避免两卡重复使用相同的 dropout 掩码。分布式采样顺序和浮点求和顺序也可能影响结果。比较不同实验时建议固定卡数。
- 混合视频、全前景视频和聚类损失按两卡合计的有效数量归一化。主进程计算并分发聚类中心。评测按原顺序恢复每批 32 条，最后一批 28 条，继续按原规则计算总分和选轮。只有主进程写入结果和权重，权重可以直接在单卡与双卡间加载。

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
python -m unittest -v test_abcd test_parallel  # 含本机双进程 Gloo 测试，无需显卡
```

默认仍为种子 54321、K-Means 随机状态 42、5 轮、Adam 学习率 2e-5、训练和评测 batch 32、梯度裁剪 0.8、K=10、中心丢弃率 0.7、M=4。训练脚本保持 v1 和 total 评测，仍按 test 上 Acc、片段 F1、事件 F1 的平均分选最佳轮。报告分数时应注明这种选轮方式。旧版 `bash run.sh` 仍是原模型单次训练入口。

## 输出与补跑

每次启动建立独立的 `ExpResults/ABCD_时间戳/`。目录前缀延续第一轮，组名分别为 `AT/`、`AH/`、`ATH/`、`AC/`。可用 `--output` 更换父目录。原版会保存多份完整权重，请预留磁盘空间。

| 文件 | 用途 |
|---|---|
| `plan.json` | 每组的实际命令、可见设备、卡数、全局与单卡训练批量、数据和权重路径 |
| `summary.csv` | 每组完成后立即写入状态、退出码、最佳轮次、百分制 Avg 与分项、对应权重文件名 |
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
