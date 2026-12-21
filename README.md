# SKEL 6.3astra · 第五轮单卡实验

**在原服务器环境中执行 `bash run_abcd.sh`，依次训练 ATDIV → ATFG → ATCL → ATMASK。** 每组从同一份 ImageBind Huge 预训练权重独立开始。默认单卡、每组 5 个 epoch，一共 20 个 epoch。每组只在 AT 上改变一处训练细节。

四组都保留按类别取提示词的 A 和时间距离偏置 T。训练和推理均关闭 V、N、P。评测沿用 AT 的学生特征与类别文本相似度，直接逐秒分类。没有额外网络、额外推理步骤或新损失项。

| 顺序 | 单独运行 | 论文位置 | 唯一改动 |
|---|---|---|---|
| 1 | `bash run_abcd.sh ATDIV` | PSE，式（5）–（6） | 在文本编码后计算提示词多样性损失 |
| 2 | `bash run_abcd.sh ATFG` | SSCL，式（10）–（11） | K-Means 只使用 46 个训练前景类，分类仍保留背景 |
| 3 | `bash run_abcd.sh ATCL` | SSCL，式（12） | 用时序学生特征计算原中心损失 |
| 4 | `bash run_abcd.sh ATMASK` | TSLS，式（13）–（16） | 仅在保留中心的前景位置注入教师增量 |

[第五轮设计、对照和判读](ROUND5.md) · [第四轮存档](ROUND4.md) · [第三轮存档](ROUND3.md) · [队列](run_experiments.py) · [训练入口](train.py)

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

第一条预览四条命令。第二条检查依赖、数据目录、权重路径和 CUDA 分配，不读取整个数据集或加载完整权重。第三条开始训练。预览时确认队列为 `ATDIV -> ATFG -> ATCL -> ATMASK`，只有一个 GPU 位置，每条命令有 `--exp_a --exp_t` 和一个新开关。

需要退出终端时，可用下面的后台命令代替第三条，避免重复启动。

```bash
log="round5_$(date +%Y%m%d_%H%M%S).log"
nohup bash run_abcd.sh > "$log" 2>&1 &
echo "PID=$! LOG=$log"
tail -f "$log"
```

默认使用首张可见卡。作业平台已分配 GPU 时保留环境变量。自行指定空闲卡时可用 `CUDA_VISIBLE_DEVICES=0 bash run_abcd.sh`。总日志记录队列进度，每组的训练细节在自己的 `console.log`。按 Ctrl+C 结束 `tail` 不会终止后台任务。

### 单独训练与历史对照

```bash
bash run_abcd.sh ATCL                  # 单跑第三组
bash run_abcd.sh ATFG ATMASK           # 按给定顺序补跑两组
bash run_abcd.sh AT                    # 单独重跑本轮共同对照
bash run_abcd.sh ATCL --seed 54322     # 单独更换种子
bash run_abcd.sh ATVN ATVNE ATVNS ATVNP  # 第四轮
bash run_abcd.sh ATC10 ATLR ATV ATX    # 第三轮
bash run_abcd.sh AT AH ATH AC          # 第二轮
bash run_abcd.sh A B C D               # 第一轮
bash run_abcd.sh BASE                  # 原始设置
```

默认不附加 AT 对照或额外种子。旧版多卡独立队列仍可显式用 `--gpus 2` 启用。原仓库 `run.sh` 保持不变。

四组沿用种子 54321、K-Means 随机状态 42、Adam 初始学习率 2e-5、批大小 32、梯度裁剪 0.8、K=10、中心丢弃率 0.7、M=4。默认 5 轮内学习率不变。论文原文写的是 10 轮，本次继续使用前几轮实验的 5 轮预算。ATFG、ATCL 和 ATMASK 从第 2 轮开始影响梯度，第 1 轮结束后才有可用中心。`--epochs 1` 只能检查启动流程。

## 输出与复测

每次启动新建 `ExpResults/ABCD_时间戳/`。`--output` 可指定父目录。每组拥有独立目录。若某组训练进程报错退出，后面的组继续运行，队列最终返回非零状态。再次启动会创建新目录并从预训练权重开始。每组最多保存 5 份权重，若单份仍约 4.92 GB，建议预留至少 100 GB 可用空间。

| 文件 | 内容 |
|---|---|
| `plan.json` | 各组完整命令、路径、GPU 分配 |
| `summary.csv` | 退出状态、最佳轮次、百分制 Avg 和对应分项、权重文件名 |
| 各组 `console.log`、`result.json` | 训练日志和未舍入最佳结果（0–1） |
| 各组 `epoch_metrics.csv` | 逐轮总分、Seen / Unseen、前景漏判、背景误报等 |
| 各组 `predictions_01.npz` 等 | 视频 ID、类别划分、逐秒预测和真值、分数差及 F1 |

评测继续使用 `total` 和 `v1`，每轮按测试集 Acc、Segment F1、Event F1 的均值选最佳权重。前两轮可能额外保存权重，请按 `summary.csv` 取对应文件。汇报时注明选轮方式，建议同时看固定末轮。回传 CSV、JSON、日志和 NPZ 即可，权重留在服务器。

四组新改动都只作用于训练。复测任一第五轮权重时使用共同的 AT 开关。将下面的 `ckpt` 换成实际文件。

```bash
ckpt="ExpResults/ABCD_时间戳/ATCL/实际文件名.pth.tar"
python train.py --evaluate --resume "$ckpt" --snapshot_pref "$(dirname "$ckpt")/" \
  --seed 54321 --model fine_tune_baseline_v1_train_fully \
  --train_batch_size 32 --val_batch_size 32 --test_batch_size 32 \
  --test_data_type total --val_data_type total --test_strategy_type v1 \
  --num_clusters 10 --center_dropout 0.7 --manifold_token_num 4 \
  --exp_a --exp_t
```

复测沿用原环境和数据路径，日志写入权重目录。旧版第四轮权重的推理开关见 [第四轮文档](ROUND4.md)。开发测试可运行 `python -m unittest -v test_abcd test_round3 test_round4 test_parallel test_round5`。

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
