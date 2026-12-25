# SKEL 6.3astra · 第九轮十组单卡实验

激活原有训练环境，在本项目根目录运行 **`bash run_abcd.sh`**。默认顺序为 **R9D → R9A → R9B → R9C → R9G → R9H → R9J → R9E → R9I → R9F**。使用第一张可见 GPU，一次只运行一个实验。每组从 ImageBind Huge 权重独立启动，训练 5 轮，共 50 个训练轮次。组间不复用优化器、中心库或训练状态。

[第九轮原理与验收](ROUND9.md) · [队列](run_experiments.py) · [训练入口](train.py) · [训练改动](round9.py) · [第八轮](ROUND8.md) · [第七轮](ROUND7.md) · [第六轮](ROUND6.md) · [第五轮](ROUND5.md) · [第四轮](ROUND4.md) · [第三轮](ROUND3.md)

## 服务器启动

若使用 Git，在服务器仓库根目录切换并更新分支。若使用压缩包，进入新解压目录 `SKEL_6.3astra_ABCD`，跳过这一步。

```bash
git switch SKEL-6.3astra
git pull --ff-only origin SKEL-6.3astra
```

以下示例沿用此前服务器的路径。数据和预训练权重沿用原文件，换机器时按实际路径修改。`PYTHON` 可指定原环境的解释器。

```bash
export SKEL_DATA_DIR="/home/liuchi/OV-AVEL/ovave_dataset_preprocessed"
export SKEL_IMAGEBIND="/home/liuchi/OV-AVEL/checkpoint/imagebind_huge.pth"
bash run_abcd.sh --dry-run
bash run_abcd.sh --check
```

`--dry-run` 只打印命令。核对队列有十条、GPU 只有一张、均有 `--exp_a --exp_t --train_ce_scale 4 --pure_bg_weight 0.75` 和独立的 `--round9` 组名。`--check` 检查路径、训练依赖导入和 CUDA 分配，不加载完整模型或音视频。也可以传 `--data-dir` 和 `--weights`。原环境需要保留 train、val、test 数据及项目内标注文件。

### 连续训练十组

前台执行下面一条命令。集群已分配 GPU 时保留当前可见设备设置。若手动使用空闲的第二张卡，可执行 `CUDA_VISIBLE_DEVICES=1 bash run_abcd.sh`。

```bash
bash run_abcd.sh
```

需要退出终端时可改为后台启动。只选一种启动方式，避免重复训练。

```bash
log="round9_$(date +%Y%m%d_%H%M%S).log"
nohup bash run_abcd.sh > "$log" 2>&1 &
echo "PID=$! LOG=$log"
tail -f "$log"
```

按第八轮每组约 191 分钟估算，十组约 31 小时 50 分钟，另有 R9D 两次额外评测和 R9F 额外时序计算，单卡可预留约 **33–35 小时**。用时取决于实际设备与 I/O。若一份完整权重约 4.92 GB，按每组最多五份计算，十组最多约 246 GB。建议为新结果预留约 260 GB 或更多可用空间。`--output /path/to/results` 可以更换输出父目录。

### 单组训练

每一行都是独立命令。使用完整组名，单字母 A、B、C、D 仍然表示第一轮。

| 命令 | 实验 | 生效轮次 |
|---|---|---|
| `bash run_abcd.sh R9A` | 教师训练时修正背景，学生评测不用修正 | E2–E5 |
| `bash run_abcd.sh R9B` | 短期困难背景提示引导 | E2–E3 |
| `bash run_abcd.sh R9C` | 同时检验 A 和 B | E2–E3 两项，E4–E5 仅 A |
| `bash run_abcd.sh R9D` | 参数平均，同次记录原始基线 | E3 开始累计，E4 起用平均权重评测 |
| `bash run_abcd.sh R9E` | 学生逐视频软 Dice 覆盖损失 | E2–E5 |
| `bash run_abcd.sh R9F` | 局部遮挡后恢复教师表示 | E2–E5 |
| `bash run_abcd.sh R9G` | 目标与背景分差监督，原 TGT | E2–E5 |
| `bash run_abcd.sh R9H` | 教师筛选分差监督，原 TGT-KD | E2–E5 |
| `bash run_abcd.sh R9I` | 音画互选同片困难背景 | E2–E5 |
| `bash run_abcd.sh R9J` | 片内三个竞争前景类 | E2–E5 |

单组和队列使用相同训练参数。每次训练创建新的时间戳目录。若一组报错退出，队列继续剩余组，最后以非零状态报告失败。按实际完成情况指定待补组，重新训练从第 1 轮开始。

```bash
bash run_abcd.sh R9I R9F               # 按给定顺序补跑
bash run_abcd.sh AT-S4-BG             # 独立重跑第六轮基线
bash run_abcd.sh R8B R8D R8C R8A R8E # 第八轮
bash run_abcd.sh R7A R7B R7C R7D     # 第七轮
```

## 输出与复测

结果默认写入 `ExpResults/ABCD_时间戳/`。按训练时打印的 `Results` 路径查找。

| 文件 | 用途 |
|---|---|
| `plan.json` | 实际启动命令、输入路径和 GPU 分配 |
| `summary.csv` | 各组成功状态、最佳轮次、百分制分项及最佳文件名，每完成一组更新一次 |
| `R9*/console.log`、`result.json` | 训练日志及未舍入的最佳 Avg（0–1） |
| `R9*/epoch_metrics.csv`、`predictions_XX.npz` | 逐轮指标及逐秒证据，含前景第一类别 `top_fg_id` |
| `R9D/D-raw/` | 对照的五轮指标与预测，不参与 D 组选轮，不另存完整基线模型 |

复测时把 `run` 换成包含 `summary.csv` 的真实运行目录。在同一服务器环境中任选一组执行，只加载其最佳模型。单组训练产生的运行目录也可使用。

```bash
run="ExpResults/ABCD_实际时间戳"
bash run_abcd.sh R9A --evaluate "$run"
bash run_abcd.sh R9B --evaluate "$run"
bash run_abcd.sh R9C --evaluate "$run"
bash run_abcd.sh R9D --evaluate "$run"
bash run_abcd.sh R9E --evaluate "$run"
bash run_abcd.sh R9F --evaluate "$run"
bash run_abcd.sh R9G --evaluate "$run"
bash run_abcd.sh R9H --evaluate "$run"
bash run_abcd.sh R9I --evaluate "$run"
bash run_abcd.sh R9J --evaluate "$run"
```

也可以直接指定保留的模型文件，保留文件名中的组别和轮次。R9D 存的是当时实际评测的完整权重，复测无需其他轮的文件，也不再次平均。复测结果打印到终端和独立的 Eval 日志，原训练汇总与逐秒文件保持不变。

```bash
bash run_abcd.sh R9D --evaluate "$run/R9D/task_FullySupervised_best_model_实际时间戳_R9D_epoch04.pth.tar"
```

沿用种子 54321、K-Means 随机状态 42、Adam 初始学习率 2e-5、批大小 32、梯度裁剪 0.8、K=10、中心丢弃率 0.7、提示词 M=4。继续按原 total / v1 流程，每轮在测试集评测，取 Acc、Segment F1 和 Event F1 的平均值选最佳轮。前两轮可能另存权重。分析日志时以 `summary.csv` 的最佳文件名为准。回传结果请保留 CSV、JSON、日志及 NPZ，完整权重可留在服务器复测。

开发测试可执行 `python -m unittest -v test_*.py`。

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
