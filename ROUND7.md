# 第七轮 · 持续事件和背景判别

[环境配置与权重复测](README.md#服务器启动) · [启动队列](run_experiments.py) · [训练入口](train.py) · [损失计算](abcd.py) · [时序层](layers/temporal_av_attn_layer.py) · [回归测试](test_round7.py)

## 单卡启动

进入项目根目录，激活前几轮使用的 Python 环境，沿用数据和 ImageBind Huge 权重路径。在 Git 服务器副本上先运行以下命令。使用 ZIP 时直接进入解压后包含 `run_abcd.sh` 的目录。

```bash
git switch SKEL-6.3astra
git pull --ff-only origin SKEL-6.3astra
```

预览、检查环境、启动单卡串行训练分别使用以下三条命令。

```bash
bash run_abcd.sh R7A R7B R7C R7D --dry-run
bash run_abcd.sh R7A R7B R7C R7D --check
bash run_abcd.sh R7A R7B R7C R7D
```

默认使用第一张可见 GPU。若作业平台已指定 GPU，保留它设置的 `CUDA_VISIBLE_DEVICES`。如需后台运行，用下面的命令代替最后一条，避免启动两份训练。

```bash
log="round7_$(date +%Y%m%d_%H%M%S).log"
nohup bash run_abcd.sh R7A R7B R7C R7D > "$log" 2>&1 &
echo "PID=$! LOG=$log"
tail -f "$log"
```

| 顺序 | 单独运行 | 尺度 s | 同段蒸馏权重 | 前景注意力权重 |
|---|---|---:|---:|---:|
| A | `bash run_abcd.sh R7A` | 6 | 0 | 0 |
| B | `bash run_abcd.sh R7B` | 4 | 0.05 | 0 |
| C | `bash run_abcd.sh R7C` | 4 | 0 | 0.01 |
| D | `bash run_abcd.sh R7D` | 4 | 0.05 | 0.01 |

只补跑 B 和 D 时运行 `bash run_abcd.sh R7B R7D`。单字母 A、B、C、D 仍表示第一轮。需要额外的第六轮对照时单独运行 `bash run_abcd.sh AT-S4-BG`。不带组名时当前默认运行第八轮。

每组独立从 ImageBind Huge 预训练权重开始，使用同一随机种子 54321、K-Means 随机状态 42、每组 5 轮、训练和评测批大小 32、Adam 学习率 2e-5、梯度裁剪 0.8、K=10、中心丢弃率 0.7、提示词数量 4。共 20 轮，每轮按原有 `total` 和 `v1` 测试。保留测试集三项指标均值选轮的方式。四组都使用 `--exp_a --exp_t`，关闭 V、N、P。推理仅使用学生音视频特征和文本直接逐秒分类。

## 实验约束

**A 只改尺度。** 四组都在按秒归一化之后使用 `sum(w × CE(s × score, y)) / (s × sum(w))`。仅对全部 10 秒都为背景的视频设相对权重 0.75，其余所有秒为 1。R7A 使用 `--train_ce_scale 6`，B、C、D 保持 4。不要根据跨尺度的训练损失绝对值选优。

**B 在第 2 轮加入同段蒸馏。** 第 1 轮结束后才建立教师中心。根据训练标注切分标签不变的连续段，背景也单独成段。两段同类事件之间即使只隔 1 秒背景，也不共享监督。对每秒计算真类归一化得分减其余类别最高分，结果记为间隔 m。这里使用未乘分类尺度的分数。

- 目标 q 是同段其他秒的教师间隔均值，截断到 0 至 0.15，长度为 1 时取 0。先求均值再截断。
- 新增损失为 `0.05 × sum(w × 1[q>0] × relu(q − m_student)) / sum(w)`。分母覆盖整批所有秒。没有正目标时该项为零。
- 教师目标和学生打分使用的文本均停止梯度。额外监督只更新学生音视频路径。原教师分类和同秒特征蒸馏保持不变。复用模型这一次前向的特征。

**C 从第 1 轮开始监督两路时序自注意力。** 仅对连续长度至少为 2 的前景查询秒计算目标 U。段内包括自己，概率均匀分布，段外为零。对加入时间距离偏置后的实际注意力分数取 log_softmax，计算 `0.01 × mean(KL(U || attention))`，按有效查询、音视频分支和头平均。背景查询、单秒事件不参与该项。没有有效查询时损失为零。标签只用于计算监督，不注入注意力前向。

**D 合并 B 和 C。** 从第 1 轮启用 C，第 2 轮起再加 B。故第 1 轮的 R7B 与 AT-S4-BG、R7D 与 R7C 分别使用相同的目标。只跑 1 轮无法检验 B 的效果。

## 输出和复核

每次启动都会创建新的 `ExpResults/ABCD_时间戳/`。先核对 `plan.json` 中的命令和设备，再检查 `summary.csv` 的退出状态、最佳轮次及权重文件名。单组异常退出后，队列会继续后续组并在结束时返回非零状态。重新启动某组会从预训练权重开始。

各组目录内的 `console.log` 每 100 批记录一次诊断。日志下标从 0 开始，CSV 轮次从 1 开始。原有 `Train terms` 中的 KD 仍为特征蒸馏，新增项另列。

| 日志 | 记录内容 |
|---|---|
| `Run KD` | B、D 自 `[1][0]` 起。weighted 为加权后的新增损失，support 为正目标秒数 / 有同段其他秒的秒数，weak 为间隔未达标秒数 / 正目标秒数 |
| `Run attention` | C、D 自 `[0][0]` 起。weighted 为加权后的 KL，valid 为有效前景查询数 / 全部秒数 |
| `score_grad_norm`、`logit_grad_norm` | 分别为该新增项对学生归一化分数、注意力 softmax 前分数的梯度范数。只在打印批次测量，不累积到优化器梯度中 |

分母为零时计数显示 0/0，表示该批没有符合条件的样本。若整轮所有打印批次都缺少正目标，检查训练标注、教师表现和中心构建日志。

各组 `epoch_metrics.csv` 除原有字段外增加以下诊断。只统计已输出的预测，不影响选轮。

| 字段 | 含义 |
|---|---|
| `extra_transitions`、`extra_bg_fg` | 真值不变而预测切换的次数，以及其中前景与背景互换的次数 |
| `missed_transitions` | 真值发生切换而预测保持原类别的次数 |
| `full_perfect`、`pure_perfect` | 全程事件和纯背景视频中，全部秒都预测正确的视频数 |
| `full_topfg_but_missed` | 全程事件中，真类每秒都严格高于其他所有前景类，但仍有秒被判为背景的视频数 |
| `unseen_1to6_avg_pct`、`unseen_7to9_avg_pct`、`unseen_full_fg_avg_pct` | 以真实前景秒数分组的未见类视频平均分。时长分别为 1–6、7–9、10 秒 |

比较最佳轮及固定第 3、5 轮。先看 Event F1、Segment F1 和未见类全程事件表现，再核对短事件、单秒召回、真实停顿被填平的比例、纯背景表现和 `event_videos_all_bg`。多余切换减少的同时若整条漏判增加，需要检查模型是否更偏向背景。

回传时保留 `plan.json`、`summary.csv` 及各组日志、JSON、CSV、NPZ，权重可留在服务器。第七轮权重按以下方式复测，替换实际文件名。

```bash
ckpt="ExpResults/ABCD_时间戳/R7D/实际文件名.pth.tar"
python train.py --evaluate --resume "$ckpt" --snapshot_pref "$(dirname "$ckpt")/" \
  --seed 54321 --model fine_tune_baseline_v1_train_fully \
  --train_batch_size 32 --val_batch_size 32 --test_batch_size 32 \
  --test_data_type total --val_data_type total --test_strategy_type v1 \
  --num_clusters 10 --center_dropout 0.7 --manifold_token_num 4 \
  --exp_a --exp_t
```
