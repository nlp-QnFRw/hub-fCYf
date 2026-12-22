---
name: roberta-sentence-classification
description: Fine-tune the local roberta checkpoint for single-sentence text classification with modelscope nlp-base-trainer. Use when training, evaluating, or comparing pooling and loss variants in this repo. Do not use for unrelated PyTorch projects.
---

# RoBERTa 单句文本分类

适用于本仓库 `week06/` 下的分类实验：本地 `roberta/` 基座 + `nlp-base-trainer`。

## 前置检查

- 工作目录必须是项目根 `f:\flm\hub-fCYf\樊黎明`，否则相对路径找不到模型或数据。
- 版本必须是 `modelscope 1.40.3` / `transformers 4.57.6` / `tokenizers 0.22.2`。transformers 5.x 会报 `SbertConfig object has no attribute is_decoder`。
- Windows 上 `workers_per_gpu` 必须为 0，脚本已写死。

## 数据格式

一行一条 JSON，字段 `text` 与 `label`：

```json
{"text": "人工智能大模型文心正式开源", "label": "科技"}
```

- 类别列表从 `label` 自动去重推导，增删类别不用改代码。
- train 与 dev 不能有重复句子，否则指标虚高。

## 训练命令

```powershell
python week06\train_cls.py --epochs 2 --batch 4
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--model_dir` | `week06/roberta` | 基座目录 |
| `--train_file/--dev_file` | `week06/train.jsonl` 等 | 数据路径 |
| `--epochs` | 3 | CPU 上一轮约 22 分钟 |
| `--batch` | 4 | 14.8GB 内存的上限 |
| `--lr` | 2e-5 | |
| `--max_length` | 128 | |
| `--limit` | 0 | 取前 N 条做冒烟 |
| `--seed` | 42 | 对比实验必须换 seed |
| `--work_dir` | `week06/output_cls` | 产物目录 |

## 三个不能改的配置

1. `cfg.train.dataloader.workers_per_gpu = 0`，非 0 会让脚本在 Windows 上被重复执行。
2. `BestCkptSaverHook.restore_best = False`。torch >= 2.6 默认 `weights_only=True`，读 `trainer_state.pth` 会抛 `UnpicklingError`；最佳权重仍会落在 `output_best/`。
3. `lr_scheduler.total_iters = 步数 × epochs`，否则线性衰减会提前归零。

## 池化

`--pool` 取值 `cls`（默认）/ `mean` / `max` / `cls_mean`。

- `cls`：`outputs[1]`，即 CLS 过 pooler（Dense 1024→1024 + Tanh）。
- `mean` / `max`：基于 `outputs[0]`，需按 `attention_mask` 屏蔽 padding。
- `cls_mean`：拼接后 2048→1024 投影，**投影层必须在 `__init__` 里创建**，延迟创建会导致优化器收集不到参数。

## 损失与对抗

| 开关 | 默认 | 说明 |
|---|---|---|
| `--label_smoothing` | 0 | 覆盖 `compute_loss`，替换其中的 `CrossEntropyLoss` |
| `--focal_gamma` | 0 | 同一个注入点，`(1-p_t)^gamma * CE` |
| `--fgm` | 0 | 对抗训练，值为 eps |

`SbertForSequenceClassification.compute_loss` 里的损失函数是局部变量，没有 `self.loss_fct` 可换，只能整体覆盖该方法，并保留返回的 `AttentionTextClassificationModelOutput` 结构。

模型自带的 `adv_grad_factor` 是对称 KL 扰动，不是标准 FGM，不要拿它冒充 FGM。

### FGM 两个坑

1. 注入点：OptimizerHook 的 `after_train_iter`。hooks 在 `trainer.train()` 里才构建，`build_trainer` 返回时 `trainer._hooks` 是空的，替换实例会失败；正确做法是补丁类方法。
2. 归一化必须用全局范数：

```python
norm = torch.norm(p.grad)
r_at = eps * p.grad / norm
```

写成 `torch.norm(p.grad, dim=1, keepdim=True)` 会让每一行 token 嵌入都被推满 eps，总扰动放大两个数量级，结果不可信。

### Focal 的读指标陷阱

Focal loss 的数值被 `(1-p_t)^gamma` 系统性压小，**不能和交叉熵的 loss 直接比大小**，只能比 accuracy / macro-F1。

## 结果记录

追加到 `week06/train_cls_results.csv`，列顺序：

```
配置, 基座模型, 参数量, 类别数, 训练集, 验证集, epochs, batch, lr,
max_length, 设备, epoch, 训练平均loss, accuracy, micro_f1, macro_f1, f1, 耗时秒
```

指标从 `output_dir/*.log.json` 解析：`mode=eval` 行取四项指标，`mode=train` 行取 loss 均值，累加 `iter_time`（>3000 秒视为休眠，剔除）。

## 实验纪律

- 单 seed 的差异小于 2pp 不可下结论，同一配置至少跑 3 个 seed，报告均值 ± 标准差。
- 每轮会生成 1.21GB 模型和 2.43GB trainer_state，跑多组前先确认磁盘余量，必要时删 `epoch_*.pth` 与 `*_trainer_state.pth`，保留 `output/` 和 `output_best/`。

## 已知结论（data_hard2，15% 结构性噪声）

| 配置 | macro-F1 | 相对基线 |
|---|---|---|
| CLS 基线（3 seed） | 0.7737 ± 0.0122 | — |
| CLS + LS | 0.7679 | −0.58pp |
| CLS + FGM+LS | 0.7537 | −2.00pp |
| CLS + Focal | 0.7443 | −2.94pp |
| CLS + FGM（逐行归一化，待复验） | 0.7434 | −3.03pp |

Focal 变差的原因是难样本≈错标样本；FGM 的结果因归一化实现有偏差，需用全局范数重跑后才能下结论。

## 常见错误

| 报错 | 原因 |
|---|---|
| `FileNotFoundError` | cwd 不是项目根，或没传数据路径 |
| `SbertConfig ... is_decoder` | transformers 版本过高 |
| `UnpicklingError ... weights_only` | 未关 `restore_best` |
| `No space left on device` | 检查点占满磁盘，清理 `epoch_*.pth` |
| `未找到 OptimizerHook` | hooks 未构建，应补丁类方法而非替换实例 |
