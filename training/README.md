# 模型训练

两份银牌提交共需自训 **3 个模型**（另两个 34x、mbr-v2 是公开模型，直接下载）。

| 模型 | 用于 | 脚本 | 基座 | 训练数据 | 方式 |
|---|---|---|---|---|---|
| byt5-large (两阶段) | 2base+1large | `byt5_large_2stage/` | google/byt5-large | 阶段1: 全部19k → 阶段2: ≥34分 | LoRA + LoRA |
| lora-mbr-v2-v2 | 4base | `lora_mbr_v2_v2/lora_finetune.py` | byt5-akkadian-mbr-v2 | ≥40分 (train_high.csv) | LoRA (单阶段) |
| lora-mbr-v6 | 4base | `lora_mbr_v6/lora_mbr_v6.py` | byt5-akkadian-mbr-v6 | ≥34分 (high_score_above_34) | LoRA (单阶段) |

所有 LoRA 配置统一: `r=32, alpha=64, targets=q,k,v,o,wi,wo`，训练完自动 merge 成完整模型。

## byt5-large 两阶段（2base+1large 的 large 模型）

两个阶段**都是 LoRA 微调**。

**阶段1** — 让 byt5-large 先学会阿卡德语（全部19k数据）:
```bash
python byt5_large_2stage/stage1_lora_19k.py \
    --model google/byt5-large \
    --train_data all_data_deduped.csv \
    --val_data high_score_val.csv \
    --output ./byt5-large-stage1
# 超参: lr=1e-4, r=32, alpha=64, 3 epoch, per-sample 加权, warmup 10%
# 产出 ./byt5-large-stage1/merged
```

**阶段2** — 用高质量数据（≥34分）精调:
```bash
python byt5_large_2stage/stage2_lora_high34.py \
    --model ./byt5-large-stage1/merged \
    --train_data high_score_train.csv \
    --val_data high_score_val.csv \
    --output ./lora-large-stage2
# 超参: lr=1e-4, r=32, alpha=64, label_smoothing=0.1, early stopping
# 产出 ./lora-large-stage2/merged  ← 推理用
```

## lora-mbr-v2-v2（4base 的 Model-C）

```bash
python lora_mbr_v2_v2/lora_finetune.py \
    --model ./byt5-akkadian-mbr-v2 \
    --train_data train_high.csv \
    --val_data cv_mid.csv \
    --output ./lora-mbr-v2-v2
# ≥40分数据(~7k), lr=1e-4, label_smoothing=0.1
```

## lora-mbr-v6（4base 的 Model-D）

```bash
python lora_mbr_v6/lora_mbr_v6.py \
    --model ./byt5-akkadian-mbr-v6 \
    --train_data high_score_above_34.csv \
    --val_data high_score_val.csv \
    --output ./lora_mbr_v6
# ≥34分数据(~9k), lr=1e-4, label_smoothing=0.1
```

## 训练数据准备（前置）

训练所需的数据文件由 `../data/` 流程生成，关键文件:
- `all_data_deduped.csv` — 全部19k带分数（`data/4_score_and_merge/count_all_data.py`）
- `high_score_above_34.csv` — ≥34分（`filter_high_score.py`）
- `high_score_train.csv` / `high_score_val.csv` — 由 `split_val.py` 从 above_34 切出（train≈8.5k + val 800）
- `train_high.csv` / `cv_mid.csv` — ≥40分训练集 / 30~40分验证集（`data/4_score_and_merge/split_by_score.py`）

> 注: 所有 CSV 数据均来自 Kaggle 比赛数据加工，不随仓库分发，需自行运行 data/ 流程生成。
