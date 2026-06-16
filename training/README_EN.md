# Model Training

中文版见 [README.md](README.md)。

The two silver-medal submissions require **3 self-trained models** (the other two,
34x and mbr-v2, are public models — download directly).

| Model | Used in | Script | Base | Data | Method |
|---|---|---|---|---|---|
| byt5-large (2-stage) | 2base+1large | `byt5_large_2stage/` | google/byt5-large | Stage1: full 19k → Stage2: ≥34 | LoRA + LoRA |
| lora-mbr-v2-v2 | 4base | `lora_mbr_v2_v2/lora_finetune.py` | byt5-akkadian-mbr-v2 | ≥40 (train_high.csv) | LoRA (single) |
| lora-mbr-v6 | 4base | `lora_mbr_v6/lora_mbr_v6.py` | byt5-akkadian-mbr-v6 | ≥34 (high_score_above_34) | LoRA (single) |

All LoRA configs: `r=32, alpha=64, targets=q,k,v,o,wi,wo`. Each merges into a full
model after training.

## byt5-large 2-stage (the large model in 2base+1large)

Both stages are **LoRA fine-tuning**.

**Stage 1** — let byt5-large learn Akkadian first (full 19k data):
```bash
python byt5_large_2stage/stage1_lora_19k.py \
    --model google/byt5-large \
    --train_data all_data_deduped.csv \
    --val_data high_score_val.csv \
    --output ./byt5-large-stage1
# hyperparams: lr=1e-4, r=32, alpha=64, 3 epochs, per-sample weighting, warmup 10%
# produces ./byt5-large-stage1/merged
```

**Stage 2** — fine-tune on high-quality data (≥34):
```bash
python byt5_large_2stage/stage2_lora_high34.py \
    --model ./byt5-large-stage1/merged \
    --train_data high_score_train.csv \
    --val_data high_score_val.csv \
    --output ./lora-large-stage2
# hyperparams: lr=1e-4, r=32, alpha=64, label_smoothing=0.1, early stopping
# produces ./lora-large-stage2/merged  ← used for inference
```

## lora-mbr-v2-v2 (Model-C in 4base)

```bash
python lora_mbr_v2_v2/lora_finetune.py \
    --model ./byt5-akkadian-mbr-v2 \
    --train_data train_high.csv \
    --val_data cv_mid.csv \
    --output ./lora-mbr-v2-v2
# ≥40 data (~7k), lr=1e-4, label_smoothing=0.1
```

## lora-mbr-v6 (Model-D in 4base)

```bash
python lora_mbr_v6/lora_mbr_v6.py \
    --model ./byt5-akkadian-mbr-v6 \
    --train_data high_score_above_34.csv \
    --val_data high_score_val.csv \
    --output ./lora_mbr_v6
# ≥34 data (~9k), lr=1e-4, label_smoothing=0.1
```

## Training Data Preparation (prerequisite)

The CSV files needed for training are produced by the `../data/` pipeline. Key files:
- `all_data_deduped.csv` — all 19k with scores (`data/4_score_and_merge/count_all_data.py`)
- `high_score_above_34.csv` — ≥34 (`filter_high_score.py`)
- `high_score_train.csv` / `high_score_val.csv` — split from above_34 via `split_val.py`
  (train ≈8.5k + val 800)
- `train_high.csv` / `cv_mid.csv` — ≥40 training set / 30~40 validation set (`split_by_score.py`)

> Note: all CSV data is derived from Kaggle competition data and is NOT redistributed
> with this repo. Run the `data/` pipeline yourself to generate it.
