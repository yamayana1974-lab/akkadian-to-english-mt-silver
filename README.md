# 🥈 Akkadian → English Translation — Silver Medal Solution (Top 4.4%)

[![Smoke Check](https://github.com/yamayana1974-lab/akkadian-to-english-mt-silver/actions/workflows/smoke.yml/badge.svg)](https://github.com/yamayana1974-lab/akkadian-to-english-mt-silver/actions/workflows/smoke.yml)

Kaggle Competition: [Deep Past Initiative — Machine Translation](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)

Translating ancient Mesopotamian Akkadian (cuneiform transliteration) into English.
This repo contains my full silver-medal solution:
**data construction → LoRA fine-tuning → multi-model ensemble + MBR decoding**.

中文版见 [README_CN.md](README_CN.md)。

## Final Results

| Submission | Models | LB Score | Result |
|---|---|---|---|
| 🏆 4 × ByT5-base ensemble (selected) | 34x + mbr-v2 + lora-mbr-v2-v2 + lora-mbr-v6 | 36.1 | Silver |
| 2 base + 1 large ensemble | byt5-large + 34x + mbr-v2 | 36.0 | — |

Metric: `geo_mean(BLEU, chrF++)`.

## Interview Highlights

- **Turned document-level data into sentence-level MT training data**: built a ~19k-pair
  corpus from official documents, OARE sentence metadata, published texts, and academic
  OCR publications using LLM-assisted segmentation, alignment, scoring, and deduplication.
- **Matched the model choice to the linguistic domain**: used ByT5 byte-level modeling to
  handle Akkadian transliteration diacritics and special signs without relying on subword
  vocabulary coverage.
- **Improved generation with objective-aligned decoding**: pooled candidates across models
  and selected outputs with MBR scoring based on the competition metric
  `geo_mean(sentence-BLEU, chrF++)`.
- **Made the solution fit Kaggle constraints**: scheduled a 4-model ensemble across dual T4
  GPUs and finished within the runtime budget (~6h actual).
- **Packaged the release responsibly**: open-sourced code and documentation while excluding
  Kaggle data, derived datasets, model weights, and API keys; CI smoke checks guard this.

## Overview

```
┌─────────────┐     ┌──────────────┐     ┌────────────────────┐
│ Data Build  │ ──> │  LoRA Tune   │ ──> │ Ensemble + MBR     │
│ (~19k pairs)│     │  (3 models)  │     │ (dual T4, ~6h)     │
└─────────────┘     └──────────────┘     └────────────────────┘
```

Why **ByT5**: byte-level tokenization natively handles the many diacritics
(š, ṣ, ṭ, etc.) and special characters in Akkadian transliteration, without
relying on subword vocabulary coverage.

### 1. Data Construction (~19k sentence pairs)

The competition only provides document-level data. The core effort is turning it
into high-quality sentence-level parallel data. Three data sources are merged:

```
official train.csv (document-level)
  └─ DeepSeek-R1 sentence splitting ──┐
Sentences_Oare + published_texts      │
  └─ sentence-level alignment ────────┤─ model scoring (geo_mean) → merge & dedup → 19k
publications.csv (academic OCR)        │
  └─ rule filtering + LLM extraction ──┘
```

Scoring: translate each source sentence with two public ByT5 models, compute
`geo_mean(BLEU, chrF++)` against ground truth, take the higher score as the quality
score, then stratify by score (≥40 / ≥34 / 30~40).

See [`data/README_EN.md`](data/README_EN.md).

### 2. LoRA Fine-tuning (3 self-trained models)

| Model | Used in | Base | Data | Method |
|---|---|---|---|---|
| byt5-large | 2base+1large | google/byt5-large | Stage1: full 19k → Stage2: ≥34 | LoRA + LoRA |
| lora-mbr-v2-v2 | 4base | byt5-akkadian-mbr-v2 | ≥40 (~7k) | LoRA |
| lora-mbr-v6 | 4base | byt5-akkadian-mbr-v6 | ≥34 (~9k) | LoRA |

Unified LoRA config: `r=32, alpha=64, targets=q,k,v,o,wi,wo`.
See [`training/README_EN.md`](training/README_EN.md).

### 3. Ensemble + MBR Decoding

Each model generates ~12 candidates via beam search + multi-temperature sampling.
Candidates from all models are pooled (cap=48), scored pairwise with
`geo_mean(sentence-BLEU, chrF++)`, and the highest-average candidate is selected.
Dual T4 GPUs run in parallel rounds, finishing within 6h.
See [`inference/README_EN.md`](inference/README_EN.md).

## Repository Structure

```
.
├── data/         # Data construction pipeline (4 stages)
├── training/     # LoRA training scripts for 3 models
├── inference/    # Ensemble inference for both submissions
└── requirements.txt
```

## Environment

```
Python 3.10+
PyTorch 2.x
transformers, peft, sacrebleu, optimum, sentencepiece, pandas, numpy, tqdm, openai
Inference runs on Kaggle Notebook dual T4 (16GB×2)
```

```bash
pip install -r requirements.txt
```

## Getting the Data

⚠️ **This repo contains NO competition data.** The raw competition data and all of
its derivatives are bound by Kaggle competition rules and cannot be redistributed.
Download it yourself from the
[competition page](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation),
place it in `deep-past-initiative-machine-translation/`, then run the `data/` pipeline
to generate the training data.

LLM scripts require an environment variable:
```bash
export DEEPSEEK_API_KEY=sk-xxxx   # Windows: $env:DEEPSEEK_API_KEY="sk-xxxx"
```

## Public Model Dependencies

Two public ByT5-base models (available on Kaggle):
- `byt5-akkadian-optimized-34x` — by [@assiaben](https://www.kaggle.com/assiaben)
- `byt5-akkadian-mbr-v2` — by [@mattiaangeli](https://www.kaggle.com/mattiaangeli)

> ⚠️ **Availability note**: These models were publicly released by their authors during the
> competition. This repo does NOT redistribute their weights — it only references the paths.
> If the authors make them private or delete them after the competition:
> - The data construction (`data/`) and LoRA training (`training/`) pipelines are **unaffected**
>   and still run independently.
> - The 4base / triple ensemble inference depends on these two models and cannot be fully
>   reproduced once they are gone.
> - Workaround: both are based on `google/byt5-base`, so a close approximation can be
>   fine-tuned from the competition data; or swap in another public ByT5-akkadian model by
>   editing the corresponding `ModelConfig.path` in the `inference/` scripts.
> - If their license permits redistribution, consider downloading and mirroring a copy to your
>   own Kaggle/HuggingFace account as a backup.

## What Worked

- **ByT5 byte-level tokenization**: handles Akkadian diacritics natively
- **Multi-model ensemble + MBR**: clearly beats single-model beam search; MBR scoring
  directly matches the competition metric
- **Quality-score-based data stratification**: select high-quality pairs via geo_mean
- **Dual-GPU parallelism**: makes a 4-model ensemble feasible within the 9h limit (~6h actual)
- **Aggressive postprocessing**: gap normalization, repetition removal, etc.

## What Didn't Work

- 5-model ensemble: exceeded the Kaggle 9h limit
- byt5-large too slow: only 1 fits within the time budget
- More beam candidates: diminishing returns, slower MBR

## Acknowledgments

- [@assiaben](https://www.kaggle.com/assiaben) and [@mattiaangeli](https://www.kaggle.com/mattiaangeli) for the public models
- The competition organizers for this fascinating challenge bridging AI and ancient languages
