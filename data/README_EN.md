# Training Data Construction (~19k sentence pairs)

中文版见 [README.md](README.md)。

The final training data `all_data_deduped.csv` (19,310 rows, columns
`source,target,geo_score,origin`) is produced by **three data sources**, each
scored, then merged and deduplicated.

```
official train.csv (document-level)
  └─[1] process_akkadian_parallel.py  (DeepSeek-R1 sentence splitting)
        → akkadian_segmented_full.xlsx
        └─ split_data.py → train_9k.csv ──────────────┐
                                                       │
Sentences_Oare_FirstWord_LinNum.csv + published_texts.csv
  └─[2] merge_data.py → merged_sentences.csv           │
        └─ build_cv.py → unseen_val.csv ───────────────┤─[4] filter_train_data.py (scoring)
                                                       │      → *_filtered.csv ×3
publications.csv                                       │
  └─[3] extract_from_publications.py                   │
        (candidates → extract → filter)                │
        → extracted_filtered.csv ──────────────────────┘
                                                       │
                          [4] count_all_data.py (merge + dedup by source, keep highest score)
                                       ↓
                          all_data_deduped.csv  (≈19k) ✅
```

## Directories & Scripts

### 1_segment_documents/ — Source 1: split official documents (main source)
- `process_akkadian_parallel.py` — split document-level train.csv into sentence pairs
  with DeepSeek-R1, output `akkadian_segmented_full.xlsx`.
  - **Requires env var `DEEPSEEK_API_KEY`**; concurrent + resumable.
- `split_data.py` — read the xlsx, randomly hold out 1200 rows for CV (`cv_1200.csv`),
  the rest become `train_9k.csv`.

### 2_published_texts/ — Source 2: OARE published-text sentence alignment
- `merge_data.py` — merge the Sentences table with published_texts full text by
  `text_uuid` → `merged_sentences.csv`.
- `build_cv.py` — locate and split each sentence inside the full text using
  `first_word_spelling` → `unseen_val.csv`.

### 3_publications_mining/ — Source 3: mine extra data from academic publications
- `extract_from_publications.py` — 4-step pipeline:
  - `--step candidates` rule-based candidate filtering (no API)
  - `--step extract --api_key ...` extract pairs with DeepSeek (or set env `DEEPSEEK_API_KEY`)
  - `--step filter` 8 quality filters + 3-gram fuzzy dedup
- `extract_r1.py` — a slimmed DeepSeek-R1-only extraction script (for comparison, optional).

### 4_score_and_merge/ — Merge: scoring + combine
- `filter_train_data.py` — translate each source sentence with two public ByT5 models,
  compute `geo_mean(BLEU, chrF++)` vs ground truth, take the higher of the two as the
  quality score. Run once per source.
- `count_all_data.py` — merge the three `*_filtered.csv`, dedup by `source`
  (keep highest geo_score), output `all_data_deduped.csv`.
- `filter_high_score.py` — filter the scored data to a high-quality subset
  (default `geo_score >= 34`) → `high_score_above_34.csv`.
- `split_val.py` — split `high_score_above_34.csv` into `high_score_train.csv` (~8.5k)
  + `high_score_val.csv` (800), for training/validation.

## Column Name Conventions (legacy, note the mapping)
- Source 1 (xlsx): `阿卡德语原文 / 英文翻译 / oare_id`
- Source 2 (unseen_val): `transliteration / translation_gt`
- After merge: `source / target / geo_score / origin`

The scoring/merge scripts include automatic column-name mapping (recognizing
Chinese / English / source-style column names).

## Security Note
- All LLM API keys are provided via **command-line argument** or the
  **`DEEPSEEK_API_KEY` environment variable**. No hardcoded keys in the code.
