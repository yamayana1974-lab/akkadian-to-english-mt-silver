# 训练数据构建流程（约 19k 句对）

最终训练数据 `all_data_deduped.csv`（19,310 条，列 `source,target,geo_score,origin`）
由 **三条数据支线** 分别产出、打分后合并去重而成。

> **原始数据放置**：把从 Kaggle 下载的竞赛数据（`train.csv`、`published_texts.csv`、
> `Sentences_Oare_FirstWord_LinNum.csv`、`publications.csv` 等）解压到**仓库根目录**的
> `deep-past-initiative-machine-translation/` 下。读原始数据的脚本默认就从这里查找：
> `process_akkadian_parallel.py` 用 `--input` 指定 `train.csv` 路径；
> `merge_data.py` / `extract_from_publications.py` 可用 `--data_dir <路径>` 指定其它位置。

```
官方 train.csv (文档级)
  └─[1] process_akkadian_parallel.py  (DeepSeek-R1 切句对)
        → akkadian_segmented_full.xlsx
        └─ split_data.py → train_9k.csv ──────────────┐
                                                       │
Sentences_Oare_FirstWord_LinNum.csv + published_texts.csv
  └─[2] merge_data.py → merged_sentences.csv           │
        └─ build_cv.py → unseen_val.csv ───────────────┤─[4] filter_train_data.py (打分)
                                                       │      → *_filtered.csv ×3
publications.csv                                       │
  └─[3] extract_from_publications.py                   │
        (candidates → extract → filter)                │
        → extracted_filtered.csv ──────────────────────┘
                                                       │
                          [4] count_all_data.py (合并 + 按 source 去重，保留最高分)
                                       ↓
                          all_data_deduped.csv  (≈19k) ✅
```

## 目录与脚本

### 1_segment_documents/ — 支线1：官方文档切句对（主来源）
- `process_akkadian_parallel.py` — 用 DeepSeek-R1 把文档级 train.csv 切成句对，输出 `akkadian_segmented_full.xlsx`。
  - **需要环境变量 `DEEPSEEK_API_KEY`**，并发 + 断点续传。
- `split_data.py` — 读 xlsx，随机抽 1200 条做 CV（`cv_1200.csv`），其余为 `train_9k.csv`。

### 2_published_texts/ — 支线2：OARE 已发表文本句子级对齐
- `merge_data.py` — 按 `text_uuid` 合并 Sentences 表与 published_texts 全文 → `merged_sentences.csv`。
- `build_cv.py` — 用 `first_word_spelling` 在全文中定位、切分每个句子 → `unseen_val.csv`。

### 3_publications_mining/ — 支线3：从学术出版物挖掘额外语料
- `extract_from_publications.py` — 四步流水线：
  - `--step candidates` 规则筛选候选段落（不需 API）
  - `--step extract --api_key ...` 用 DeepSeek 提取句对（或设环境变量 `DEEPSEEK_API_KEY`）
  - `--step filter` 八道质量过滤 + 3-gram 模糊去重
- `extract_r1.py` — 专用 DeepSeek-R1 的精简提取脚本（对照用，可选）。

### 4_score_and_merge/ — 支线汇合：打分 + 合并
- `filter_train_data.py` — 用两个公开 ByT5 模型翻译每个源句，与真值算 `geo_mean(BLEU, chrF++)`，取两模型最高分作为质量分。三条支线的产物各跑一次。
- `count_all_data.py` — 合并三个 `*_filtered.csv`，按 `source` 去重（保留 geo_score 最高），输出 `all_data_deduped.csv`。
- `filter_high_score.py` — 从 `all_data_deduped.csv` 筛出 `geo_score>=34` 的子集 `high_score_above_34.csv`。
- `split_val.py` — 把 `high_score_above_34.csv` 切成 `high_score_train.csv` / `high_score_val.csv`（byt5-large 阶段2、lora-mbr-v6 用）。
- `split_by_score.py` — 按分数分层：`>=40` → `train_high.csv`（训练）、`30~40` → `cv_mid.csv`（验证），供 lora-mbr-v2-v2 用。

## 列名约定（历史遗留，注意兼容）
- 支线1（xlsx）：`阿卡德语原文 / 英文翻译 / oare_id`
- 支线2（unseen_val）：`transliteration / translation_gt`
- 合并后：`source / target / geo_score / origin`

各打分/合并脚本内含列名自动映射逻辑（识别中文/英文/source 等列名）。

## 安全说明
- 所有 LLM 调用的 API Key 均通过 **命令行参数** 或 **环境变量 `DEEPSEEK_API_KEY`** 提供，代码中不含任何硬编码密钥。
