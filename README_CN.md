# 🥈 Akkadian → English Translation — 银牌方案 (Top 4.4%)

[![Smoke Check](https://github.com/yamayana1974-lab/akkadian-to-english-mt-silver/actions/workflows/smoke.yml/badge.svg)](https://github.com/yamayana1974-lab/akkadian-to-english-mt-silver/actions/workflows/smoke.yml)

Kaggle 竞赛: [Deep Past Initiative — Machine Translation](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)

把古代两河流域阿卡德语（楔形文字转写）翻译成英文。本仓库是我的银牌方案完整代码：
**数据构建 → LoRA 微调 → 多模型集成 + MBR 解码**。

English version see [README.md](README.md).

## 最终成绩

| 提交 | 模型组成 | LB 分数 | 结果 |
|---|---|---|---|
| 🏆 4 × ByT5-base 集成（选定） | 34x + mbr-v2 + lora-mbr-v2-v2 + lora-mbr-v6 | 36.1 | 银牌 |
| 2 base + 1 large 集成 | byt5-large + 34x + mbr-v2 | 36.0 | — |

评估指标: `geo_mean(BLEU, chrF++)`。

## 简历 / 面试亮点

- **把文档级数据转成句子级机器翻译训练集**：从官方文档、OARE 句子元数据、published texts
  和学术出版物 OCR 中构建约 19k 句对，包含 LLM 辅助切分、句子对齐、模型打分和去重。
- **根据语言特点选择模型**：使用 ByT5 字节级建模，直接覆盖阿卡德语转写中的变音符号和特殊标记，
  避免子词表覆盖不足的问题。
- **用贴近比赛指标的解码策略提升生成质量**：多模型生成候选池，再用
  `geo_mean(sentence-BLEU, chrF++)` 做 MBR 选择。
- **在 Kaggle 资源限制内完成工程落地**：将 4 模型集成分轮调度到双 T4 GPU，实际约 6 小时完成推理。
- **按开源边界整理发布**：只开源代码和说明，不分发 Kaggle 数据、衍生数据、模型权重或 API Key；
  轻量 CI 会检查语法和发布包卫生。

## 方案概览

```
┌─────────────┐     ┌──────────────┐     ┌────────────────────┐
│  数据构建    │ ──> │  LoRA 微调    │ ──> │  集成 + MBR 解码     │
│  (~19k句对)  │     │  (3个模型)    │     │  (双T4, ~6h)        │
└─────────────┘     └──────────────┘     └────────────────────┘
```

为什么用 **ByT5**: 字节级分词能原生处理阿卡德语转写中大量的变音符号（š、ṣ、ṭ 等）
和特殊符号，无需依赖子词表覆盖。

### 1. 数据构建（约 19k 句对）

竞赛只提供文档级数据，核心工作是把它转成句子级高质量平行语料。三条数据支线汇合：

```
官方 train.csv (文档级)
  └─ DeepSeek-R1 切句对 ─────────────┐
Sentences_Oare + published_texts     │
  └─ 句子级对齐 ────────────────────┤─ 模型打分(geo_mean) → 合并去重 → 19k
publications.csv (学术出版物 OCR)     │
  └─ 规则筛选 + LLM 提取 + 模糊去重 ──┘
```

打分: 用两个公开 ByT5 模型翻译每个源句，与真值算 `geo_mean(BLEU, chrF++)`，
取较高分作为质量分，再按分数分层（≥40 / ≥34 / 30~40）。

详见 [`data/README.md`](data/README.md)。

### 2. LoRA 微调（3 个自训模型）

| 模型 | 用于 | 基座 | 数据 | 方式 |
|---|---|---|---|---|
| byt5-large | 2base+1large | google/byt5-large | 阶段1: 全部19k → 阶段2: ≥34分 | LoRA + LoRA |
| lora-mbr-v2-v2 | 4base | byt5-akkadian-mbr-v2 | ≥40分 (~7k) | LoRA |
| lora-mbr-v6 | 4base | byt5-akkadian-mbr-v6 | ≥34分 (~9k) | LoRA |

统一 LoRA 配置: `r=32, alpha=64, targets=q,k,v,o,wi,wo`。详见 [`training/README.md`](training/README.md)。

### 3. 集成 + MBR 解码

每个模型用 beam search + 多温度采样生成约 12 个候选，多模型候选合并成池（cap=48），
两两计算 `geo_mean(sentence-BLEU, chrF++)`，选平均得分最高的作为最终输出。
双 T4 分轮并行，6h 内完成。详见 [`inference/README.md`](inference/README.md)。

## 目录结构

```
.
├── data/         # 数据构建流程（4 个阶段）
├── training/     # 3 个模型的 LoRA 训练脚本
├── inference/    # 两份提交的集成推理脚本
└── requirements.txt
```

## 环境

```
Python 3.10+
PyTorch 2.x
transformers, peft, sacrebleu, optimum, sentencepiece, pandas, numpy, tqdm, openai
推理在 Kaggle Notebook 双 T4 (16GB×2) 上运行
```

```bash
pip install -r requirements.txt
```

## 数据获取

⚠️ **本仓库不包含任何竞赛数据**。比赛原始数据及其所有衍生数据受 Kaggle 竞赛规则约束，
不能再分发。请自行从[竞赛页面](https://www.kaggle.com/competitions/deep-past-initiative-machine-translation)
下载，放到 `deep-past-initiative-machine-translation/`，再运行 `data/` 流程生成训练数据。

调用 LLM 的脚本需设置环境变量:
```bash
export DEEPSEEK_API_KEY=sk-xxxx   # Windows: $env:DEEPSEEK_API_KEY="sk-xxxx"
```

## 公开模型依赖

两个公开 ByT5-base 模型可从 Kaggle 获取:
- `byt5-akkadian-optimized-34x` — by [@assiaben](https://www.kaggle.com/assiaben)
- `byt5-akkadian-mbr-v2` — by [@mattiaangeli](https://www.kaggle.com/mattiaangeli)

> ⚠️ **可用性说明**：这两个模型是比赛期间作者公开发布的，本仓库不分发其权重，仅引用路径。
> 若作者在赛后将其设为私有或删除：
> - 数据构建（`data/`）与 LoRA 训练（`training/`）流程**不受影响**，仍可独立运行。
> - 4base / triple 集成推理需要这两个模型，届时将无法直接完整复现。
> - 替代方案：两者底座均为 `google/byt5-base`，可用比赛数据自行微调出近似模型；
>   或改用其他公开的 ByT5-akkadian 模型替换 `inference/` 脚本中对应的 `ModelConfig.path`。
> - 若其 license 允许再分发，建议自行下载并镜像一份到你自己的 Kaggle/HuggingFace 账号备用。

## What Worked

- **ByT5 字节级分词**: 原生处理阿卡德语变音符号
- **多模型集成 + MBR**: 显著优于单模型 beam search，MBR 打分直接对齐比赛指标
- **基于质量分的数据分层**: 用 geo_mean 打分筛选高质量训练对
- **双 GPU 并行**: 让 4 模型集成在 9h 限制内可行（实际约 6h 跑完）
- **激进的后处理**: gap 归一化、重复去除等

## What Didn't Work

- 5 模型集成: 超出 Kaggle 9h 限制
- byt5-large 太慢: 时间预算内只能放 1 个
- 增加 beam 候选数: 收益递减，且拖慢 MBR

## 致谢

- [@assiaben](https://www.kaggle.com/assiaben) 与 [@mattiaangeli](https://www.kaggle.com/mattiaangeli) 提供的公开模型
- 竞赛主办方带来这个连接 AI 与古代语言的有趣挑战
