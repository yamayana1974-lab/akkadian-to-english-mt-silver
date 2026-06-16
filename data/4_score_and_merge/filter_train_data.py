"""
用原始 byt5 模型翻译 train_9k 的阿卡德语句子,
与对应英文算 geometric mean(BLEU, chrF++),
过滤掉低质量句对, 输出高质量训练集.

用法:
  python filter_train_data.py --model ./byt5-akkadian-mbr-v2 --threshold 15
"""
import os, re, math, argparse, gc
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm.auto import tqdm
import sacrebleu

# ── 预处理 (与 infer_v2 一致) ──
_V2 = re.compile(r"([aAeEiIuU])(?:2|₂)")
_V3 = re.compile(r"([aAeEiIuU])(?:3|₃)")
_ACUTE = str.maketrans({"a":"á","e":"é","i":"í","u":"ú","A":"Á","E":"É","I":"Í","U":"Ú"})
_GRAVE = str.maketrans({"a":"à","e":"è","i":"ì","u":"ù","A":"À","E":"È","I":"Ì","U":"Ù"})

def _ascii_diac(s):
    s = s.replace("sz","š").replace("SZ","Š")
    s = s.replace("s,","ṣ").replace("S,","Ṣ")
    s = s.replace("t,","ṭ").replace("T,","Ṭ")
    s = _V2.sub(lambda m: m.group(1).translate(_ACUTE), s)
    s = _V3.sub(lambda m: m.group(1).translate(_GRAVE), s)
    return s

_TAG_BIG = re.compile(r"<\s*big[\s_\-]*gap\s*>", re.I)
_TAG_GAP = re.compile(r"<\s*gap\s*>", re.I)
_BARE_BIG = re.compile(r"\bbig[\s_\-]*gap\b", re.I)
_ELLIP = re.compile(r"(?:\.{3,}|…+|\[\.+\])")
_BRK_X = re.compile(r"(\[\s*x\s*\]|\(\s*x\s*\))", re.I)
_XTOK_RUN = re.compile(r"\bx(?:\s+x)+\b", re.I)
_XRUN = re.compile(r"(?<!\w)x{2,}(?!\w)", re.I)
_XTOK = re.compile(r"(?<!\w)x(?!\w)", re.I)
_WS = re.compile(r"\s+")

def _ngaps(t):
    for p in [_TAG_BIG, _TAG_GAP, _BARE_BIG, _XTOK_RUN, _ELLIP, _BRK_X, _XRUN, _XTOK]:
        t = p.sub("<gap>", t)
    return t

_CTR = str.maketrans({"ḫ":"h","Ḫ":"H","ʾ":"","₀":"0","₁":"1","₂":"2","₃":"3",
    "₄":"4","₅":"5","₆":"6","₇":"7","₈":"8","₉":"9","—":"-","–":"-"})
_DET = re.compile(r"\(([A-Za-z0-9]{1,4})\)")

def preprocess(texts):
    s = pd.Series(texts).fillna("").astype(str)
    s = s.apply(_ascii_diac)
    s = s.str.replace(_DET, r"{\1}", regex=True)
    s = s.apply(_ngaps)
    s = s.str.translate(_CTR)
    s = s.str.replace("ₓ", "", regex=False)
    s = s.str.replace(_WS, " ", regex=True).str.strip()
    return s.tolist()

def _score_one(pred, ref, bleu_m, chrf_m):
    pred, ref = (pred or "").strip(), (ref or "").strip()
    if not pred or not ref: return 0.0
    bl = max(float(bleu_m.sentence_score(pred, [ref]).score), 1e-6)
    ch = max(float(chrf_m.sentence_score(pred, [ref]).score), 1e-6)
    return math.sqrt(bl * ch)

def run_one_model(model_path, input_texts, targets, device, args):
    """用一个模型翻译并打分, 返回 (preds, scores)"""
    print(f"\n加载模型: {model_path}")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path).to(device).eval()
    print(f"参数: {sum(p.numel() for p in model.parameters()):,}")

    preds = []
    bs = args.batch_size
    print(f"推理中 (batch_size={bs}, beams={args.beams})...")
    with torch.inference_mode():
        for i in tqdm(range(0, len(input_texts), bs)):
            batch = input_texts[i:i+bs]
            enc = tok(batch, max_length=512, padding=True, truncation=True, return_tensors="pt")
            out = model.generate(
                input_ids=enc.input_ids.to(device),
                attention_mask=enc.attention_mask.to(device),
                num_beams=args.beams, max_new_tokens=384,
                length_penalty=0.8, repetition_penalty=1.1,
                early_stopping=True, use_cache=True)
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 打分
    bleu_m = sacrebleu.metrics.BLEU(effective_order=True)
    chrf_m = sacrebleu.metrics.CHRF(word_order=2)
    scores = [_score_one(p, r, bleu_m, chrf_m) for p, r in zip(preds, targets)]

    # 卸载
    del model, tok; gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    return preds, scores

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"模型数: {len(args.model)}")

    # 加载数据
    df = pd.read_csv(args.input)
    cols = df.columns.tolist()
    src_col, tgt_col = None, None
    for c in cols:
        cl = c.lower().strip()
        if "阿卡德" in c or "akkadian" in cl or "source" in cl or "transliteration" in cl:
            src_col = c
        elif "英文" in c or "english" in cl or "target" in cl or "translation" in cl:
            tgt_col = c
    if not src_col or not tgt_col:
        src_col, tgt_col = cols[0], cols[1]
    print(f"数据: {len(df)} 条, source={src_col}, target={tgt_col}")

    sources = df[src_col].astype(str).tolist()
    targets = df[tgt_col].astype(str).tolist()
    proc_sources = preprocess(sources)
    input_texts = ["translate Akkadian to English: " + t for t in proc_sources]

    # 每个模型分别翻译打分
    all_scores = []
    all_preds = []
    for model_path in args.model:
        preds, scores = run_one_model(model_path, input_texts, targets, device, args)
        all_preds.append(preds)
        all_scores.append(scores)

    # 取各模型最高分作为最终分数 (任一模型翻译对了就保留)
    scores_matrix = np.array(all_scores)  # shape: (n_models, n_samples)
    final_scores = scores_matrix.max(axis=0)  # 取最高分
    avg_scores = scores_matrix.mean(axis=0)

    # 保存每个模型的分数
    for i, mp in enumerate(args.model):
        name = os.path.basename(mp.rstrip("/"))
        df[f"score_{name}"] = all_scores[i]
        df[f"pred_{name}"] = all_preds[i]
    df["geo_score_max"] = final_scores
    df["geo_score_avg"] = avg_scores
    df["geo_score"] = final_scores  # 用最高分做过滤

    # 统计
    scores_arr = np.array(scores)
    print(f"\n{'='*60}")
    print(f"总条数: {len(scores_arr)}")
    print(f"分数分布:")
    print(f"  mean={scores_arr.mean():.2f}, median={np.median(scores_arr):.2f}")
    print(f"  min={scores_arr.min():.2f}, max={scores_arr.max():.2f}")
    for t in [5, 10, 15, 20, 25, 30]:
        n = (scores_arr >= t).sum()
        print(f"  >= {t}: {n} ({100*n/len(scores_arr):.1f}%)")

    # 过滤
    threshold = args.threshold
    mask = scores_arr >= threshold
    filtered = df[mask].reset_index(drop=True)
    removed = df[~mask].reset_index(drop=True)

    print(f"\n阈值: {threshold}")
    print(f"保留: {len(filtered)} ({100*len(filtered)/len(df):.1f}%)")
    print(f"过滤掉: {len(removed)} ({100*len(removed)/len(df):.1f}%)")

    # 保存
    # 保留原始列 + 分数
    out_cols = [src_col, tgt_col] + [c for c in df.columns if c not in [src_col, tgt_col, "pred_translation", "geo_score"]]
    out_cols += ["geo_score"]

    filtered[out_cols].to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"高质量数据 -> {args.output}")

    # 保存被过滤掉的, 方便检查
    removed_path = args.output.replace(".csv", "_removed.csv")
    pred_cols = [c for c in removed.columns if c.startswith("pred_")]
    removed[out_cols + pred_cols].to_csv(removed_path, index=False, encoding="utf-8-sig")
    print(f"被过滤数据 -> {removed_path}")

    # 保存完整带分数的
    full_path = args.output.replace(".csv", "_full_scored.csv")
    df.to_csv(full_path, index=False, encoding="utf-8-sig")
    print(f"完整打分数据 -> {full_path}")
    print(f"{'='*60}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, nargs="+",
                    default=["./final-byt5/byt5-akkadian-optimized-34x", "./byt5-akkadian-mbr-v2"],
                    help="原始模型路径, 可传多个: --model ./model1 ./model2")
    p.add_argument("--input", type=str, default="train_9k.csv", help="输入训练集")
    p.add_argument("--output", type=str, default="train_filtered.csv", help="输出过滤后训练集")
    p.add_argument("--threshold", type=float, default=15.0, help="geo_mean 分数阈值")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--beams", type=int, default=4)
    args = p.parse_args()
    main(args)
