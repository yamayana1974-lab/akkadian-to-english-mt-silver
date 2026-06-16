"""
按 geo_score 分数分层切分训练/验证集 —— 产出 lora-mbr-v2-v2 用的数据
=====================================================================
从 train_filtered.csv 和 unseen_val_filtered.csv 中:
  - geo_score >= 40        → train_high.csv (训练集, ~7k)
  - 30 <= geo_score < 40   → cv_mid.csv     (验证集)

设计思路: 用最高质量数据训练，中等质量数据验证，避免 train/val 质量分布完全重叠。
用于 training/lora_mbr_v2_v2/lora_finetune.py 的 --train_data / --val_data。

用法:
  python split_by_score.py
"""
import pandas as pd

df1 = pd.read_csv("train_filtered.csv")
df2 = pd.read_csv("unseen_val_filtered.csv")

# 统一列名: 只保留 source, target, geo_score（兼容历史遗留的中文/英文列名）
def unify(df):
    cols = df.columns.tolist()
    src, tgt = None, None
    for c in cols:
        cl = c.lower().strip()
        if "阿卡德" in c or "transliteration" in cl:
            src = c
        elif "英文" in c or "translation" in cl:
            tgt = c
    if not src or not tgt:
        src, tgt = cols[0], cols[1]
    out = pd.DataFrame({"source": df[src], "target": df[tgt], "geo_score": df["geo_score"]})
    return out

d1 = unify(df1)
d2 = unify(df2)
all_df = pd.concat([d1, d2], ignore_index=True)

print(f"合并总条数: {len(all_df)}")

train = all_df[all_df["geo_score"] >= 40].reset_index(drop=True)
cv = all_df[(all_df["geo_score"] >= 30) & (all_df["geo_score"] < 40)].reset_index(drop=True)

train[["source", "target"]].to_csv("train_high.csv", index=False, encoding="utf-8-sig")
cv[["source", "target"]].to_csv("cv_mid.csv", index=False, encoding="utf-8-sig")

print(f"训练集 (>=40): {len(train)} 条 → train_high.csv")
print(f"验证集 [30,40): {len(cv)} 条 → cv_mid.csv")
