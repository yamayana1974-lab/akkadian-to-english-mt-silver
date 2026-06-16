import pandas as pd

df1 = pd.read_csv("train_filtered.csv")
df2 = pd.read_csv("unseen_val_filtered.csv")
df3 = pd.read_csv("extracted_filtered_full_scored.csv")

# 统一列名
df1 = df1.rename(columns={"阿卡德语原文": "source", "英文翻译": "target"})
df2 = df2.rename(columns={"transliteration": "source", "translation_gt": "target"})

d1 = df1[["source", "target", "geo_score"]].copy()
d2 = df2[["source", "target", "geo_score"]].copy()
d3 = df3[["source", "target", "geo_score"]].copy()

d1["origin"] = "train_filtered"
d2["origin"] = "unseen_val_filtered"
d3["origin"] = "extracted_filtered_full_scored"

print(f"train_filtered:                 {len(d1)}")
print(f"unseen_val_filtered:            {len(d2)}")
print(f"extracted_filtered_full_scored: {len(d3)}")

merged = pd.concat([d1, d2, d3], ignore_index=True)
print(f"\n合并总计: {len(merged)}")

before = len(merged)
merged = merged.sort_values("geo_score", ascending=False).drop_duplicates(subset=["source"], keep="first").reset_index(drop=True)
print(f"按 source 去重后: {len(merged)} (去掉 {before - len(merged)} 条重复)")

print(f"\n分数分布:")
print(merged["geo_score"].describe())

print(f"\n来源分布:")
print(merged["origin"].value_counts())

# 保存全量数据
merged.to_csv("all_data_deduped.csv", index=False)
print(f"\n已保存: all_data_deduped.csv ({len(merged)} 条)")
