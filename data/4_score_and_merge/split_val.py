"""
从 high_score_above_34.csv 中抽 800 条做独立验证集
输出:
  - high_score_train.csv  (约 8543 条)
  - high_score_val.csv    (800 条)

用法: python split_val.py
"""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("high_score_above_34.csv")
print(f"原始数据: {len(df)} 条")

train_df, val_df = train_test_split(df, test_size=800, random_state=42)

train_df.to_csv("high_score_train.csv", index=False)
val_df.to_csv("high_score_val.csv", index=False)

print(f"训练集: {len(train_df)} 条 → high_score_train.csv")
print(f"验证集: {len(val_df)} 条 → high_score_val.csv")
