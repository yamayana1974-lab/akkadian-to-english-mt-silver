"""
从 akkadian_segmented_full.xlsx 随机抽 1200 条做 CV，剩下做训练
输出: cv_1200.csv, train_9k.csv

输入 xlsx 由同目录的 process_akkadian_parallel.py 生成（默认输出到当前目录）。
可用 --input 指定其它路径。
"""
import pandas as pd
import os
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--input", type=str,
               default=os.path.join(script_dir, "akkadian_segmented_full.xlsx"),
               help="process_akkadian_parallel.py 生成的切分结果 xlsx")
args = p.parse_args()
data_path = args.input
df = pd.read_excel(data_path)

# 清洗
df = df.dropna(subset=['阿卡德语原文', '英文翻译'])
df['阿卡德语原文'] = df['阿卡德语原文'].astype(str).str.strip()
df['英文翻译'] = df['英文翻译'].astype(str).str.strip()
df = df[(df['阿卡德语原文'].str.len() > 3) & (df['英文翻译'].str.len() > 3)]
df = df.drop_duplicates(subset=['阿卡德语原文']).reset_index(drop=True)

print(f"清洗后总数: {len(df)}")

# 随机打乱，抽1200做CV
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
cv_df = df.iloc[:1200].reset_index(drop=True)
train_df = df.iloc[1200:].reset_index(drop=True)

# 保存
cv_path = os.path.join(script_dir, "cv_1200.csv")
train_path = os.path.join(script_dir, "train_9k.csv")
cv_df.to_csv(cv_path, index=False, encoding='utf-8-sig')
train_df.to_csv(train_path, index=False, encoding='utf-8-sig')

print(f"CV集: {len(cv_df)} 条 -> {cv_path}")
print(f"训练集: {len(train_df)} 条 -> {train_path}")
