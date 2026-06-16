"""
把 Sentences 和 published_texts 合并，方便查看每个句子对应的文档原文。

输出: merged_sentences.csv
  - 前面几列是 Sentences 的数据
  - 最后一列是 published_texts 里的完整 transliteration（原文）

用法:
  python merge_data.py
  python merge_data.py --data_dir ../../deep-past-initiative-machine-translation
"""
import pandas as pd

import os
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))

p = argparse.ArgumentParser()
p.add_argument("--data_dir", type=str,
               default=os.path.join(script_dir, "..", "..", "deep-past-initiative-machine-translation"),
               help="原始竞赛数据目录, 默认仓库根的 deep-past-initiative-machine-translation")
args = p.parse_args()
data_dir = os.path.abspath(args.data_dir)

sent = pd.read_csv(f"{data_dir}/Sentences_Oare_FirstWord_LinNum.csv")
pub = pd.read_csv(f"{data_dir}/published_texts.csv")

# 只取 published_texts 的 oare_id 和 transliteration
pub_sub = pub[['oare_id', 'transliteration']].rename(columns={
    'oare_id': 'text_uuid',
    'transliteration': 'pub_transliteration'
})

# 合并
merged = sent.merge(pub_sub, on='text_uuid', how='inner')

# 按文档和句子顺序排序
merged = merged.sort_values(['text_uuid', 'sentence_obj_in_text']).reset_index(drop=True)

output_path = os.path.join(script_dir, "merged_sentences.csv")
merged.to_csv(output_path, index=False, encoding='utf-8-sig')

print(f"Sentences 总数: {len(sent)}")
print(f"匹配到 published_texts 的: {len(merged)}")
print(f"涉及文档数: {merged['text_uuid'].nunique()}")
print(f"保存到: {output_path}")
