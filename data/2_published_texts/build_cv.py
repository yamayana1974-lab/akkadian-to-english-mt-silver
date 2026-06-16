"""
构建本地 CV 验证集
==================
基于 merged_sentences.csv，切出句子级的 transliteration + translation 对

策略：
  1. 删掉只有1个句子的文档（无法确定对应哪段）
  2. 多句子文档的最后一个句子也删掉（没有下一个边界）
  3. 用 first_word_spelling 在 pub_transliteration 中定位，切到下一个句子的 first_word 之前

用法:
  python build_cv.py
"""
import os
import pandas as pd

script_dir = os.path.dirname(os.path.abspath(__file__))
merged_path = os.path.join(script_dir, "merged_sentences.csv")
output_path = os.path.join(script_dir, "unseen_val.csv")

# ============================================================
# 加载 merged_sentences
# ============================================================
df = pd.read_csv(merged_path)
print(f"原始数据: {len(df)} 条, {df['text_uuid'].nunique()} 个文档")

# 按文档和句子顺序排序
df = df.sort_values(['text_uuid', 'sentence_obj_in_text']).reset_index(drop=True)

# ============================================================
# Step 1: 删掉只有1个句子的文档
# ============================================================
doc_counts = df.groupby('text_uuid').size()
multi_docs = set(doc_counts[doc_counts >= 2].index)
df = df[df['text_uuid'].isin(multi_docs)].copy()
print(f"删掉单句文档后: {len(df)} 条, {df['text_uuid'].nunique()} 个文档")

# Step 2: 标记每个文档的最后一个句子（切分时用它定位，但最终结果不保留）
df['is_last'] = df.groupby('text_uuid').cumcount(ascending=False) == 0
print(f"其中最后一句（仅用于定位，不保留）: {df['is_last'].sum()} 条")

# ============================================================
# Step 3: 用 first_word_spelling 切分 transliteration
# ============================================================
def find_word_boundary(text, word, search_from=0):
    """在 text 中找 word，要求在词边界上"""
    if not word or str(word) == 'nan':
        return -1
    word = str(word)
    pos = search_from
    while True:
        idx = text.find(word, pos)
        if idx == -1:
            return -1
        before_ok = (idx == 0) or (text[idx-1] in ' \n\t')
        after_end = idx + len(word)
        after_ok = (after_end >= len(text)) or (text[after_end] in ' \n\t-')
        if before_ok and after_ok:
            return idx
        pos = idx + 1


val_rows = []
skip_no_fw = 0
skip_not_found = 0

for doc_id, group in df.groupby('text_uuid'):
    group = group.sort_values('sentence_obj_in_text').reset_index(drop=True)
    doc_text = str(group.iloc[0]['pub_transliteration'])
    
    if not doc_text or doc_text == 'nan':
        continue
    
    n = len(group)
    
    # 先定位所有句子的 first_word 位置
    positions = []
    last_pos = 0
    for i in range(n):
        fw = str(group.iloc[i]['first_word_spelling'])
        if fw == 'nan' or not fw.strip():
            positions.append(-1)
            skip_no_fw += 1
            continue
        pos = find_word_boundary(doc_text, fw, last_pos)
        if pos == -1:
            pos = find_word_boundary(doc_text, fw, 0)
        positions.append(pos)
        if pos >= 0:
            last_pos = pos + len(fw)
    
    # 找下一个句子的 first_word 位置作为结束点
    # 注意：原始 df 已经删掉了最后一个句子，但我们需要知道"下一个句子"的位置
    # 所以要从原始 merged_sentences 中拿下一个句子的 first_word
    # 这里简单处理：每个句子的结束 = 下一个句子的开始
    for i in range(n):
        if positions[i] == -1:
            continue
        
        start = positions[i]
        
        # 找下一个有效位置
        end = -1
        for j in range(i + 1, n):
            if positions[j] > start:
                end = positions[j]
                break
        
        if end == -1:
            skip_not_found += 1
            continue
        
        segment = doc_text[start:end].strip()
        translation = str(group.iloc[i]['translation']).strip()
        
        if segment and translation and translation != 'nan':
            # 最后一句只用于定位，不保留到结果中
            if group.iloc[i]['is_last']:
                continue
            val_rows.append({
                'id': len(val_rows),
                'text_id': doc_id,
                'transliteration': segment,
                'translation_gt': translation,
            })

print(f"\n切分结果:")
print(f"  成功: {len(val_rows)}")
print(f"  跳过(无first_word): {skip_no_fw}")
print(f"  跳过(找不到边界): {skip_not_found}")

# ============================================================
# 保存
# ============================================================
val_df = pd.DataFrame(val_rows)
val_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\n保存到: {output_path}")
print(f"总计: {len(val_df)} 条, {val_df['text_id'].nunique()} 个文档")

# 样例
print("\n样例:")
for i in range(min(5, len(val_df))):
    r = val_df.iloc[i]
    t, g = str(r['transliteration']), str(r['translation_gt'])
    print(f"  [{r['id']}] translit: {t[:80]}{'...' if len(t)>80 else ''}")
    print(f"       gt: {g[:80]}{'...' if len(g)>80 else ''}")
    print()
