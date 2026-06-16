"""
从 publications.csv 中提取额外的阿卡德语-英语训练数据。

整体流程:
  Step 1: 筛选 has_akkadian=True 的页面，与 published_texts 做关联
  Step 2: 用规则初步提取含转写+翻译的候选段落
  Step 3: 调用 DeepSeek API 从候选段落中提取结构化的 (transliteration, english_translation) 对
  Step 4: 质量过滤 & 去重，输出最终训练数据

用法:
  # Step 1-2: 规则提取候选段落 (不需要API)
  python extract_from_publications.py --step candidates

  # Step 3: 用 DeepSeek 提取句对 (需要API key)
  python extract_from_publications.py --step extract --api_key YOUR_KEY

  # Step 4: 过滤去重
  python extract_from_publications.py --step filter
"""
import os
import re
import json
import time
import argparse
import pandas as pd
import numpy as np
from collections import defaultdict

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# 数据统一放在仓库根目录的 deep-past-initiative-machine-translation/（可用 --data_dir 覆盖）
DATA_DIR = os.path.join(SCRIPT_DIR, "..", "..", "deep-past-initiative-machine-translation")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "pub_extracted")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 阿卡德语转写特征检测
# ============================================================
# 常见苏美尔语标记 / 阿卡德语音节模式
SUMER_SIGNS = re.compile(
    r'\b(KÙ\.BABBAR|AN\.NA|URUDU|GÍN|TÚG|DUMU|DINGIR|ITU\.KAM|'
    r'KIŠIB|IGI|ŠÀ|KI|GAL|TUR|DUB|É|SAG|UD|EN|LÍL|IM|UTU|'
    r'ma-na|GÚ|ANŠE|SAG\.DU|LÚ|MUNUS|SAL|NÍG)\b', re.I
)
# 阿卡德语转写中常见的音节连字符模式: a-na, i-na, um-ma, etc.
AKK_SYLLABLE = re.compile(
    r'\b[a-záàéèíìúùṣṭšḫ][a-záàéèíìúùṣṭšḫ]?-[a-záàéèíìúùṣṭšḫ]{1,4}\b', re.I
)
# 典型阿卡德语词汇
AKK_WORDS = re.compile(
    r'\b(um-ma|a-na|i-na|iš-tù|ša|lá|šu-ma|ki-ma|a-dí|ù)\b', re.I
)
# 翻译指示词 (英/德/法)
TRANS_MARKERS = re.compile(
    r'(translat|übersetz|traduc|meaning|renders?|interpret)',  re.I
)


def akkadian_density(text):
    """估算文本中阿卡德语转写的密度 (0~1)"""
    if not text or len(text) < 20:
        return 0.0
    words = text.split()
    if not words:
        return 0.0
    sumer_hits = len(SUMER_SIGNS.findall(text))
    syllable_hits = len(AKK_SYLLABLE.findall(text))
    akk_hits = len(AKK_WORDS.findall(text))
    score = (sumer_hits * 3 + syllable_hits + akk_hits * 2) / len(words)
    return min(score, 1.0)


def has_translation_context(text):
    """检查文本是否包含翻译上下文 (英文句子紧跟转写)"""
    # 简单启发式: 有英文句子 (首字母大写, 含常见英文词)
    eng_pattern = re.compile(
        r'[A-Z][a-z]+ (?:the|a|an|of|to|in|for|with|from|has|had|is|was|will|shall|may|'
        r'he|she|they|his|her|their|this|that|who|which|says?|said|gave|received|owe[sd]?|'
        r'paid|silver|gold|tin|copper|textile|seal|tablet|witness|merchant|house|son|daughter|'
        r'brother|father|mother|king|god|temple|city|field|slave|debt|interest|price|'
        r'brought|sent|carried|returned|took|placed|wrote|heard|spoke)\b', re.I
    )
    return bool(eng_pattern.search(text))


def detect_language(text):
    """粗略检测文本主要语言"""
    if not text:
        return "unknown"
    text_lower = text.lower()
    # 德语特征
    de_words = ['und', 'der', 'die', 'das', 'ist', 'ein', 'eine', 'für', 'mit',
                'von', 'den', 'dem', 'des', 'auf', 'sich', 'nicht', 'auch', 'nach']
    # 法语特征
    fr_words = ['les', 'des', 'une', 'est', 'dans', 'pour', 'avec', 'sur',
                'qui', 'que', 'par', 'sont', 'cette', 'mais', 'aussi']
    # 土耳其语特征
    tr_words = ['bir', 'olan', 'için', 'ile', 'olan', 'gibi', 'daha',
                'kadar', 'sonra', 'olarak', 'ise', 'veya']
    # 英语特征
    en_words = ['the', 'and', 'for', 'that', 'with', 'this', 'from', 'have',
                'has', 'was', 'were', 'been', 'which', 'their', 'would', 'could']

    words = text_lower.split()
    if len(words) < 5:
        return "unknown"

    word_set = set(words)
    scores = {
        'en': sum(1 for w in en_words if w in word_set),
        'de': sum(1 for w in de_words if w in word_set),
        'fr': sum(1 for w in fr_words if w in word_set),
        'tr': sum(1 for w in tr_words if w in word_set),
    }
    best = max(scores, key=scores.get)
    if scores[best] < 2:
        return "unknown"
    return best


# ============================================================
# Step 1-2: 筛选候选段落
# ============================================================
def step_candidates():
    """从 publications.csv 筛选含阿卡德语转写+翻译的候选页面"""
    print("加载 publications.csv ...")
    pub = pd.read_csv(os.path.join(DATA_DIR, "publications.csv"))
    print(f"  总页数: {len(pub)}")

    # 只看标记为含阿卡德语的页面
    akk_pages = pub[pub['has_akkadian'] == True].copy()
    print(f"  has_akkadian=True: {len(akk_pages)}")

    # 加载已有训练数据的文档ID，避免重复
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    train_translits = set()
    for t in train['transliteration'].dropna():
        # 取前50字符作为指纹
        train_translits.add(str(t)[:50].strip())

    # 计算每页的阿卡德语密度和语言
    print("分析页面内容...")
    densities = []
    languages = []
    has_trans = []
    for _, row in akk_pages.iterrows():
        text = str(row['page_text']) if pd.notna(row['page_text']) else ""
        densities.append(akkadian_density(text))
        languages.append(detect_language(text))
        has_trans.append(has_translation_context(text))

    akk_pages['akk_density'] = densities
    akk_pages['language'] = languages
    akk_pages['has_translation'] = has_trans

    # 筛选: 有一定阿卡德语密度 + 有翻译上下文
    candidates = akk_pages[
        (akk_pages['akk_density'] >= 0.05) &
        (akk_pages['has_translation'] == True)
    ].copy()

    print(f"\n候选页面: {len(candidates)}")
    print(f"语言分布:")
    print(candidates['language'].value_counts().to_string())
    print(f"密度分布:")
    print(candidates['akk_density'].describe().to_string())

    # 按PDF分组，合并相邻页面
    grouped = []
    for pdf_name, group in candidates.groupby('pdf_name'):
        group = group.sort_values('page')
        pages = group['page'].tolist()
        texts = group['page_text'].tolist()
        langs = group['language'].tolist()
        densities_g = group['akk_density'].tolist()

        # 合并连续页面
        chunks = []
        current_pages = [pages[0]]
        current_texts = [str(texts[0])]

        for i in range(1, len(pages)):
            if pages[i] == current_pages[-1] + 1:
                current_pages.append(pages[i])
                current_texts.append(str(texts[i]))
            else:
                chunks.append((current_pages[:], current_texts[:]))
                current_pages = [pages[i]]
                current_texts = [str(texts[i])]
        chunks.append((current_pages[:], current_texts[:]))

        for chunk_pages, chunk_texts in chunks:
            combined = "\n\n--- PAGE BREAK ---\n\n".join(chunk_texts)
            # 限制长度，太长的文本 Gemini 也处理不好
            if len(combined) > 15000:
                combined = combined[:15000] + "\n[TRUNCATED]"
            grouped.append({
                'pdf_name': pdf_name,
                'pages': str(chunk_pages),
                'page_count': len(chunk_pages),
                'text': combined,
                'text_length': len(combined),
                'primary_language': max(set(langs), key=langs.count),
                'avg_density': np.mean(densities_g),
            })

    candidates_df = pd.DataFrame(grouped)
    candidates_df = candidates_df.sort_values('avg_density', ascending=False)

    out_path = os.path.join(OUTPUT_DIR, "candidates.csv")
    candidates_df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"\n保存候选段落: {len(candidates_df)} 条 -> {out_path}")

    # 统计
    print(f"\n语言分布:")
    print(candidates_df['primary_language'].value_counts().to_string())
    print(f"\n页数分布:")
    print(candidates_df['page_count'].describe().to_string())

    return candidates_df


# ============================================================
# Step 3: 用 DeepSeek 提取句对
# ============================================================
EXTRACT_PROMPT = """You are an expert Assyriologist. Given the following OCR text from an academic publication about Old Assyrian texts, extract ALL pairs of (Akkadian transliteration, English translation).

RULES:
1. Akkadian transliteration uses hyphenated syllables like: um-ma, a-na, i-na, iš-tù, etc. and Sumerograms like KÙ.BABBAR, DUMU, GÍN, etc.
2. If the translation is in German, French, or Turkish, translate it to English.
3. Each pair should be a complete sentence or clause, not fragments.
4. Skip any text that is purely editorial commentary without actual Akkadian content.
5. Preserve the original transliteration exactly as written (including diacritics and special characters).
6. Output ONLY valid JSON array. No markdown, no explanation.

OUTPUT FORMAT (JSON array):
[
  {{"transliteration": "...", "translation": "..."}},
  {{"transliteration": "...", "translation": "..."}}
]

If no valid pairs can be extracted, return: []

OCR TEXT:
{text}
"""


def _create_session():
    """创建带重试机制的 requests Session，缓解 SSL EOF 问题"""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    retry_strategy = Retry(
        total=5,                    # 总重试次数
        backoff_factor=2,           # 指数退避: 2, 4, 8, 16, 32 秒
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["POST"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry_strategy,
        pool_connections=10,
        pool_maxsize=10,
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# 全局复用 session，避免反复握手
_session = None

def _get_session():
    global _session
    if _session is None:
        _session = _create_session()
    return _session


def call_llm(text, api_key, model="deepseek-chat", base_url="https://api.deepseek.com"):
    """调用 DeepSeek API 提取句对 (OpenAI 兼容接口)，带 SSL 重试"""
    url = f"{base_url}/v1/chat/completions"
    prompt = EXTRACT_PROMPT.format(text=text[:12000])  # 限制输入长度

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 8192,
    }
    # deepseek-reasoner 不支持 temperature 和 response_format
    if "reasoner" not in model.lower():
        payload["temperature"] = 0.1
        payload["response_format"] = {"type": "json_object"}

    timeout = 300 if "reasoner" in model.lower() else 120

    def _extract_json_from_text(raw):
        """从可能混杂思考过程的文本中提取 JSON 数组"""
        if not raw or not raw.strip():
            return []
        # 先尝试直接解析
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                for key in ['pairs', 'data', 'results', 'translations']:
                    if key in parsed and isinstance(parsed[key], list):
                        return parsed[key]
        except json.JSONDecodeError:
            pass
        # 尝试找 JSON 数组 (贪婪匹配最外层的 [...])
        # 从最后一个 [ 开始往前找，因为思考过程在前面
        brackets = [(m.start(), m.end()) for m in re.finditer(r'\[', raw)]
        for start_pos, _ in reversed(brackets):
            depth = 0
            end_pos = start_pos
            for i in range(start_pos, len(raw)):
                if raw[i] == '[':
                    depth += 1
                elif raw[i] == ']':
                    depth -= 1
                    if depth == 0:
                        end_pos = i + 1
                        break
            if end_pos > start_pos:
                candidate = raw[start_pos:end_pos]
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, list) and len(parsed) > 0:
                        return parsed
                except json.JSONDecodeError:
                    # 尝试修复常见问题: 尾部多余逗号
                    candidate_fixed = re.sub(r',\s*\]', ']', candidate)
                    candidate_fixed = re.sub(r',\s*\}', '}', candidate_fixed)
                    try:
                        parsed = json.loads(candidate_fixed)
                        if isinstance(parsed, list):
                            return parsed
                    except:
                        continue
        return []

    session = _get_session()
    max_attempts = 5

    for attempt in range(max_attempts):
        try:
            resp = session.post(url, json=payload, headers=headers, timeout=timeout)
            if resp.status_code == 429:
                wait = 30 * (attempt + 1)
                print(f"  Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json()

            # 检查实际返回的模型是否是我们请求的
            actual_model = data.get('model', '')
            if 'reasoner' in model.lower() and 'reasoner' not in actual_model.lower():
                print(f"\n  *** 严重: 请求的是 {model}，但返回的是 {actual_model} ***")
                print(f"  *** DeepSeek 可能把 R1 降级成了 chat，终止程序 ***")
                import sys
                sys.exit(1)

            msg = data['choices'][0]['message']
            # R1 的实际回答在 content，思考过程在 reasoning_content
            text_out = msg.get('content', '') or ''
            pairs = _extract_json_from_text(text_out)
            if not pairs:
                # 有时 R1 把结果放在 reasoning_content 里
                reasoning = msg.get('reasoning_content', '') or ''
                if reasoning:
                    pairs = _extract_json_from_text(reasoning)
            return pairs
        except Exception as e:
            print(f"  API error (attempt {attempt+1}/{max_attempts}): {e}")
            # SSL 错误时等久一点，并重建 session
            if "SSL" in str(e) or "EOF" in str(e) or "Connection" in str(e):
                wait = 15 * (attempt + 1)
                print(f"  SSL/连接错误，等待 {wait}s 后重试，重建连接...")
                time.sleep(wait)
                global _session
                _session = None  # 强制重建 session
                session = _get_session()
            else:
                time.sleep(10)

    # 所有重试都失败了，终止程序
    print(f"\n  *** API 连续 {max_attempts} 次失败，终止程序 ***")
    raise RuntimeError(f"API 连续 {max_attempts} 次失败，程序终止")


def step_extract(api_key, model="deepseek-chat", base_url="https://api.deepseek.com",
                 batch_size=5, resume=True, limit=0, concurrency=1, offset=0):
    """用 DeepSeek 从候选段落中提取句对"""
    cand_path = os.path.join(OUTPUT_DIR, "candidates.csv")
    if not os.path.exists(cand_path):
        print("候选文件不存在，先运行 --step candidates")
        return

    # 直接读英语候选文件
    cand_en_path = os.path.join(OUTPUT_DIR, "candidates_en.csv")
    if os.path.exists(cand_en_path):
        candidates = pd.read_csv(cand_en_path)
        print(f"读取英语候选: {cand_en_path} ({len(candidates)} 条)")
    else:
        candidates = pd.read_csv(cand_path)
        print(f"读取全量候选: {cand_path} ({len(candidates)} 条)")
    if limit > 0:
        candidates = candidates.iloc[offset:offset+limit].reset_index(drop=True)
    print(f"候选段落: {len(candidates)} (offset={offset})")

    # 断点续传
    progress_path = os.path.join(OUTPUT_DIR, "extract_progress.json")
    results = []
    done_indices = set()
    if resume and os.path.exists(progress_path):
        with open(progress_path, 'r', encoding='utf-8') as f:
            saved = json.load(f)
            results = saved.get('results', [])
            done_indices = set(saved.get('done_indices', []))
        print(f"从断点恢复: 已完成 {len(done_indices)} 条")

    total_pairs = sum(len(r.get('pairs', [])) for r in results)
    print(f"已提取句对: {total_pairs}")

    # 构建待处理列表
    todo = [(idx, row) for idx, row in candidates.iterrows() if idx not in done_indices]
    print(f"待处理: {len(todo)} 条, 并发数: {concurrency}")

    import concurrent.futures

    def _process_one(idx_row):
        idx, row = idx_row
        text = str(row['text'])
        pairs = call_llm(text, api_key, model, base_url)
        return {
            'idx': int(idx),
            'pdf_name': row['pdf_name'],
            'pages': row['pages'],
            'language': row.get('primary_language', 'unknown'),
            'pairs': pairs,
        }

    aborted = False
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {executor.submit(_process_one, item): item for item in todo}
            for future in concurrent.futures.as_completed(futures):
                idx, row = futures[future]
                try:
                    result = future.result()
                    n_pairs = len(result.get('pairs', []))
                    pdf = str(row['pdf_name'])[:60]
                    print(f"  [{len(done_indices)+1}/{len(candidates)}] {pdf} -> {n_pairs} 对")

                    results.append(result)
                    done_indices.add(idx)
                    total_pairs += n_pairs

                    # 每 batch_size 条保存一次
                    if len(done_indices) % batch_size == 0:
                        with open(progress_path, 'w', encoding='utf-8') as f:
                            json.dump({'results': results, 'done_indices': list(done_indices)}, f,
                                      ensure_ascii=False, indent=1)
                        print(f"  [保存进度] 完成: {len(done_indices)}, 总句对: {total_pairs}")
                except (RuntimeError, SystemExit) as e:
                    print(f"\n  *** 致命错误: {e} ***")
                    print(f"  *** 取消所有待处理任务，保存进度后退出 ***")
                    # 取消所有未完成的 future
                    for f in futures:
                        f.cancel()
                    aborted = True
                    break
                except Exception as e:
                    print(f"  ERROR idx={idx}: {e}")
    except Exception as e:
        print(f"\n  *** 执行器异常: {e} ***")
        aborted = True

    # 最终保存
    with open(progress_path, 'w', encoding='utf-8') as f:
        json.dump({'results': results, 'done_indices': list(done_indices)}, f,
                  ensure_ascii=False, indent=1)

    # 展开为 DataFrame
    rows = []
    for r in results:
        for pair in r.get('pairs', []):
            if isinstance(pair, dict) and 'transliteration' in pair and 'translation' in pair:
                rows.append({
                    'pdf_name': r['pdf_name'],
                    'pages': r['pages'],
                    'source_language': r.get('language', 'unknown'),
                    'transliteration': pair['transliteration'],
                    'translation': pair['translation'],
                })

    df = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, "extracted_raw.csv")
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"\n提取完成: {len(df)} 条句对 -> {out_path}")

    if aborted:
        print("\n*** 程序因 API 错误/模型降级而提前终止，进度已保存，下次运行会自动续传 ***")
        import sys
        sys.exit(1)

    return df


def _get_ngrams(text, n=3):
    """把文本拆成 n-gram 集合"""
    text = re.sub(r'\s+', ' ', str(text).lower().strip())
    words = text.split()
    if len(words) < n:
        return set(words)
    return set(tuple(words[i:i+n]) for i in range(len(words) - n + 1))


def _jaccard(set_a, set_b):
    """Jaccard 相似度"""
    if not set_a or not set_b:
        return 0.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return inter / union if union > 0 else 0.0


def _max_similarity(new_ngrams, existing_ngrams_list, threshold=0.7):
    """计算新数据和已有数据的最大相似度，超过阈值提前返回"""
    max_sim = 0.0
    for ex_ng in existing_ngrams_list:
        sim = _jaccard(new_ngrams, ex_ng)
        if sim > max_sim:
            max_sim = sim
        if max_sim >= threshold:
            return max_sim  # 提前退出
    return max_sim


# ============================================================
# Step 4: 质量过滤 & 去重
# ============================================================
def step_filter(sim_threshold=0.7):
    """过滤低质量句对，去重，输出最终训练数据"""
    raw_path = os.path.join(OUTPUT_DIR, "extracted_raw.csv")
    if not os.path.exists(raw_path):
        print("原始提取文件不存在，先运行 --step extract")
        return

    df = pd.read_csv(raw_path)
    print(f"原始句对: {len(df)}")

    # 加载已有训练数据用于去重
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    existing_translits = set()
    for t in train['transliteration'].dropna():
        existing_translits.add(str(t).strip().lower()[:80])

    # 基本清洗
    df = df.dropna(subset=['transliteration', 'translation'])
    df['transliteration'] = df['transliteration'].astype(str).str.strip()
    df['translation'] = df['translation'].astype(str).str.strip()

    # 过滤规则
    keep = pd.Series(True, index=df.index)

    # 1. 转写太短或太长
    tl = df['transliteration'].str.len()
    keep &= (tl >= 10) & (tl <= 2000)

    # 2. 翻译太短或太长
    el = df['translation'].str.len()
    keep &= (el >= 5) & (el <= 2000)

    # 3. 转写必须含连字符音节 (阿卡德语特征)
    keep &= df['transliteration'].str.contains(r'[a-z]-[a-z]', case=False, regex=True)

    # 4. 翻译必须是英文 (含常见英文词)
    eng_check = df['translation'].str.contains(
        r'\b(the|a|an|of|to|in|for|with|from|he|she|they|his|her|is|was|has|had|will|'
        r'shall|may|not|and|or|but|this|that|who|which|silver|gold|seal|son|gave|said)\b',
        case=False, regex=True
    )
    keep &= eng_check

    # 5. 去掉翻译中还是阿卡德语的 (有时 LLM 搞混)
    akk_in_trans = df['translation'].apply(akkadian_density) > 0.15
    keep &= ~akk_in_trans

    # 6. 精确去重 (与已有训练数据)
    is_dup = df['transliteration'].str.lower().str[:80].isin(existing_translits)
    keep &= ~is_dup

    # 7. 内部去重
    df_filtered = df[keep].copy()
    df_filtered = df_filtered.drop_duplicates(
        subset=['transliteration'], keep='first'
    ).reset_index(drop=True)

    # 8. 模糊去重: n-gram Jaccard 相似度
    print(f"\n模糊去重 (3-gram Jaccard, 阈值={sim_threshold})...")
    # 构建已有数据的 n-gram 索引 (train + Sentences)
    existing_texts = list(train['transliteration'].dropna().astype(str))
    sent_path = os.path.join(DATA_DIR, "Sentences_Oare_FirstWord_LinNum.csv")
    if os.path.exists(sent_path):
        sent = pd.read_csv(sent_path)
        # Sentences 表没有 transliteration 列，但有 first_word_spelling
        # 用 train 的就够了
    existing_ngrams = [_get_ngrams(t) for t in existing_texts]
    print(f"  已有数据 n-gram 索引: {len(existing_ngrams)} 条")

    similarities = []
    fuzzy_keep = []
    for i, row in df_filtered.iterrows():
        ng = _get_ngrams(row['transliteration'])
        sim = _max_similarity(ng, existing_ngrams, sim_threshold)
        similarities.append(sim)
        fuzzy_keep.append(sim < sim_threshold)

    df_filtered['max_similarity'] = similarities
    df_filtered['is_novel'] = fuzzy_keep

    n_fuzzy_dup = sum(1 for x in fuzzy_keep if not x)
    print(f"  模糊重复: {n_fuzzy_dup} 条 (相似度 >= {sim_threshold})")
    print(f"  新颖数据: {sum(fuzzy_keep)} 条")

    # 分别输出
    novel_df = df_filtered[df_filtered['is_novel']].copy()
    familiar_df = df_filtered[~df_filtered['is_novel']].copy()

    print(f"\n过滤结果:")
    print(f"  原始: {len(df)}")
    print(f"  基础过滤后: {len(df_filtered)}")
    print(f"  新颖数据 (模型没见过): {len(novel_df)}")
    print(f"  相似数据 (模型可能学过): {len(familiar_df)}")

    # 输出新颖数据 (推荐用于微调)
    out_path = os.path.join(OUTPUT_DIR, "pub_extra_train.csv")
    novel_df[['transliteration', 'translation', 'max_similarity']].to_csv(
        out_path, index=False, encoding='utf-8-sig'
    )
    print(f"\n新颖数据 (推荐微调): {len(novel_df)} 条 -> {out_path}")

    # 也输出相似数据 (可选用于强化已有知识)
    familiar_path = os.path.join(OUTPUT_DIR, "pub_extra_familiar.csv")
    familiar_df[['transliteration', 'translation', 'max_similarity']].to_csv(
        familiar_path, index=False, encoding='utf-8-sig'
    )
    print(f"相似数据 (模型可能学过): {len(familiar_df)} 条 -> {familiar_path}")

    # 输出全部通过基础过滤的 (带相似度标记)
    all_path = os.path.join(OUTPUT_DIR, "pub_extra_all.csv")
    df_filtered[['transliteration', 'translation', 'max_similarity', 'is_novel']].to_csv(
        all_path, index=False, encoding='utf-8-sig'
    )
    print(f"全部数据 (带标记): {len(df_filtered)} 条 -> {all_path}")

    # 样例
    print("\n新颖数据样例:")
    for i in range(min(5, len(novel_df))):
        r = novel_df.iloc[i]
        print(f"  [{i}] sim={r['max_similarity']:.3f} {r['transliteration'][:70]}...")
        print(f"      -> {r['translation'][:70]}...")
        print()

    return novel_df


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="从 publications.csv 提取额外训练数据")
    p.add_argument("--step", type=str, required=True,
                   choices=["candidates", "extract", "filter", "all"],
                   help="执行哪一步")
    p.add_argument("--api_key", type=str, default=None,
                   help="DeepSeek API key (step=extract 时需要)")
    p.add_argument("--model", type=str, default="deepseek-chat",
                   help="模型名, 默认 deepseek-chat")
    p.add_argument("--base_url", type=str, default="https://api.deepseek.com",
                   help="API base URL")
    p.add_argument("--batch_size", type=int, default=5,
                   help="每多少条保存一次进度")
    p.add_argument("--limit", type=int, default=0,
                   help="只处理前N条候选段落, 0=全部")
    p.add_argument("--concurrency", type=int, default=5,
                   help="并发请求数, 默认5")
    p.add_argument("--offset", type=int, default=0,
                   help="从第几条开始, 默认0")
    p.add_argument("--data_dir", type=str, default=None,
                   help="原始竞赛数据目录, 默认 ../../deep-past-initiative-machine-translation")
    args = p.parse_args()

    if args.data_dir:
        DATA_DIR = os.path.abspath(args.data_dir)

    if args.step == "candidates" or args.step == "all":
        step_candidates()

    if args.step == "extract" or args.step == "all":
        if not args.api_key:
            args.api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not args.api_key:
            print("ERROR: --api_key 或环境变量 DEEPSEEK_API_KEY 必须设置")
            exit(1)
        step_extract(args.api_key, args.model, args.base_url, args.batch_size,
                     limit=args.limit, concurrency=args.concurrency,
                     offset=args.offset)

    if args.step == "filter" or args.step == "all":
        step_filter()
