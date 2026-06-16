"""
用 deepseek-reasoner 提取前20条候选段落，和 chat 模型做对比。
读 candidates.csv，取前20条，逻辑和最初 chat 模型一样。
"""
import os, re, json, time, requests
import pandas as pd
import concurrent.futures

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "pub_extracted")
CAND_PATH = os.path.join(OUTPUT_DIR, "candidates.csv")

PROMPT = """You are an expert Assyriologist. Given the following OCR text from an academic publication about Old Assyrian texts, extract ALL pairs of (Akkadian transliteration, English translation).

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


def extract_json(raw):
    """从R1输出中提取JSON数组"""
    if not raw or not raw.strip():
        return []
    try:
        p = json.loads(raw)
        if isinstance(p, list): return p
        if isinstance(p, dict):
            for k in ['pairs','data','results','translations']:
                if k in p and isinstance(p[k], list): return p[k]
    except: pass
    # 从后往前找 [...]
    for m in reversed(list(re.finditer(r'\[', raw))):
        depth, end = 0, m.start()
        for i in range(m.start(), len(raw)):
            if raw[i] == '[': depth += 1
            elif raw[i] == ']':
                depth -= 1
                if depth == 0: end = i + 1; break
        candidate = raw[m.start():end]
        try:
            p = json.loads(candidate)
            if isinstance(p, list) and len(p) > 0: return p
        except:
            fixed = re.sub(r',\s*\]', ']', re.sub(r',\s*\}', '}', candidate))
            try:
                p = json.loads(fixed)
                if isinstance(p, list): return p
            except: continue
    return []


def call_r1(text, api_key):
    url = "https://api.deepseek.com/v1/chat/completions"
    prompt = PROMPT.format(text=text[:12000])
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": "deepseek-reasoner", "messages": [{"role": "user", "content": prompt}], "max_tokens": 8192}

    for attempt in range(3):
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=300)
            if resp.status_code == 429:
                time.sleep(30 * (attempt + 1)); continue
            resp.raise_for_status()
            msg = resp.json()['choices'][0]['message']
            content = msg.get('content', '') or ''
            reasoning = msg.get('reasoning_content', '') or ''
            # 调试: 打印原始返回
            print(f"  [DEBUG] content长度={len(content)}, reasoning长度={len(reasoning)}")
            print(f"  [DEBUG] content前500字: {content[:500]}")
            if not content.strip() and reasoning:
                print(f"  [DEBUG] reasoning前500字: {reasoning[:500]}")
            pairs = extract_json(content)
            if not pairs:
                pairs = extract_json(reasoning)
            return pairs
        except Exception as e:
            print(f"  API error (attempt {attempt+1}): {e}")
            time.sleep(10)
    return []


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--api_key", required=True)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--concurrency", type=int, default=5)
    args = p.parse_args()

    candidates = pd.read_csv(CAND_PATH)
    candidates = candidates.head(args.limit)
    print(f"候选段落: {len(candidates)} (从 candidates.csv 前 {args.limit} 条)")

    results = []

    def process(idx_row):
        idx, row = idx_row
        return idx, row['pdf_name'], call_r1(str(row['text']), args.api_key)

    todo = list(candidates.iterrows())
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = {ex.submit(process, item): item for item in todo}
        for fut in concurrent.futures.as_completed(futs):
            idx, pdf, pairs = fut.result()
            print(f"  [{len(results)+1}/{len(todo)}] {str(pdf)[:60]} -> {len(pairs)} 对")
            for pair in pairs:
                if isinstance(pair, dict) and 'transliteration' in pair and 'translation' in pair:
                    results.append(pair)

    df = pd.DataFrame(results)
    out = os.path.join(OUTPUT_DIR, "extracted_r1.csv")
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f"\n完成: {len(df)} 条 -> {out}")


if __name__ == "__main__":
    main()
