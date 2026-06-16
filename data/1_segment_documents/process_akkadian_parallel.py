"""
DeepSeek-R1 阿卡德语文档切分脚本（并发 + 断点续传）
=====================================================
把官方 train.csv 的文档级 (transliteration, translation) 用 DeepSeek-R1
切分成句子级对齐句对，输出 akkadian_segmented_full.xlsx。

这是 19k 训练数据的主来源（支线1 第一步）。
下游: split_data.py -> train_9k.csv -> filter_train_data.py

API Key 通过环境变量提供（不要硬编码）：
  Windows (PowerShell):  $env:DEEPSEEK_API_KEY="sk-xxxx"
  Linux/Mac:             export DEEPSEEK_API_KEY=sk-xxxx

用法:
  python process_akkadian_parallel.py \
      --input ../../deep-past-initiative-machine-translation/train.csv \
      --output akkadian_segmented_full.xlsx \
      --workers 8
"""
import pandas as pd
from openai import OpenAI
import json
import time
import sys
import io
import os
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# ── API Key 从环境变量读取，绝不硬编码 ──
API_KEY = os.environ.get("DEEPSEEK_API_KEY")
if not API_KEY:
    print("ERROR: 请先设置环境变量 DEEPSEEK_API_KEY")
    sys.exit(1)

client = OpenAI(api_key=API_KEY, base_url="https://api.deepseek.com")
save_lock = threading.Lock()


def split_sentences(transliteration, translation, max_retries=5):
    prompt = f"""You are an expert in Akkadian language (cuneiform transliteration) and English translation alignment.

Please segment the following Akkadian transliteration and its corresponding English translation into aligned sentence pairs.

Segmentation principles:
1. Segment by complete semantic units — each sub-clause should express one independent meaning.
2. The Akkadian and English MUST strictly correspond one-to-one.
3. Do NOT add, delete, or modify any content — only segment.
4. If the text is already a single sentence, return it as one pair.

Akkadian transliteration: {transliteration}
English translation: {translation}

Here is an example of correct segmentation:
Input Akkadian: KIŠIB ma-nu-ba-lúm-a-šur DUMU ṣí-lá-{{d}}IM KIŠIB šu-{{d}}EN.LÍL DUMU ma-nu-ki-a-šur KIŠIB MAN-a-šur DUMU a-ta-a 0.3333 ma-na 2 GÍN KÙ.BABBAR SIG5 i-ṣé-er PUZUR4-a-šur DUMU a-ta-a a-lá-hu-um i-šu iš-tù ha-muš-tim ša ì-lí-dan ITU.KAM ša ke-na-tim li-mu-um e-na-sú-in a-na ITU 14 ha-am-ša-tim i-ša-qal šu-ma lá iš-qú-ul 1.5 GÍN.TA a-na 1 ma-na-im i-na ITU.1.KAM ṣí-ib-tám ú-ṣa-áb
Input English: Seal of Mannum-balum-Aššur son of Ṣilli-Adad, seal of Šu-Illil son of Mannum-kī-Aššur, seal of Puzur-Aššur son of Ataya. Puzur-Aššur son of Ataya owes 22 shekels of good silver to Ali-ahum. Reckoned from the week of Ilī-dan, month of Ša-kēnātim, in the eponymy of Enna-Suen, he will pay in 14 weeks. If he has not paid in time, he will add interest at the rate 1.5 shekel per mina per month.
Correct output:
[
  {{"akkadian": "KIŠIB ma-nu-ba-lúm-a-šur DUMU ṣí-lá-{{d}}IM KIŠIB šu-{{d}}EN.LÍL DUMU ma-nu-ki-a-šur KIŠIB MAN-a-šur DUMU a-ta-a", "english": "Seal of Mannum-balum-Aššur son of Ṣilli-Adad, seal of Šu-Illil son of Mannum-kī-Aššur, seal of Puzur-Aššur son of Ataya."}},
  {{"akkadian": "0.3333 ma-na 2 GÍN KÙ.BABBAR SIG5 i-ṣé-er PUZUR4-a-šur DUMU a-ta-a a-lá-hu-um i-šu", "english": "Puzur-Aššur son of Ataya owes 22 shekels of good silver to Ali-ahum."}},
  {{"akkadian": "iš-tù ha-muš-tim ša ì-lí-dan ITU.KAM ša ke-na-tim li-mu-um e-na-sú-in a-na ITU 14 ha-am-ša-tim i-ša-qal", "english": "Reckoned from the week of Ilī-dan, month of Ša-kēnātim, in the eponymy of Enna-Suen, he will pay in 14 weeks."}},
  {{"akkadian": "šu-ma lá iš-qú-ul 1.5 GÍN.TA a-na 1 ma-na-im i-na ITU.1.KAM ṣí-ib-tám ú-ṣa-áb", "english": "If he has not paid in time, he will add interest at the rate 1.5 shekel per mina per month."}}
]

Now segment the input above. Respond ONLY with a valid JSON array. Do not include any other text."""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="deepseek-reasoner",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            text = response.choices[0].message.content.strip()
            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
            return json.loads(text.strip())
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "rate" in err_str.lower():
                wait_time = 30 * (attempt + 1)
                print(f"  [限流] 第{attempt+1}次重试，等待 {wait_time} 秒...")
                sys.stdout.flush()
                time.sleep(wait_time)
            else:
                print(f"  [Error] {e}")
                sys.stdout.flush()
                if attempt < max_retries - 1:
                    time.sleep(5)
                else:
                    return None
    return None


def process_one_row(args):
    """处理单行，返回 (index, results_list)"""
    index, transliteration, translation, oare_id = args
    segmented = split_sentences(str(transliteration), str(translation))
    results = []
    if segmented and isinstance(segmented, list):
        for item in segmented:
            akk = item.get('akkadian', '').strip()
            eng = item.get('english', '').strip()
            if akk and eng:
                results.append([akk, eng, oare_id])
        print(f"  [{index+1}] 切分出 {len(results)} 条句对")
    else:
        results.append([str(transliteration), str(translation), oare_id])
        print(f"  [{index+1}] 保留原文（未切分）")
    sys.stdout.flush()
    return index, results


def main(args):
    input_csv = args.input
    output_excel = args.output
    progress_file = args.progress
    max_workers = args.workers

    print(f"正在读取数据: {input_csv}")
    sys.stdout.flush()
    df = pd.read_csv(input_csv)
    total_rows = len(df)

    COLUMNS = ["阿卡德语原文", "英文翻译", "oare_id"]

    # 断点续传
    done_indices = set()
    all_segmented_data = []
    if os.path.exists(progress_file):
        with open(progress_file, 'r', encoding='utf-8') as f:
            progress = json.load(f)
            done_indices = set(progress.get('done_indices', []))
        if os.path.exists(output_excel):
            existing_df = pd.read_excel(output_excel)
            if 'oare_id' not in existing_df.columns:
                existing_df['oare_id'] = ''
            all_segmented_data = existing_df[COLUMNS].values.tolist()
        print(f"检测到上次进度，已完成 {len(done_indices)} 行，已有 {len(all_segmented_data)} 条句对")
    else:
        print("从头开始处理")

    # 构建待处理任务
    tasks = []
    for index, row in df.iterrows():
        if index in done_indices:
            continue
        if pd.isna(row['transliteration']) or pd.isna(row['translation']):
            done_indices.add(index)
            continue
        oare_id = str(row['oare_id']) if pd.notna(row['oare_id']) else ''
        tasks.append((index, row['transliteration'], row['translation'], oare_id))

    print(f"总计: {total_rows} 行，待处理: {len(tasks)} 行，并发数: {max_workers}")
    print("=" * 50)
    sys.stdout.flush()

    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_one_row, task): task[0] for task in tasks}

        for future in as_completed(futures):
            idx = futures[future]
            try:
                index, results = future.result()
                with save_lock:
                    all_segmented_data.extend(results)
                    done_indices.add(index)
                    completed += 1

                    # 每 20 条存档
                    if completed % 20 == 0:
                        temp_df = pd.DataFrame(all_segmented_data, columns=COLUMNS)
                        temp_df.to_excel(output_excel, index=False)
                        with open(progress_file, 'w', encoding='utf-8') as f:
                            json.dump({'done_indices': list(done_indices)}, f)
                        print(f"  [存档] 完成 {completed}/{len(tasks)}，累计 {len(all_segmented_data)} 条句对")
                        sys.stdout.flush()

            except Exception as e:
                print(f"  [Error] 行 {idx}: {e}")
                sys.stdout.flush()

    # 最终保存
    print("\n" + "=" * 50)
    print("全部处理完毕！保存最终文件...")
    final_df = pd.DataFrame(all_segmented_data, columns=COLUMNS)
    final_df.to_excel(output_excel, index=False)
    if os.path.exists(progress_file):
        os.remove(progress_file)
    print(f"最终结果: {output_excel}")
    print(f"共 {len(all_segmented_data)} 条句对")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="DeepSeek-R1 阿卡德语文档切分")
    p.add_argument("--input", type=str,
                   default="../../deep-past-initiative-machine-translation/train.csv",
                   help="官方文档级 train.csv 路径")
    p.add_argument("--output", type=str, default="akkadian_segmented_full.xlsx",
                   help="切分结果输出 xlsx")
    p.add_argument("--progress", type=str, default="akkadian_progress_parallel.json",
                   help="断点续传进度文件")
    p.add_argument("--workers", type=int, default=8, help="并发线程数")
    args = p.parse_args()
    main(args)
