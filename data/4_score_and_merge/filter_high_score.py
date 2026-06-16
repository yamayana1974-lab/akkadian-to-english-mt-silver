"""
从全量带分数数据中筛选高质量子集（默认 geo_score >= 34）。
==========================================================
输入: all_data_deduped.csv (由 count_all_data.py 生成，含 geo_score 列)
输出: high_score_above_34.csv

下游:
  - byt5-large 阶段2 / lora-mbr-v6 的训练数据
  - 再经 split_val.py 切成 train/val

用法:
  python filter_high_score.py                       # 默认阈值 34
  python filter_high_score.py --threshold 40        # 改阈值
  python filter_high_score.py --input all_data_deduped.csv --output high_score_above_34.csv
"""
import argparse
import pandas as pd


def main(args):
    df = pd.read_csv(args.input)
    print(f"输入: {len(df)} 条 ({args.input})")

    if "geo_score" not in df.columns:
        raise ValueError("输入文件缺少 geo_score 列，请先用 filter_train_data.py 打分")

    out = df[df["geo_score"] >= args.threshold].reset_index(drop=True)
    out = out.sort_values("geo_score", ascending=False).reset_index(drop=True)

    print(f"geo_score >= {args.threshold}: {len(out)} 条")
    print(f"分数范围: {out['geo_score'].min():.2f} ~ {out['geo_score'].max():.2f}")

    out.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"已保存: {args.output} ({len(out)} 条)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, default="all_data_deduped.csv")
    p.add_argument("--output", type=str, default="high_score_above_34.csv")
    p.add_argument("--threshold", type=float, default=34.0)
    args = p.parse_args()
    main(args)
