# Inference (Ensemble + MBR Decoding)

中文版见 [README.md](README.md)。

Both silver-medal submissions run on **dual T4 GPUs** in a Kaggle Notebook,
finishing in about 6 hours.

| Submission | Score | Script | Models |
|---|---|---|---|
| 🏆 4 base ensemble | 36.1 | `quad_4base_36.1/quad_model_dual_gpu.py` | 34x + mbr-v2 + lora-mbr-v2-v2 + lora-mbr-v6 |
| 2 base + 1 large | 36.0 | `triple_2base_1large_36.0/triple_model_dual_gpu.py` | large + 34x + mbr-v2 |

## Shared Core Idea

1. **Multi-candidate generation**: each model generates a batch of candidate
   translations via beam search + multi-temperature sampling.
2. **MBR decoding**: pool all candidates from all models (cap=48), score them
   pairwise with `geo_mean(sentence-BLEU, chrF++)` (= the competition metric), and
   pick the candidate with the highest average score as the final output.
3. **Dual-T4 parallelism**: assign models across the two GPUs in rounds to fit
   multiple models within the 9h limit (~6h actual).

## 🏆 4 base ensemble (36.1, selected)

```
Round 1 (parallel): GPU0=Model-A-34x, GPU1=Model-B-v2
Round 2 (parallel): GPU0=Model-C-lora-v2-v2, GPU1=Model-D-lora-v6
Phase 3: merge candidates → postprocess → MBR
```
- Per model: beam=6 candidates + sampling 3×2 temps = 12 candidates; ~48 total
- All four models are ByT5-base (~580M)

Before running, replace the 4 model paths in the script with your own:
```python
ModelConfig(path="<byt5-akkadian-optimized-34x>",  label="Model-A-34x", repetition_penalty=1.2),
ModelConfig(path="<byt5-akkadian-mbr-v2>",         label="Model-B-v2",  repetition_penalty=1.1),
ModelConfig(path="<lora-mbr-v2-v2/merged>",        label="Model-C-lora-v2-v2"),
ModelConfig(path="<lora-mbr-v6/merged>",           label="Model-D-lora-v6"),
```
> Model-C / Model-D paths contain a `YOUR_USERNAME` placeholder — replace with the
> path to your own dataset uploaded to Kaggle.

## 2 base + 1 large (36.0)

```
Round 1 (parallel): GPU0=large, GPU1=base-A(34x)
Round 2 (data-parallel): base-B(mbr-v2) runs half the data on each GPU
Phase 3: merge candidates → postprocess → MBR
```
- **large**: beam=8, sample=0 → 8 candidates (pure beam, no sampling; large is slower,
  so sampling is skipped to save time)
- **34x / mbr-v2**: beam=6 + sampling 3×2 temps = 12 candidates each
- MBR pool cap = 48

> Before running, replace the private path placeholders in the script (keep the public
> paths `assiaben` / `mattiaangeli` / `simjeg` as-is):
> - large model path (around line 77): `/kaggle/input/datasets/YOUR_USERNAME/lora-large-stage2-model/merged`
>   → set to your uploaded byt5-large model path
> - wheel paths (top-of-file pip comments, around line 3): `YOUR_USERNAME/sacrebleu-wheels`
>   → set to your own uploaded wheel dataset (or just `pip install sacrebleu portalocker` if online)

> This script was extracted directly from the code cell of the actual submitted
> Kaggle notebook (`2base+1large.ipynb`), so the config matches what was submitted
> (large = beam=8 pure beam). The top-of-file comment preserves the dependency
> install commands from the notebook's first cell (offline wheels for
> sacrebleu / optimum / sentencepiece).

## Postprocessing (shared by both scripts)
- Collapse consecutive `<gap>` markers
- Remove grammatical annotations like `(fem.)` / `(plur.)`
- Roman numeral months → Arabic numbers (Month XII → Month 12)
- Repeated word/phrase deduplication
- Decimals → Unicode fractions (0.5 → ½)

## Output
`submission.csv` (written to the Kaggle working directory).
