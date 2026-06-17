# 推理（集成 + MBR 解码）

两份银牌提交，均在 Kaggle Notebook 的 **双 T4 GPU** 上运行，约 6 小时跑完。

| 提交 | 分数 | 脚本 | 模型组成 |
|---|---|---|---|
| 🏆 4 base 集成 | 36.1 | `quad_4base_36.1/quad_model_dual_gpu.py` | 34x + mbr-v2 + lora-mbr-v2-v2 + lora-mbr-v6 |
| 2 base + 1 large | 36.0 | `triple_2base_1large_36.0/triple_model_dual_gpu.py` | large + 34x + mbr-v2 |

## 共同核心思路

1. **多候选生成**: 每个模型用 beam search + 多温度采样生成一批候选译文。
2. **MBR 解码**: 把所有模型的候选合并成一个池（cap=48），两两计算
   `geo_mean(sentence-BLEU, chrF++)`（= 比赛指标），选平均得分最高的候选作为最终输出。
3. **双 T4 并行**: 分轮把模型分配到两张卡上并行推理，在 9h 限制内塞下多个模型（实际约 6h 跑完）。

## 🏆 4 base 集成（36.1，最终选定）

```
Round 1 (并行): GPU0=Model-A-34x, GPU1=Model-B-v2
Round 2 (并行): GPU0=Model-C-lora-v2-v2, GPU1=Model-D-lora-v6
Phase 3: 合并候选 → 后处理 → MBR
```
- 每模型: beam=6候选 + 采样3×2温度 = 12候选，4模型共约48候选
- 4个模型全是 ByT5-base（~580M）

运行前需把脚本中 4 个模型路径改成你自己的：
```python
ModelConfig(path="<byt5-akkadian-optimized-34x>",  label="Model-A-34x", repetition_penalty=1.2),
ModelConfig(path="<byt5-akkadian-mbr-v2>",         label="Model-B-v2",  repetition_penalty=1.1),
ModelConfig(path="<lora-mbr-v2-v2/merged>",        label="Model-C-lora-v2-v2"),
ModelConfig(path="<lora-mbr-v6/merged>",           label="Model-D-lora-v6"),
```
> 脚本里 Model-C / Model-D 的路径含 `YOUR_USERNAME` 占位符，替换成你上传到 Kaggle 的数据集路径。

## 2 base + 1 large（36.0）

```
Round 1 (并行): GPU0=large, GPU1=base-A(34x)
Round 2 (数据并行): base-B(mbr-v2) 在两张卡上各跑一半数据
Phase 3: 合并候选 → 后处理 → MBR
```
- **large**: beam=8, sample=0 → 8候选（纯 beam，无随机性；large 较慢，省采样时间）
- **34x / mbr-v2**: beam=6 + 采样3×2温度 = 各12候选
- MBR pool cap = 48

> 运行前需替换脚本中的私有路径占位符（`assiaben` / `mattiaangeli` / `simjeg` 等公开路径保持原样）：
> - large 模型路径（line 77 附近）: `/kaggle/input/datasets/YOUR_USERNAME/lora-large-stage2-model/merged`
>   → 改成你上传的 byt5-large 自训模型路径
> - wheel 包路径（文件顶部 pip 注释, line 3 附近）: `YOUR_USERNAME/sacrebleu-wheels`
>   → 改成你自己上传的 wheel 数据集（或在联网环境直接 `pip install sacrebleu portalocker`）

> 本脚本由真实提交的 Kaggle notebook（`2base+1large.ipynb`）的代码 cell 直接提取，
> 配置与实际提交一致（large 为 beam=8 纯beam）。文件顶部注释保留了 notebook 首个 cell 的
> 依赖安装命令（sacrebleu / optimum / sentencepiece 离线 wheel）。

## 后处理（两份脚本共用）
- 合并连续 `<gap>` 标记
- 去除语法标注 `(fem.)` / `(plur.)` 等
- 罗马数字月份转阿拉伯数字（Month XII → Month 12）
- 重复词/短语去重
- 小数转 Unicode 分数（0.5 → ½）

## 输出
`submission.csv`（写到 Kaggle working 目录）。
