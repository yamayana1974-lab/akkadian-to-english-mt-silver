# Kaggle 提交环境依赖(在notebook首个cell用!pip安装):
# 注: simjeg/optimum-113 是 Kaggle 公开数据集，可直接挂载使用；
#     YOUR_USERNAME/sacrebleu-wheels 需替换为你自己上传的 wheel 包
# !pip install --no-deps /kaggle/input/datasets/YOUR_USERNAME/sacrebleu-wheels/sacrebleu-2.6.0-py3-none-any.whl
# !pip install --no-deps /kaggle/input/datasets/simjeg/optimum-113/optimum-1.13.2-py3-none-any.whl
# !pip install --no-deps /kaggle/input/datasets/YOUR_USERNAME/sacrebleu-wheels/portalocker-3.2.0-py3-none-any.whl
# !pip install sentencepiece

# ============================================================
# Triple Model Dual-GPU: 1 large + 2 base
#
# T4x2 分配:
#   Round 1: GPU0=large, GPU1=base-A (并行)
#   Round 2: GPU0=base-B, GPU1=base-B (数据并行, 各跑一半)
#   Phase 3: 合并候选 -> 后处理 -> MBR (多进程)
#
# large (v1, 33.7): beam=8, sample=0 = 8 候选 (纯beam, 无随机性)
# base-A (34x):     beam=6, sample=3x2temp = 12 候选
# base-B (mbr-v2):  beam=6, sample=3x2temp = 12 候选
# MBR pool cap: 48
# ============================================================

import os, gc, re, json, math, random, logging, warnings, time
from pathlib import Path
from dataclasses import dataclass, field
from contextlib import nullcontext
from typing import List, Tuple, Dict
import threading
from multiprocessing import Pool as MPPool

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from tqdm.auto import tqdm
import sacrebleu

warnings.filterwarnings("ignore")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

def _cuda_bf16_supported() -> bool:
    if not torch.cuda.is_available(): return False
    try: return bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except: return False

def _best_amp_ctx(device, enabled):
    if not enabled or device.type != "cuda": return nullcontext()
    if _cuda_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda", dtype=torch.float16)

# -- Config --
@dataclass
class ModelConfig:
    path: str
    label: str
    repetition_penalty: float = 1.1
    num_beam_cands: int = 6
    num_sample_cands_per_temp: int = 3
    sample_temperatures: List[float] = field(default_factory=lambda: [0.7, 1.0])
    sample_top_p: float = 0.92
    batch_size: int = 2  # per-model batch size, large用1, base用2

@dataclass
class EnsembleMBRConfig:
    test_data_path: str = "/kaggle/input/competitions/deep-past-initiative-machine-translation/test.csv"
    output_dir:     str = "/kaggle/working/"

    # 3 models: large + 2 base
    # Round 1: models[0]=large@GPU0, models[1]=base-A@GPU1 (并行)
    # Round 2: models[2]=base-B@GPU0 (单卡)
    models: List[ModelConfig] = field(default_factory=lambda: [
        ModelConfig(
            path="/kaggle/input/datasets/YOUR_USERNAME/lora-large-stage2-model/merged",
            label="Model-A-large",
            repetition_penalty=1.1,
            num_beam_cands=8,
            num_sample_cands_per_temp=0,   # large只用beam不sampling, 8候选
            sample_temperatures=[0.7, 1.0],
            batch_size=2,                  # large模型bs=2, OOM自动降到1
        ),
        ModelConfig(
            path="/kaggle/input/datasets/assiaben/final-byt5/byt5-akkadian-optimized-34x",
            label="Model-B-34x",
            repetition_penalty=1.2,
            num_beam_cands=6,
            num_sample_cands_per_temp=3,
            sample_temperatures=[0.7, 1.0],
            batch_size=3,                  # base模型bs=3 (T4 16GB beam=6够用)
        ),
        ModelConfig(
            path="/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr-v2/pytorch/default/1",
            label="Model-C-v2",
            repetition_penalty=1.1,
            num_beam_cands=6,
            num_sample_cands_per_temp=3,
            sample_temperatures=[0.7, 1.0],
            batch_size=3,                  # base模型bs=3
        ),
    ])

    max_input_length: int   = 512
    max_new_tokens:   int   = 256
    batch_size:       int   = 1      # T4 16GB, large需要bs=1
    num_workers:      int   = 2
    num_buckets:      int   = 6
    num_beams:        int   = 8
    length_penalty:   float = 0.8
    early_stopping:   bool  = True
    mbr_pool_cap:     int   = 48
    use_mixed_precision:    bool = True
    use_better_transformer: bool = True
    use_bucket_batching:    bool = True
    use_adaptive_beams:     bool = True
    checkpoint_freq: int = 200
    num_gpus: int = 2

    def __post_init__(self):
        n_avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.num_gpus = min(self.num_gpus, max(n_avail, 1))
        self.devices = [torch.device(f"cuda:{i}") for i in range(self.num_gpus)] \
                       if n_avail > 0 else [torch.device("cpu")]
        Path(self.output_dir).mkdir(exist_ok=True, parents=True)
        if not torch.cuda.is_available():
            self.use_mixed_precision = False
            self.use_better_transformer = False
        self.use_amp = bool(self.use_mixed_precision and torch.cuda.is_available())

def setup_logging(output_dir):
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    for h in logging.root.handlers[:]: logging.root.removeHandler(h)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(Path(output_dir) / "triple_dual_gpu.log")])
    return logging.getLogger("triple_dual_gpu")

# -- Preprocessing --
_V2 = re.compile(r"([aAeEiIuU])(?:2|₂)")
_V3 = re.compile(r"([aAeEiIuU])(?:3|₃)")
_ACUTE = str.maketrans({"a":"á","e":"é","i":"í","u":"ú","A":"Á","E":"É","I":"Í","U":"Ú"})
_GRAVE = str.maketrans({"a":"à","e":"è","i":"ì","u":"ù","A":"À","E":"È","I":"Ì","U":"Ù"})
def _ascii_to_diacritics(s):
    s = s.replace("sz","š").replace("SZ","Š").replace("s,","ṣ").replace("S,","Ṣ")
    s = s.replace("t,","ṭ").replace("T,","Ṭ")
    s = _V2.sub(lambda m: m.group(1).translate(_ACUTE), s)
    return _V3.sub(lambda m: m.group(1).translate(_GRAVE), s)

_ALLOWED_FRACS = [(1/6,"0.16666"),(1/4,"0.25"),(1/3,"0.33333"),
    (1/2,"0.5"),(2/3,"0.66666"),(3/4,"0.75"),(5/6,"0.83333")]
_FRAC_TOL = 2e-3
_FLOAT_RE = re.compile(r"(?<![\w/])(\d+\.\d{6,})(?![\w/])")
def _canon_decimal(x):
    ip = int(math.floor(x+1e-12)); frac = x - ip
    best = min(_ALLOWED_FRACS, key=lambda t: abs(frac-t[0]))
    if abs(frac-best[0]) <= _FRAC_TOL:
        d = best[1]; return d if ip==0 else (f"{ip}{d[1:]}" if d.startswith("0.") else f"{ip}+{d}")
    return f"{x:.5f}".rstrip("0").rstrip(".")

_TAG_BIGGAP_RE = re.compile(r"<\s*big[\s_\-]*gap\s*>", re.I)
_TAG_GAP_RE = re.compile(r"<\s*gap\s*>", re.I)
_BARE_BIGGAP = re.compile(r"\bbig[\s_\-]*gap\b", re.I)
_ELLIPSIS_RE = re.compile(r"(?:\.{3,}|…+|\[\.+\])")
_BRACKET_X_RE = re.compile(r"(\[\s*x\s*\]|\(\s*x\s*\))", re.I)
_XTOKEN_RUN_RE = re.compile(r"\bx(?:\s+x)+\b", re.I)
_XRUN_RE = re.compile(r"(?<!\w)x{2,}(?!\w)", re.I)
_XTOK_RE = re.compile(r"(?<!\w)x(?!\w)", re.I)
_WS_RE = re.compile(r"\s+")
def _normalize_gaps(t):
    for p in [_TAG_BIGGAP_RE,_TAG_GAP_RE,_BARE_BIGGAP,_XTOKEN_RUN_RE,
              _ELLIPSIS_RE,_BRACKET_X_RE,_XRUN_RE,_XTOK_RE]:
        t = p.sub("<gap>", t)
    return t

_CHAR_TRANS = str.maketrans({"ḫ":"h","Ḫ":"H","ʾ":"","₀":"0","₁":"1","₂":"2","₃":"3",
    "₄":"4","₅":"5","₆":"6","₇":"7","₈":"8","₉":"9","—":"-","–":"-"})
_DET_RE = re.compile(r"\(([A-Za-z0-9]{1,4})\)")
_PN_RE = re.compile(r"\bPN\b")

class OptimizedPreprocessor:
    def preprocess_batch(self, texts):
        s = pd.Series(texts).fillna("").astype(str)
        s = s.apply(_ascii_to_diacritics)
        s = s.str.replace(_DET_RE, r"{\1}", regex=True)
        s = s.apply(_normalize_gaps)
        s = s.str.translate(_CHAR_TRANS)
        s = s.str.replace("ₓ", "", regex=False)
        s = s.str.replace(_FLOAT_RE, lambda m: _canon_decimal(float(m.group(1))), regex=True)
        s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
        return s.tolist()

# -- Postprocessing --
_SOFT_GRAM_RE = re.compile(
    r"\(\s*(?:fem|plur|pl|sing|singular|plural|\?|\!)"
    r"(?:\.\s*(?:plur|plural|sing|singular))?"r"\.?\s*[^)]*\)", re.I)
_MONTH_RE = re.compile(r"\bMonth\s+(XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b", re.I)
_ROMAN2INT = {"I":1,"II":2,"III":3,"IV":4,"V":5,"VI":6,
              "VII":7,"VIII":8,"IX":9,"X":10,"XI":11,"XII":12}
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(?:\s+\1\b)+")
_REPEAT_PUNCT_RE = re.compile(r"([.,])\1+")
_PUNCT_SPACE_RE = re.compile(r"\s+([.,:;])")
_FORBIDDEN_TRANS = str.maketrans("", "", '()——<>⌈⌋⌊[]+ʾ;')
_DOUBLE_DASH_RE = re.compile(r"\s*-{2,}\s*")
_LEADING_PUNCT_RE = re.compile(r"^\s*[,.:;]\s*")
_DEC_FRAC_RE = re.compile(
    r"(?<!\w)(\d+)\.(1666|25|3333|5|625|6666|75|8333)\b"
    r"|(?<!\w)0\.(1666|25|3333|5|625|6666|75|8333)\b")
_FRAC_LOOKUP = {"1666":"⅙","25":"¼","3333":"⅓","5":"½",
                "625":"⅝","6666":"⅔","75":"¾","8333":"⅚"}
def _dec_to_frac(m):
    if m.group(1):
        ip = m.group(1); frac = _FRAC_LOOKUP[m.group(2)]
        return f"{ip} {frac}" if ip != "0" else frac
    return _FRAC_LOOKUP[m.group(3)]
def _month_repl(m):
    return f"Month {_ROMAN2INT.get(m.group(1).upper(), m.group(1))}"
def _collapse_gap_runs(t):
    toks, out, i = t.split(), [], 0
    while i < len(toks):
        if toks[i] == "<gap>":
            while i < len(toks) and toks[i] == "<gap>": i += 1
            out.append("<gap>")
        else: out.append(toks[i]); i += 1
    return " ".join(out)

class VectorizedPostprocessor:
    def postprocess_batch(self, translations):
        s = pd.Series(translations).fillna("").astype(str)
        s = s.apply(_normalize_gaps)
        s = s.str.replace(_PN_RE, "<gap>", regex=True)
        s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
        s = s.str.replace(_SOFT_GRAM_RE, " ", regex=True)
        s = s.apply(_collapse_gap_runs)
        s = s.str.replace("<gap>", "\x00GAP\x00", regex=False)
        s = s.str.translate(_FORBIDDEN_TRANS)
        s = s.str.replace("\x00GAP\x00", " <gap> ", regex=False)
        s = s.str.replace(_FLOAT_RE, lambda m: _canon_decimal(float(m.group(1))), regex=True)
        s = s.str.replace(_MONTH_RE, _month_repl, regex=True)
        s = s.str.replace(_REPEAT_WORD_RE, r"\1", regex=True)
        for n in range(4, 1, -1):
            pat = r"\b((?:\w+\s+){" + str(n-1) + r"}\w+)(?:\s+\1\b)+"
            s = s.str.replace(pat, r"\1", regex=True)
        s = s.str.replace(_PUNCT_SPACE_RE, r"\1", regex=True)
        s = s.str.replace(_REPEAT_PUNCT_RE, r"\1", regex=True)
        s = s.str.replace(_DOUBLE_DASH_RE, " - ", regex=True)
        s = s.str.replace(_LEADING_PUNCT_RE, "", regex=True)
        s = s.str.replace(_DEC_FRAC_RE, _dec_to_frac, regex=True)
        s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
        return s.tolist()

# -- Dataset + BucketBatchSampler --
class AkkadianDataset(Dataset):
    def __init__(self, df, preprocessor, logger):
        self.sample_ids = df["id"].tolist()
        proc = preprocessor.preprocess_batch(df["transliteration"].tolist())
        self.input_texts = ["translate Akkadian to English: " + t for t in proc]
        logger.info(f"Dataset: {len(self.sample_ids)} samples")
    def __len__(self): return len(self.sample_ids)
    def __getitem__(self, idx): return self.sample_ids[idx], self.input_texts[idx]

class BucketBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, num_buckets, logger, shuffle=False):
        self.batch_size = batch_size
        lengths = [len(t.split()) for _, t in dataset]
        sorted_idx = sorted(range(len(lengths)), key=lambda i: lengths[i])
        bsize = max(1, len(sorted_idx) // max(1, num_buckets))
        self.buckets = [sorted_idx[i*bsize: None if i==num_buckets-1 else (i+1)*bsize]
                        for i in range(num_buckets)]
        for i, b in enumerate(self.buckets):
            if b:
                bl = [lengths[x] for x in b]
                logger.info(f"  Bucket {i}: {len(b)} samples, len [{min(bl)}, {max(bl)}]")
    def __iter__(self):
        for bucket in self.buckets:
            for i in range(0, len(bucket), self.batch_size):
                yield list(bucket[i:i+self.batch_size])
    def __len__(self):
        return sum(math.ceil(len(b)/self.batch_size) for b in self.buckets)

# -- Model wrapper --
class ModelWrapper:
    def __init__(self, model_cfg, ensemble_cfg, device, logger):
        self.model_cfg = model_cfg
        self.cfg = ensemble_cfg
        self.device = device
        self.logger = logger
        self.label = model_cfg.label
        logger.info(f"[{self.label}] Loading on {device} from {model_cfg.path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg.path, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_cfg.path, local_files_only=True, device_map={"": device}).eval()
        n = sum(p.numel() for p in self.model.parameters())
        logger.info(f"[{self.label}] {n:,} params on {device}")
        if device.type == "cuda":
            used = torch.cuda.memory_allocated(device) / 1e9
            logger.info(f"[{self.label}] GPU mem: {used:.2f} GB")
        if ensemble_cfg.use_better_transformer and device.type == "cuda":
            try:
                from optimum.bettertransformer import BetterTransformer
                self.model = BetterTransformer.transform(self.model)
                logger.info(f"[{self.label}] BetterTransformer applied")
            except Exception as e:
                logger.warning(f"[{self.label}] BetterTransformer skipped: {e}")

    def collate(self, batch_samples):
        ids = [s[0] for s in batch_samples]
        texts = [s[1] for s in batch_samples]
        enc = self.tokenizer(texts, max_length=self.cfg.max_input_length,
            padding=True, truncation=True, return_tensors="pt")
        return ids, enc

    def generate_candidates(self, input_ids, attention_mask, beam_size):
        mcfg = self.model_cfg
        B = input_ids.shape[0]
        ctx = _best_amp_ctx(self.device, self.cfg.use_amp)
        with ctx:
            nb = max(beam_size, mcfg.num_beam_cands)
            beam_out = self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                do_sample=False, num_beams=nb,
                num_return_sequences=mcfg.num_beam_cands,
                max_new_tokens=self.cfg.max_new_tokens,
                length_penalty=self.cfg.length_penalty,
                early_stopping=self.cfg.early_stopping,
                repetition_penalty=mcfg.repetition_penalty, use_cache=True)
            beam_texts = self.tokenizer.batch_decode(beam_out, skip_special_tokens=True)
            all_samp = []
            for temp in mcfg.sample_temperatures:
                if mcfg.num_sample_cands_per_temp > 0:
                    samp_out = self.model.generate(
                        input_ids=input_ids, attention_mask=attention_mask,
                        do_sample=True, num_beams=1, top_p=mcfg.sample_top_p,
                        temperature=temp,
                        num_return_sequences=mcfg.num_sample_cands_per_temp,
                        max_new_tokens=self.cfg.max_new_tokens,
                        repetition_penalty=mcfg.repetition_penalty, use_cache=True)
                    all_samp.append(self.tokenizer.batch_decode(samp_out, skip_special_tokens=True))
        Rb, Rs = mcfg.num_beam_cands, mcfg.num_sample_cands_per_temp
        pools = []
        for i in range(B):
            p = list(beam_texts[i*Rb:(i+1)*Rb])
            for samp_texts in all_samp:
                p += list(samp_texts[i*Rs:(i+1)*Rs])
            pools.append(p)
        return pools

    def unload(self):
        device = self.device
        try:
            from optimum.bettertransformer import BetterTransformer
            self.model = BetterTransformer.reverse(self.model)
        except: pass
        del self.model; del self.tokenizer
        self.model = self.tokenizer = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache(); torch.cuda.synchronize(device)
            free = (torch.cuda.get_device_properties(device).total_memory
                    - torch.cuda.memory_allocated(device)) / 1e9
            self.logger.info(f"[{self.label}] Unloaded from {device}. Free: {free:.2f} GB")

# -- MBR selector --
class GeometricMeanMBRSelector:
    def __init__(self, pool_cap=48):
        self._chrf = sacrebleu.metrics.CHRF(word_order=2)
        self._bleu = sacrebleu.metrics.BLEU(effective_order=True)
        self.pool_cap = pool_cap
    def _score(self, hyp, ref):
        hyp, ref = (hyp or "").strip(), (ref or "").strip()
        if not hyp or not ref: return 0.0
        b = max(float(self._bleu.sentence_score(hyp, [ref]).score), 1e-6)
        c = max(float(self._chrf.sentence_score(hyp, [ref]).score), 1e-6)
        return math.sqrt(b * c)
    @staticmethod
    def _dedup(xs):
        seen, out = set(), []
        for x in xs:
            x = str(x).strip()
            if x and x not in seen: out.append(x); seen.add(x)
        return out
    def pick(self, candidates):
        cands = self._dedup(candidates)
        if self.pool_cap: cands = cands[:self.pool_cap]
        n = len(cands)
        if n == 0: return ""
        if n == 1: return cands[0]
        best_i, best_s = 0, -1e9
        for i in range(n):
            s = sum(self._score(cands[i], cands[j]) for j in range(n) if j != i) / max(1, n-1)
            if s > best_s: best_s, best_i = s, i
        return cands[best_i]

# -- MBR multiprocess workers --
_mbr_selector = None

def _mbr_init(pool_cap):
    global _mbr_selector
    _mbr_selector = GeometricMeanMBRSelector(pool_cap=pool_cap)

def _mbr_worker(candidates):
    return _mbr_selector.pick(candidates)

# -- Dual-GPU Engine --
class DualGPUEngine:
    def __init__(self, cfg, logger):
        self.cfg = cfg
        self.logger = logger
        self.preprocessor = OptimizedPreprocessor()
        self.postprocessor = VectorizedPostprocessor()
        self.mbr = GeometricMeanMBRSelector(pool_cap=cfg.mbr_pool_cap)

    def _adaptive_beams(self, attn):
        if not self.cfg.use_adaptive_beams: return self.cfg.num_beams
        med = float(attn.sum(dim=1).float().median().item())
        return max(4, self.cfg.num_beams // 2) if med < 100 else self.cfg.num_beams

    def _build_dataloader(self, dataset, wrapper):
        bs = wrapper.model_cfg.batch_size  # per-model batch size
        if self.cfg.use_bucket_batching:
            sampler = BucketBatchSampler(dataset, bs,
                self.cfg.num_buckets, self.logger)
            return DataLoader(dataset, batch_sampler=sampler,
                num_workers=self.cfg.num_workers, collate_fn=wrapper.collate, pin_memory=True)
        return DataLoader(dataset, batch_size=bs, shuffle=False,
            num_workers=self.cfg.num_workers, collate_fn=wrapper.collate, pin_memory=True)

    def _infer_with_wrapper(self, wrapper, dataset):
        device = wrapper.device
        dl = self._build_dataloader(dataset, wrapper)
        pools_by_id = {}
        with torch.inference_mode():
            for batch_ids, enc in tqdm(dl, desc=f"  [{wrapper.label}@{device}]"):
                iids = enc.input_ids.to(device, non_blocking=True)
                attn = enc.attention_mask.to(device, non_blocking=True)
                beam_size = self._adaptive_beams(attn)
                try:
                    batch_pools = wrapper.generate_candidates(iids, attn, beam_size)
                    for sid, pool in zip(batch_ids, batch_pools):
                        pools_by_id[str(sid)] = pool
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        failed_ids = list(batch_ids)
                        self.logger.warning(f"OOM [{wrapper.label}@{device}] bs={len(failed_ids)}, retrying with smaller bs")
                        # 逐级降bs重跑: 从当前bs-1开始降到1
                        remaining = []
                        for sid in failed_ids:
                            idx = dataset.sample_ids.index(sid)
                            remaining.append((sid, dataset[idx][1]))
                        cur_bs = wrapper.model_cfg.batch_size
                        for retry_bs in range(max(cur_bs - 1, 1), 0, -1):
                            if not remaining: break
                            still_failed = []
                            for i in range(0, len(remaining), retry_bs):
                                chunk = remaining[i:i+retry_bs]
                                chunk_ids = [c[0] for c in chunk]
                                chunk_texts = [c[1] for c in chunk]
                                try:
                                    retry_enc = wrapper.tokenizer(
                                        chunk_texts, max_length=wrapper.cfg.max_input_length,
                                        padding=True, truncation=True, return_tensors="pt")
                                    r_iids = retry_enc.input_ids.to(device, non_blocking=True)
                                    r_attn = retry_enc.attention_mask.to(device, non_blocking=True)
                                    r_beam = self._adaptive_beams(r_attn)
                                    r_pools = wrapper.generate_candidates(r_iids, r_attn, r_beam)
                                    for sid, pool in zip(chunk_ids, r_pools):
                                        pools_by_id[str(sid)] = pool
                                except RuntimeError:
                                    torch.cuda.empty_cache()
                                    self.logger.warning(f"OOM retry bs={retry_bs} failed [{wrapper.label}@{device}]")
                                    still_failed.extend(chunk)
                            remaining = still_failed
                        # 所有重试都失败的样本
                        for sid, _ in remaining:
                            self.logger.error(f"All retries failed [{wrapper.label}@{device}] id={sid}")
                            pools_by_id.setdefault(str(sid), [])
                    else: raise
                if device.type == "cuda": torch.cuda.empty_cache()
        return pools_by_id

    def _run_parallel(self, wrappers, dataset):
        results = [None] * len(wrappers)
        def _worker(idx, w):
            try:
                if w.device.type == "cuda": torch.cuda.set_device(w.device)
                results[idx] = self._infer_with_wrapper(w, dataset)
            except Exception as e:
                self.logger.error(f"[{w.label}@{w.device}] error: {e}")
                results[idx] = {}
        threads = [threading.Thread(target=_worker, args=(i, w)) for i, w in enumerate(wrappers)]
        for t in threads: t.start()
        for t in threads: t.join()
        return results

    def _run_parallel_split(self, wrappers, datasets):
        """各wrapper跑不同的dataset，线程并行"""
        results = [None] * len(wrappers)
        def _worker(idx, w, ds):
            try:
                if w.device.type == "cuda": torch.cuda.set_device(w.device)
                results[idx] = self._infer_with_wrapper(w, ds)
            except Exception as e:
                self.logger.error(f"[{w.label}@{w.device}] error: {e}")
                results[idx] = {}
        threads = [threading.Thread(target=_worker, args=(i, w, ds))
                   for i, (w, ds) in enumerate(zip(wrappers, datasets))]
        for t in threads: t.start()
        for t in threads: t.join()
        return results

    def run(self, test_df):
        cfg, logger = self.cfg, self.logger
        t0 = time.time()
        logger.info("=" * 60)
        logger.info(f"Triple Model Dual-GPU | {len(cfg.devices)} GPU(s)")
        for i, m in enumerate(cfg.models):
            logger.info(f"  Model {i}: {m.label} @ {m.path}")
            logger.info(f"    beam={m.num_beam_cands}, sample/temp={m.num_sample_cands_per_temp}, "
                        f"temps={m.sample_temperatures}, rep={m.repetition_penalty}")
        logger.info(f"  GPUs: {cfg.devices} | MBR cap: {cfg.mbr_pool_cap} | bs: {cfg.batch_size}")
        logger.info("=" * 60)

        dataset = AkkadianDataset(test_df, self.preprocessor, logger)
        sample_ids = [str(s) for s in dataset.sample_ids]
        all_pools = []
        n_gpus = len(cfg.devices)

        if n_gpus >= 2:
            # Round 1: large@GPU0 + base-A@GPU1 并行
            logger.info("Round 1: large@GPU0 + base-A@GPU1 (parallel)")
            w0 = ModelWrapper(cfg.models[0], cfg, cfg.devices[0], logger)
            w1 = ModelWrapper(cfg.models[1], cfg, cfg.devices[1], logger)
            r1_pools = self._run_parallel([w0, w1], dataset)
            all_pools.extend(r1_pools)
            w0.unload(); w1.unload()
            del w0, w1; gc.collect()

            # Round 2: base-B 双卡数据并行
            elapsed = (time.time() - t0) / 60
            logger.info(f"Round 2: base-B data-parallel on 2 GPUs [{elapsed:.1f}min elapsed]")
            w2_g0 = ModelWrapper(cfg.models[2], cfg, cfg.devices[0], logger)
            w2_g1 = ModelWrapper(cfg.models[2], cfg, cfg.devices[1], logger)
            mid = len(test_df) // 2
            ds_first = AkkadianDataset(test_df.iloc[:mid].reset_index(drop=True),
                                       self.preprocessor, logger)
            ds_second = AkkadianDataset(test_df.iloc[mid:].reset_index(drop=True),
                                        self.preprocessor, logger)
            r2_results = self._run_parallel_split([w2_g0, w2_g1], [ds_first, ds_second])
            merged_r2 = {}
            for r in r2_results: merged_r2.update(r)
            all_pools.append(merged_r2)
            w2_g0.unload(); w2_g1.unload()
            del w2_g0, w2_g1; gc.collect()
        else:
            # 单卡顺序
            for mcfg in cfg.models:
                w = ModelWrapper(mcfg, cfg, cfg.devices[0], logger)
                all_pools.append(self._infer_with_wrapper(w, dataset))
                w.unload(); del w; gc.collect()

        # MBR (multiprocess)
        elapsed = (time.time() - t0) / 60
        logger.info(f"MBR selection (multiprocess)... (inference took {elapsed:.1f}min)")

        all_cand_lists = []
        for sid in sample_ids:
            combined = []
            for pools in all_pools: combined.extend(pools.get(sid, []))
            pp = self.postprocessor.postprocess_batch(combined) if combined else []
            all_cand_lists.append(pp)

        n_workers = min(8, os.cpu_count() or 4)
        logger.info(f"  MBR workers: {n_workers}")
        with MPPool(processes=n_workers, initializer=_mbr_init,
                    initargs=(cfg.mbr_pool_cap,)) as pool:
            chosen_list = list(tqdm(
                pool.imap(_mbr_worker, all_cand_lists, chunksize=32),
                total=len(all_cand_lists), desc="  MBR"))

        results = []
        for sid, chosen in zip(sample_ids, chosen_list):
            if not chosen or not chosen.strip():
                chosen = "The tablet is too damaged to translate."
            results.append((sid, chosen))

        result_df = pd.DataFrame(results, columns=["id", "translation"])
        total_min = (time.time() - t0) / 60
        logger.info("=" * 60)
        empty = result_df["translation"].str.strip().eq("").sum()
        lens = result_df["translation"].str.len()
        logger.info(f"Empty: {empty} | Len mean: {lens.mean():.1f} | Total: {total_min:.1f}min")
        logger.info("=" * 60)
        return result_df

# -- Main --
cfg = EnsembleMBRConfig()
logger = setup_logging(cfg.output_dir)
print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()}")
n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
for i in range(n_gpu):
    mem = torch.cuda.get_device_properties(i).total_memory / 1e9
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)} ({mem:.1f} GB)")
print(f"Devices: {cfg.devices} | Models: {len(cfg.models)}")

test_df = pd.read_csv(cfg.test_data_path, encoding="utf-8")
logger.info(f"Test samples: {len(test_df)}")

engine = DualGPUEngine(cfg, logger)
results_df = engine.run(test_df)

out_path = Path(cfg.output_dir) / "submission.csv"
results_df.to_csv(out_path, index=False)
logger.info(f"Saved -> {out_path} ({len(results_df)} rows)")

cfg_snap = {
    "models": [{"path":m.path,"label":m.label,"beam_cands":m.num_beam_cands,
                 "sample_per_temp":m.num_sample_cands_per_temp,
                 "temps":m.sample_temperatures,"rep_penalty":m.repetition_penalty}
                for m in cfg.models],
    "num_gpus": cfg.num_gpus, "devices": [str(d) for d in cfg.devices],
    "mbr_pool_cap": cfg.mbr_pool_cap, "batch_size": cfg.batch_size,
}
with open(Path(cfg.output_dir) / "triple_dual_gpu_config.json", "w") as f:
    json.dump(cfg_snap, f, indent=2)
print(f"\nDone! Submission: {out_path} ({len(results_df)} rows)")