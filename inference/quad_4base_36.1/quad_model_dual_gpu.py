# ============================================================
# Ensemble × MBR v5: 4-Model Dual-GPU Parallel + Geo-Mean MBR
#
# 基于 triple_model.py, 改动:
#   - 4个模型 (增加第4个 lora-mbr-v2-v2)
#   - T4×2 双卡并行: 每轮2个模型分别在 GPU0/GPU1 同时推理
#   - 2轮跑完4个模型, 预计 3-4h (vs P100 单卡 8h)
#
# 架构:
#   Round 1: GPU0=Model-A, GPU1=Model-B  (并行)
#   Round 2: GPU0=Model-C, GPU1=Model-D  (并行)
#   Phase 3: 合并4模型候选 → 后处理 → MBR
# ============================================================

import os, gc, re, json, math, random, logging, warnings, time
from pathlib import Path
from dataclasses import dataclass, field
from contextlib import nullcontext
from typing import List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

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

# ──────────────────────────────────────────────────────────────
# Mixed precision helpers
# ──────────────────────────────────────────────────────────────
def _cuda_bf16_supported(device_idx=0) -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    except Exception:
        return False

def _best_amp_ctx(device: torch.device, enabled: bool):
    if not enabled or device.type != "cuda":
        return nullcontext()
    if _cuda_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return torch.autocast(device_type="cuda", dtype=torch.float16)

# ──────────────────────────────────────────────────────────────
# Config — 4 models, dual GPU
# ──────────────────────────────────────────────────────────────
@dataclass
class ModelConfig:
    path: str
    label: str
    repetition_penalty: float = 1.1
    num_beam_cands: int = 6
    num_sample_cands_per_temp: int = 3
    sample_temperatures: List[float] = field(default_factory=lambda: [0.7, 1.0])
    sample_top_p: float = 0.92

@dataclass
class EnsembleMBRConfig:
    test_data_path: str = "/kaggle/input/competitions/deep-past-initiative-machine-translation/test.csv"
    output_dir:     str = "/kaggle/working/"

    # 4 models — 分2轮双卡并行
    models: List[ModelConfig] = field(default_factory=lambda: [
        ModelConfig(
            path="/kaggle/input/datasets/assiaben/final-byt5/byt5-akkadian-optimized-34x",
            label="Model-A-34x",
            repetition_penalty=1.2,
        ),
        ModelConfig(
            path="/kaggle/input/models/mattiaangeli/byt5-akkadian-mbr-v2/pytorch/default/1",
            label="Model-B-v2",
            repetition_penalty=1.1,
        ),
        ModelConfig(
            path="/kaggle/input/datasets/YOUR_USERNAME/lora-mbr-v2-v2/merged",
            label="Model-C-lora-v2-v2",
            repetition_penalty=1.1,
        ),
        ModelConfig(
            path="/kaggle/input/datasets/YOUR_USERNAME/lora-mbr-v6/merged",
            label="Model-D-lora-v6",
            repetition_penalty=1.1,
        ),
    ])

    max_input_length: int   = 512
    max_new_tokens:   int   = 384
    batch_size:       int   = 2
    num_workers:      int   = 2
    num_buckets:      int   = 6

    num_beams:        int   = 8
    length_penalty:   float = 0.8
    early_stopping:   bool  = True

    mbr_pool_cap:     int   = 48     # 4 models × ~12 cands = ~48 unique
    mbr_bleu_weight:  float = 0.5
    mbr_chrf_weight:  float = 0.5

    use_mixed_precision:    bool = True
    use_better_transformer: bool = True
    use_bucket_batching:    bool = True
    use_adaptive_beams:     bool = True
    checkpoint_freq: int = 200

    # 双卡配置
    num_gpus: int = 2  # T4×2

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

# ──────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────
def setup_logging(output_dir: str) -> logging.Logger:
    Path(output_dir).mkdir(exist_ok=True, parents=True)
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(Path(output_dir) / "quad_dual_gpu.log"),
        ],
    )
    return logging.getLogger("quad_dual_gpu")

# ──────────────────────────────────────────────────────────────
# Preprocessing (与 triple_model 完全一致)
# ──────────────────────────────────────────────────────────────
_V2 = re.compile(r"([aAeEiIuU])(?:2|₂)")
_V3 = re.compile(r"([aAeEiIuU])(?:3|₃)")
_ACUTE = str.maketrans({"a":"á","e":"é","i":"í","u":"ú","A":"Á","E":"É","I":"Í","U":"Ú"})
_GRAVE = str.maketrans({"a":"à","e":"è","i":"ì","u":"ù","A":"À","E":"È","I":"Ì","U":"Ù"})

def _ascii_to_diacritics(s: str) -> str:
    s = s.replace("sz","š").replace("SZ","Š")
    s = s.replace("s,","ṣ").replace("S,","Ṣ")
    s = s.replace("t,","ṭ").replace("T,","Ṭ")
    s = _V2.sub(lambda m: m.group(1).translate(_ACUTE), s)
    s = _V3.sub(lambda m: m.group(1).translate(_GRAVE), s)
    return s

_ALLOWED_FRACS = [
    (1/6,"0.16666"),(1/4,"0.25"),(1/3,"0.33333"),
    (1/2,"0.5"),(2/3,"0.66666"),(3/4,"0.75"),(5/6,"0.83333"),
]
_FRAC_TOL = 2e-3
_FLOAT_RE = re.compile(r"(?<![\w/])(\d+\.\d{6,})(?![\w/])")

def _canon_decimal(x: float) -> str:
    ip = int(math.floor(x + 1e-12))
    frac = x - ip
    best = min(_ALLOWED_FRACS, key=lambda t: abs(frac - t[0]))
    if abs(frac - best[0]) <= _FRAC_TOL:
        dec = best[1]
        if ip == 0:
            return dec
        return f"{ip}{dec[1:]}" if dec.startswith("0.") else f"{ip}+{dec}"
    return f"{x:.5f}".rstrip("0").rstrip(".")

_TAG_BIGGAP_RE = re.compile(r"<\s*big[\s_\-]*gap\s*>", re.I)
_TAG_GAP_RE    = re.compile(r"<\s*gap\s*>", re.I)
_BARE_BIGGAP   = re.compile(r"\bbig[\s_\-]*gap\b", re.I)
_ELLIPSIS_RE   = re.compile(r"(?:\.{3,}|…+|\[\.+\])")
_BRACKET_X_RE  = re.compile(r"(\[\s*x\s*\]|\(\s*x\s*\))", re.I)
_XTOKEN_RUN_RE = re.compile(r"\bx(?:\s+x)+\b", re.I)
_XRUN_RE       = re.compile(r"(?<!\w)x{2,}(?!\w)", re.I)
_XTOK_RE       = re.compile(r"(?<!\w)x(?!\w)", re.I)
_WS_RE         = re.compile(r"\s+")

def _normalize_gaps(t: str) -> str:
    t = _TAG_BIGGAP_RE.sub("<gap>", t)
    t = _TAG_GAP_RE.sub("<gap>", t)
    t = _BARE_BIGGAP.sub("<gap>", t)
    t = _XTOKEN_RUN_RE.sub("<gap>", t)
    t = _ELLIPSIS_RE.sub("<gap>", t)
    t = _BRACKET_X_RE.sub("<gap>", t)
    t = _XRUN_RE.sub("<gap>", t)
    t = _XTOK_RE.sub("<gap>", t)
    return t

_CHAR_TRANS = str.maketrans({
    "ḫ":"h","Ḫ":"H","ʾ":"",
    "₀":"0","₁":"1","₂":"2","₃":"3","₄":"4",
    "₅":"5","₆":"6","₇":"7","₈":"8","₉":"9",
    "—":"-","–":"-",
})
_DET_RE = re.compile(r"\(([A-Za-z0-9]{1,4})\)")
_PN_RE  = re.compile(r"\bPN\b")
_SUB_X  = "ₓ"

class OptimizedPreprocessor:
    def preprocess_batch(self, texts: List[str]) -> List[str]:
        ser = pd.Series(texts).fillna("").astype(str)
        ser = ser.apply(_ascii_to_diacritics)
        ser = ser.str.replace(_DET_RE, r"{\1}", regex=True)
        ser = ser.apply(_normalize_gaps)
        ser = ser.str.translate(_CHAR_TRANS)
        ser = ser.str.replace(_SUB_X, "", regex=False)
        ser = ser.str.replace(_FLOAT_RE,
                              lambda m: _canon_decimal(float(m.group(1))),
                              regex=True)
        ser = ser.str.replace(_WS_RE, " ", regex=True).str.strip()
        return ser.tolist()

# ──────────────────────────────────────────────────────────────
# Postprocessing (与 triple_model 完全一致)
# ──────────────────────────────────────────────────────────────
_SOFT_GRAM_RE   = re.compile(
    r"\(\s*(?:fem|plur|pl|sing|singular|plural|\?|\!)"
    r"(?:\.\s*(?:plur|plural|sing|singular))?"
    r"\.?\s*[^)]*\)", re.I
)
_MONTH_RE       = re.compile(r"\bMonth\s+(XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b", re.I)
_ROMAN2INT      = {"I":1,"II":2,"III":3,"IV":4,"V":5,"VI":6,
                   "VII":7,"VIII":8,"IX":9,"X":10,"XI":11,"XII":12}
_REPEAT_WORD_RE = re.compile(r"\b(\w+)(?:\s+\1\b)+")
_REPEAT_PUNCT_RE= re.compile(r"([.,])\1+")
_PUNCT_SPACE_RE = re.compile(r"\s+([.,:;])")
_FORBIDDEN_TRANS = str.maketrans("", "", '()——<>⌈⌋⌊[]+ʾ;')
_DOUBLE_DASH_RE = re.compile(r"\s*-{2,}\s*")
_LEADING_PUNCT_RE = re.compile(r"^\s*[,.:;]\s*")

_DEC_FRAC_MAP = [
    ("0.1666", "⅙"), ("0.25", "¼"), ("0.3333", "⅓"),
    ("0.5", "½"), ("0.625", "⅝"), ("0.6666", "⅔"),
    ("0.75", "¾"), ("0.8333", "⅚"),
]
_DEC_FRAC_RE = re.compile(
    r"(?<!\w)(\d+)\.(1666|25|3333|5|625|6666|75|8333)\b"
    r"|(?<!\w)0\.(1666|25|3333|5|625|6666|75|8333)\b"
)
_FRAC_LOOKUP = {"1666":"⅙","25":"¼","3333":"⅓","5":"½",
                "625":"⅝","6666":"⅔","75":"¾","8333":"⅚"}

def _dec_to_frac(m):
    if m.group(1):
        ip = m.group(1)
        frac = _FRAC_LOOKUP[m.group(2)]
        return f"{ip} {frac}" if ip != "0" else frac
    else:
        return _FRAC_LOOKUP[m.group(3)]

def _month_repl(m):
    return f"Month {_ROMAN2INT.get(m.group(1).upper(), m.group(1))}"

def _collapse_gap_runs(t: str) -> str:
    toks = t.split()
    out, i = [], 0
    while i < len(toks):
        if toks[i] == "<gap>":
            while i < len(toks) and toks[i] == "<gap>":
                i += 1
            out.append("<gap>")
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)

class VectorizedPostprocessor:
    def postprocess_batch(self, translations: List[str]) -> List[str]:
        s = pd.Series(translations).fillna("").astype(str)
        s = s.apply(_normalize_gaps)
        s = s.str.replace(_PN_RE, "<gap>", regex=True)
        s = s.str.replace(_WS_RE, " ", regex=True).str.strip()
        s = s.str.replace(_SOFT_GRAM_RE, " ", regex=True)
        s = s.apply(_collapse_gap_runs)
        s = s.str.replace("<gap>", "\x00GAP\x00", regex=False)
        s = s.str.translate(_FORBIDDEN_TRANS)
        s = s.str.replace("\x00GAP\x00", " <gap> ", regex=False)
        s = s.str.replace(_FLOAT_RE,
                          lambda m: _canon_decimal(float(m.group(1))),
                          regex=True)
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

# ──────────────────────────────────────────────────────────────
# Dataset + BucketBatchSampler (与 triple_model 一致)
# ──────────────────────────────────────────────────────────────
class AkkadianDataset(Dataset):
    def __init__(self, df: pd.DataFrame, preprocessor: OptimizedPreprocessor,
                 logger: logging.Logger):
        self.sample_ids = df["id"].tolist()
        proc = preprocessor.preprocess_batch(df["transliteration"].tolist())
        self.input_texts = ["translate Akkadian to English: " + t for t in proc]
        logger.info(f"Dataset: {len(self.sample_ids)} samples")

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        return self.sample_ids[idx], self.input_texts[idx]

class BucketBatchSampler(Sampler):
    def __init__(self, dataset, batch_size, num_buckets, logger, shuffle=False):
        self.batch_size = batch_size
        self.shuffle = shuffle
        lengths = [len(t.split()) for _, t in dataset]
        sorted_idx = sorted(range(len(lengths)), key=lambda i: lengths[i])
        bsize = max(1, len(sorted_idx) // max(1, num_buckets))
        self.buckets = [
            sorted_idx[i*bsize : None if i == num_buckets-1 else (i+1)*bsize]
            for i in range(num_buckets)
        ]
        for i, b in enumerate(self.buckets):
            if b:
                bl = [lengths[x] for x in b]
                logger.info(f"  Bucket {i}: {len(b)} samples, len [{min(bl)}, {max(bl)}]")

    def __iter__(self):
        for bucket in self.buckets:
            b = list(bucket)
            if self.shuffle:
                random.shuffle(b)
            for i in range(0, len(b), self.batch_size):
                yield b[i:i+self.batch_size]

    def __len__(self):
        return sum(math.ceil(len(b) / self.batch_size) for b in self.buckets)

# ──────────────────────────────────────────────────────────────
# Model wrapper — 支持指定 device
# ──────────────────────────────────────────────────────────────
class ModelWrapper:
    def __init__(self, model_cfg: ModelConfig, ensemble_cfg: EnsembleMBRConfig,
                 device: torch.device, logger: logging.Logger):
        self.model_cfg = model_cfg
        self.cfg = ensemble_cfg
        self.device = device  # 指定的 GPU
        self.logger = logger
        self.label = model_cfg.label

        logger.info(f"[{self.label}] Loading on {device} from {model_cfg.path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg.path, local_files_only=True)
        # device_map 直接指定目标卡, 避免 meta tensor 问题 (transformers>=5 + 多GPU)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_cfg.path,
            local_files_only=True,
            device_map={"": device},
        ).eval()
        if device.type == "cuda":
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass
        n = sum(p.numel() for p in self.model.parameters())
        logger.info(f"[{self.label}] {n:,} params on {device}")
        if device.type == "cuda":
            used = torch.cuda.memory_allocated(device) / 1e9
            logger.info(f"[{self.label}] GPU mem used: {used:.2f} GB")

        if ensemble_cfg.use_better_transformer and device.type == "cuda":
            try:
                from optimum.bettertransformer import BetterTransformer
                self.model = BetterTransformer.transform(self.model)
                logger.info(f"[{self.label}] BetterTransformer applied")
            except Exception as e:
                logger.warning(f"[{self.label}] BetterTransformer skipped: {e}")

    def collate(self, batch_samples):
        ids   = [s[0] for s in batch_samples]
        texts = [s[1] for s in batch_samples]
        enc = self.tokenizer(
            texts,
            max_length=self.cfg.max_input_length,
            padding=True, truncation=True,
            return_tensors="pt",
        )
        return ids, enc

    def generate_candidates(self, input_ids, attention_mask,
                             beam_size: int) -> List[List[str]]:
        cfg = self.cfg
        mcfg = self.model_cfg
        B = input_ids.shape[0]
        ctx = _best_amp_ctx(self.device, cfg.use_amp)

        with ctx:
            nb = max(beam_size, mcfg.num_beam_cands)
            beam_out = self.model.generate(
                input_ids=input_ids, attention_mask=attention_mask,
                do_sample=False,
                num_beams=nb,
                num_return_sequences=mcfg.num_beam_cands,
                max_new_tokens=cfg.max_new_tokens,
                length_penalty=cfg.length_penalty,
                early_stopping=cfg.early_stopping,
                repetition_penalty=mcfg.repetition_penalty,
                use_cache=True,
            )
            beam_texts = self.tokenizer.batch_decode(beam_out, skip_special_tokens=True)

            all_samp_texts = []
            for temp in mcfg.sample_temperatures:
                if mcfg.num_sample_cands_per_temp > 0:
                    samp_out = self.model.generate(
                        input_ids=input_ids, attention_mask=attention_mask,
                        do_sample=True, num_beams=1,
                        top_p=mcfg.sample_top_p,
                        temperature=temp,
                        num_return_sequences=mcfg.num_sample_cands_per_temp,
                        max_new_tokens=cfg.max_new_tokens,
                        repetition_penalty=mcfg.repetition_penalty,
                        use_cache=True,
                    )
                    decoded = self.tokenizer.batch_decode(samp_out, skip_special_tokens=True)
                    all_samp_texts.append(decoded)

        Rb = mcfg.num_beam_cands
        Rs = mcfg.num_sample_cands_per_temp
        pools = []
        for i in range(B):
            p = list(beam_texts[i*Rb:(i+1)*Rb])
            for t_idx in range(len(all_samp_texts)):
                if Rs > 0:
                    p += list(all_samp_texts[t_idx][i*Rs:(i+1)*Rs])
            pools.append(p)
        return pools

    def unload(self):
        device = self.device
        try:
            from optimum.bettertransformer import BetterTransformer
            self.model = BetterTransformer.reverse(self.model)
        except Exception:
            pass
        del self.model
        del self.tokenizer
        self.model = None
        self.tokenizer = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            free = (torch.cuda.get_device_properties(device).total_memory
                    - torch.cuda.memory_allocated(device)) / 1e9
            self.logger.info(f"[{self.label}] Unloaded from {device}. GPU free: {free:.2f} GB")

# ──────────────────────────────────────────────────────────────
# MBR selector — geometric mean of BLEU & chrF++ (与 triple_model 一致)
# ──────────────────────────────────────────────────────────────
class GeometricMeanMBRSelector:
    def __init__(self, pool_cap: int = 48):
        self._chrf = sacrebleu.metrics.CHRF(word_order=2)
        self._bleu = sacrebleu.metrics.BLEU(effective_order=True)
        self.pool_cap = pool_cap

    def _score(self, hyp: str, ref: str) -> float:
        hyp, ref = (hyp or "").strip(), (ref or "").strip()
        if not hyp or not ref:
            return 0.0
        bleu_s = max(float(self._bleu.sentence_score(hyp, [ref]).score), 1e-6)
        chrf_s = max(float(self._chrf.sentence_score(hyp, [ref]).score), 1e-6)
        return math.sqrt(bleu_s * chrf_s)

    @staticmethod
    def _dedup(xs: List[str]) -> List[str]:
        seen, out = set(), []
        for x in xs:
            x = str(x).strip()
            if x and x not in seen:
                out.append(x)
                seen.add(x)
        return out

    def pick(self, candidates: List[str]) -> str:
        cands = self._dedup(candidates)
        if self.pool_cap:
            cands = cands[:self.pool_cap]
        n = len(cands)
        if n == 0:
            return ""
        if n == 1:
            return cands[0]
        best_i, best_s = 0, -1e9
        for i in range(n):
            s = sum(self._score(cands[i], cands[j]) for j in range(n) if j != i)
            s /= max(1, n - 1)
            if s > best_s:
                best_s, best_i = s, i
        return cands[best_i]

# ──────────────────────────────────────────────────────────────
# Dual-GPU Parallel Engine
#
# 核心改动: 每轮2个模型分别在不同GPU上并行推理
#   Round 1: GPU0=models[0], GPU1=models[1]
#   Round 2: GPU0=models[2], GPU1=models[3]
# 如果只有1张GPU, 自动退化为顺序推理
# ──────────────────────────────────────────────────────────────
class DualGPUEngine:
    def __init__(self, cfg: EnsembleMBRConfig, logger: logging.Logger):
        self.cfg = cfg
        self.logger = logger
        self.preprocessor  = OptimizedPreprocessor()
        self.postprocessor = VectorizedPostprocessor()
        self.mbr = GeometricMeanMBRSelector(pool_cap=cfg.mbr_pool_cap)

    def _adaptive_beams(self, attn: torch.Tensor) -> int:
        if not self.cfg.use_adaptive_beams:
            return self.cfg.num_beams
        med = float(attn.sum(dim=1).float().median().item())
        return max(4, self.cfg.num_beams // 2) if med < 100 else self.cfg.num_beams

    def _build_dataloader(self, dataset: AkkadianDataset,
                          wrapper: ModelWrapper) -> DataLoader:
        if self.cfg.use_bucket_batching:
            sampler = BucketBatchSampler(
                dataset, self.cfg.batch_size,
                self.cfg.num_buckets, self.logger
            )
            return DataLoader(
                dataset, batch_sampler=sampler,
                num_workers=self.cfg.num_workers,
                collate_fn=wrapper.collate,
                pin_memory=True,
            )
        return DataLoader(
            dataset, batch_size=self.cfg.batch_size, shuffle=False,
            num_workers=self.cfg.num_workers,
            collate_fn=wrapper.collate,
            pin_memory=True,
        )

    def _infer_with_wrapper(self, wrapper: ModelWrapper,
                            dataset: AkkadianDataset) -> Dict[str, List[str]]:
        """用已加载好的 wrapper 推理, 不负责加载/卸载"""
        device = wrapper.device
        dl = self._build_dataloader(dataset, wrapper)
        pools_by_id: Dict[str, List[str]] = {}

        with torch.inference_mode():
            for batch_ids, enc in tqdm(dl, desc=f"  [{wrapper.label}@{device}]"):
                input_ids = enc.input_ids.to(device, non_blocking=True)
                attn      = enc.attention_mask.to(device, non_blocking=True)
                beam_size = self._adaptive_beams(attn)
                try:
                    batch_pools = wrapper.generate_candidates(input_ids, attn, beam_size)
                    for sid, pool in zip(batch_ids, batch_pools):
                        pools_by_id[str(sid)] = pool
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        self.logger.error(f"OOM [{wrapper.label}@{device}] — skipping batch")
                        torch.cuda.empty_cache()
                        for sid in batch_ids:
                            pools_by_id.setdefault(str(sid), [])
                    else:
                        raise
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        return pools_by_id

    def _run_pair_parallel(self, wrappers: List[ModelWrapper],
                           dataset: AkkadianDataset) -> List[Dict[str, List[str]]]:
        """并行推理多个已加载好的模型 (各在不同GPU)"""
        results = [None] * len(wrappers)
        errors = [None] * len(wrappers)

        def _worker(idx, wrapper):
            try:
                if wrapper.device.type == "cuda":
                    torch.cuda.set_device(wrapper.device)
                results[idx] = self._infer_with_wrapper(wrapper, dataset)
            except Exception as e:
                self.logger.error(f"[{wrapper.label}@{wrapper.device}] 推理异常: {e}")
                errors[idx] = e
                results[idx] = {}

        threads = []
        for idx, w in enumerate(wrappers):
            t = threading.Thread(target=_worker, args=(idx, w))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        return results

    def run(self, test_df: pd.DataFrame) -> pd.DataFrame:
        cfg, logger = self.cfg, self.logger
        t0 = time.time()

        logger.info("=" * 60)
        logger.info(f"Quad-Model Dual-GPU Parallel | {len(cfg.devices)} GPU(s)")
        for i, m in enumerate(cfg.models):
            logger.info(f"  Model {i}: {m.label} @ {m.path}")
            logger.info(f"    beam_cands={m.num_beam_cands}, "
                        f"sample_per_temp={m.num_sample_cands_per_temp}, "
                        f"temps={m.sample_temperatures}, "
                        f"rep_penalty={m.repetition_penalty}")
        logger.info(f"  GPUs        : {cfg.devices}")
        logger.info(f"  MBR pool cap: {cfg.mbr_pool_cap}")
        logger.info(f"  AMP         : {cfg.use_amp}")
        logger.info(f"  batch_size  : {cfg.batch_size}")
        logger.info("=" * 60)

        dataset    = AkkadianDataset(test_df, self.preprocessor, logger)
        sample_ids = [str(s) for s in dataset.sample_ids]

        n_gpus = len(cfg.devices)
        model_cfgs = cfg.models
        all_pools: List[Dict[str, List[str]]] = []

        # 分轮: 每轮最多 n_gpus 个模型
        rounds = []
        for i in range(0, len(model_cfgs), n_gpus):
            chunk = model_cfgs[i:i+n_gpus]
            pair = [(chunk[j], cfg.devices[j % n_gpus]) for j in range(len(chunk))]
            rounds.append(pair)

        for r_idx, pair in enumerate(rounds):
            elapsed = (time.time() - t0) / 60
            labels = [f"{mc.label}@{dev}" for mc, dev in pair]
            logger.info(f"Round {r_idx+1}/{len(rounds)} — {labels} (已用 {elapsed:.1f}min)")

            if n_gpus > 1 and len(pair) > 1:
                # === 双卡: 顺序加载, 并行推理, 顺序卸载 ===
                # 1) 顺序加载所有模型到各自 GPU (避免 from_pretrained 线程冲突)
                wrappers = []
                for mcfg, dev in pair:
                    logger.info(f"  Loading {mcfg.label} → {dev}")
                    w = ModelWrapper(mcfg, self.cfg, dev, logger)
                    wrappers.append(w)

                # 2) 并行推理 (只有 generate 在线程里, 不涉及 from_pretrained)
                logger.info(f"  Parallel inference on {len(wrappers)} GPUs...")
                round_pools = self._run_pair_parallel(wrappers, dataset)

                # 3) 顺序卸载
                for w in wrappers:
                    w.unload()
                del wrappers
                gc.collect()
            else:
                # 单卡顺序: 加载→推理→卸载
                round_pools = []
                for mcfg, dev in pair:
                    wrapper = ModelWrapper(mcfg, self.cfg, dev, logger)
                    pools = self._infer_with_wrapper(wrapper, dataset)
                    round_pools.append(pools)
                    wrapper.unload()
                    del wrapper
                    gc.collect()

            all_pools.extend(round_pools)
            gc.collect()

        # 合并候选 → 后处理 → MBR
        elapsed = (time.time() - t0) / 60
        logger.info(f"Phase MBR — 合并 {len(all_pools)} 模型候选 + MBR (已用 {elapsed:.1f}min)")
        results: List[Tuple[str, str]] = []
        for sid in tqdm(sample_ids, desc="  MBR"):
            combined = []
            for pools in all_pools:
                combined.extend(pools.get(sid, []))
            pp = self.postprocessor.postprocess_batch(combined) if combined else []
            chosen = self.mbr.pick(pp)
            if not chosen or not chosen.strip():
                chosen = "The tablet is too damaged to translate."
            results.append((sid, chosen))

            if len(results) % cfg.checkpoint_freq == 0:
                ckpt = Path(cfg.output_dir) / f"checkpoint_{len(results)}.csv"
                pd.DataFrame(results, columns=["id", "translation"]).to_csv(ckpt, index=False)
                logger.info(f"  Checkpoint: {len(results)} rows → {ckpt}")

        result_df = pd.DataFrame(results, columns=["id", "translation"])
        self._validate(result_df, t0)
        return result_df

    def _validate(self, df: pd.DataFrame, t0: float):
        logger = self.logger
        total_min = (time.time() - t0) / 60
        logger.info("=" * 60)
        empty = df["translation"].str.strip().eq("").sum()
        lens  = df["translation"].str.len()
        logger.info(f"Empty     : {empty} ({100*empty/max(1,len(df)):.2f}%)")
        logger.info(f"Len mean  : {lens.mean():.1f}  median: {lens.median():.1f}  "
                    f"min: {lens.min()}  max: {lens.max()}")
        logger.info(f"总耗时    : {total_min:.1f} min")
        for idx in [0, len(df)//4, len(df)//2, 3*len(df)//4, len(df)-1]:
            row = df.iloc[idx]
            logger.info(f"  ID {row['id']}: {str(row['translation'])[:80]}")
        logger.info("=" * 60)

# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────
def print_env(cfg: EnsembleMBRConfig):
    print(f"PyTorch  : {torch.__version__}")
    print(f"CUDA     : {torch.cuda.is_available()}")
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"GPU count: {n_gpu}")
    for i in range(n_gpu):
        name = torch.cuda.get_device_name(i)
        mem = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f"  GPU {i}  : {name} ({mem:.2f} GB)")
    print(f"BF16     : {_cuda_bf16_supported()}")
    print(f"AMP      : {cfg.use_amp}")
    print(f"Devices  : {cfg.devices}")
    print(f"Models   : {len(cfg.models)}")

cfg    = EnsembleMBRConfig()
logger = setup_logging(cfg.output_dir)
print_env(cfg)

logger.info(f"Loading test data: {cfg.test_data_path}")
test_df = pd.read_csv(cfg.test_data_path, encoding="utf-8")
logger.info(f"Test samples: {len(test_df)}")

engine     = DualGPUEngine(cfg, logger)
results_df = engine.run(test_df)

out_path = Path(cfg.output_dir) / "submission.csv"
results_df.to_csv(out_path, index=False)
logger.info(f"Saved → {out_path}  ({len(results_df)} rows)")

# 保存配置快照
cfg_snap = {
    "models": [
        {"path": m.path, "label": m.label, "rep_penalty": m.repetition_penalty,
         "beam_cands": m.num_beam_cands, "sample_per_temp": m.num_sample_cands_per_temp,
         "temps": m.sample_temperatures}
        for m in cfg.models
    ],
    "num_gpus": cfg.num_gpus,
    "devices": [str(d) for d in cfg.devices],
    "num_beams": cfg.num_beams,
    "length_penalty": cfg.length_penalty,
    "mbr_pool_cap": cfg.mbr_pool_cap,
    "mbr_metric": "geometric_mean(BLEU, chrF++)",
    "max_new_tokens": cfg.max_new_tokens,
    "use_amp": cfg.use_amp,
    "batch_size": cfg.batch_size,
}
with open(Path(cfg.output_dir) / "quad_dual_gpu_config.json", "w") as f:
    json.dump(cfg_snap, f, indent=2)

print("\n" + "="*60)
print("Quad-Model Dual-GPU complete!")
print(f"  Submission : {out_path}")
print(f"  Total rows : {len(results_df)}")
print("="*60)
