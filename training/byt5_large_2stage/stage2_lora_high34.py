"""
byt5-large 阶段2: LoRA 微调（高质量数据精调）
================================================
两阶段训练的第二阶段，用于 2base+1large ensemble 的 large 模型。
  基座: 阶段1的产物 ./byt5-large-stage1/merged
  训练数据: high_score_train.csv (geo_score >= 34，约8846条，
            = high_score_above_34.csv 去掉800条验证集后的训练部分)
  验证数据: high_score_val.csv (800条, 同为 >= 34 分，与训练集不重叠)
  lr 1e-4, r=32, alpha=64, label_smoothing=0.1
  warmup 10%, early stopping patience=3
  训练完自动 merge → merged/

数据准备: 先用 data/ 流程得到 high_score_above_34.csv，
          再用 split_val.py 切成 train/val。

用法 (接阶段1的输出):
  python stage2_lora_high34.py \
      --model ./byt5-large-stage1/merged \
      --train_data high_score_train.csv \
      --val_data high_score_val.csv \
      --output ./lora-large-stage2

断点续训: 直接重新运行同样的命令
"""
import os, sys, math, json, random, argparse, gc, logging, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from tqdm.auto import tqdm
import sacrebleu

def setup_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    log_path = os.path.join(output_dir, "train.log")
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    return logging.getLogger("lora_finetune")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class AkkadianDataset(Dataset):
    def __init__(self, df, tokenizer, max_src_len=512, max_tgt_len=384):
        self.tokenizer = tokenizer
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len
        self.sources = df['source'].tolist()
        self.targets = df['target'].tolist()
    def __len__(self):
        return len(self.sources)
    def __getitem__(self, idx):
        src = "translate Akkadian to English: " + str(self.sources[idx])
        tgt = str(self.targets[idx])
        src_enc = self.tokenizer(src, max_length=self.max_src_len,
            padding='max_length', truncation=True, return_tensors='pt')
        tgt_enc = self.tokenizer(tgt, max_length=self.max_tgt_len,
            padding='max_length', truncation=True, return_tensors='pt')
        labels = tgt_enc.input_ids.squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            'input_ids': src_enc.input_ids.squeeze(),
            'attention_mask': src_enc.attention_mask.squeeze(),
            'labels': labels,
        }

def load_csv(path):
    df = pd.read_csv(path)
    col_map = {}
    for c in df.columns:
        cl = c.lower().strip()
        if '阿卡德' in c or 'akkadian' in cl or 'source' in cl:
            col_map[c] = 'source'
        elif '英文' in c or 'english' in cl or 'target' in cl or 'translation' in cl:
            col_map[c] = 'target'
    df = df.rename(columns=col_map)
    return df

def label_smoothed_loss(logits, labels, smoothing=0.1, pad_id=-100):
    """Label smoothing cross-entropy, ignoring pad tokens."""
    B, T, V = logits.shape
    # standard CE
    loss_fct = torch.nn.CrossEntropyLoss(reduction='none', ignore_index=pad_id)
    ce = loss_fct(logits.view(-1, V), labels.view(-1)).view(B, T)
    # smooth part: -log(1/V) uniform over vocab
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    smooth = -log_probs.mean(dim=-1)  # (B, T)
    # combine
    mask = (labels != pad_id).float()
    per_token = (1.0 - smoothing) * ce + smoothing * smooth
    loss = (per_token * mask).sum() / mask.sum().clamp(min=1)
    return loss

@torch.no_grad()
def eval_loss(model, loader, device, use_amp=False):
    model.eval()
    total_loss, total_tok = 0, 0
    for b in loader:
        ids = b['input_ids'].to(device)
        attn = b['attention_mask'].to(device)
        lab = b['labels'].to(device)
        if use_amp:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(input_ids=ids, attention_mask=attn, labels=lab)
        else:
            out = model(input_ids=ids, attention_mask=attn, labels=lab)
        n = (b['labels'] != -100).sum().item()
        total_loss += out.loss.item() * n
        total_tok += n
    model.train()
    return total_loss / max(1, total_tok)

@torch.no_grad()
def eval_bleu(model, tokenizer, df, device, args, use_amp=False):
    model.eval()
    texts = ["translate Akkadian to English: " + str(s) for s in df['source']]
    refs = [str(t) for t in df['target']]
    preds = []
    for i in tqdm(range(0, len(texts), args.eval_batch_size), desc="  eval", leave=False):
        batch = texts[i:i+args.eval_batch_size]
        enc = tokenizer(batch, max_length=args.max_src_len, padding=True,
                        truncation=True, return_tensors='pt')
        ids = enc.input_ids.to(device)
        attn = enc.attention_mask.to(device)
        if use_amp:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model.generate(
                    input_ids=ids, attention_mask=attn,
                    num_beams=4, max_new_tokens=args.max_tgt_len,
                    length_penalty=0.8, repetition_penalty=1.1,
                    early_stopping=True, use_cache=True)
        else:
            out = model.generate(
                input_ids=ids, attention_mask=attn,
                num_beams=4, max_new_tokens=args.max_tgt_len,
                length_penalty=0.8, repetition_penalty=1.1,
                early_stopping=True, use_cache=True)
        preds.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    chrf = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
    geo = math.sqrt(bleu * chrf) if bleu > 0 and chrf > 0 else 0.0
    model.train()
    return {'bleu': bleu, 'chrf': chrf, 'geo_mean': geo}

# ── 断点续训 ──
CKPT_FILE = "training_state.pt"

def save_checkpoint(output_dir, epoch, model, optimizer, scheduler,
                    best_val_loss, patience_counter, log):
    torch.save({
        'epoch': epoch,
        'best_val_loss': best_val_loss,
        'patience_counter': patience_counter,
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
    }, os.path.join(output_dir, CKPT_FILE))
    model.save_pretrained(os.path.join(output_dir, "last_lora"))
    log.info(f"  Checkpoint 已保存: epoch={epoch+1}, val_loss={best_val_loss:.4f}")

def load_checkpoint(output_dir, model, optimizer, scheduler, device, log):
    ckpt_path = os.path.join(output_dir, CKPT_FILE)
    last_lora = os.path.join(output_dir, "last_lora")
    if not os.path.exists(ckpt_path) or not os.path.exists(last_lora):
        return 0, float('inf'), 0
    log.info(f"  发现断点, 正在恢复...")
    ckpt = torch.load(ckpt_path, map_location=device)
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    from peft import set_peft_model_state_dict
    lora_bin = os.path.join(last_lora, "adapter_model.bin")
    lora_sf = os.path.join(last_lora, "adapter_model.safetensors")
    if os.path.exists(lora_bin):
        state = torch.load(lora_bin, map_location=device)
    else:
        from safetensors.torch import load_file
        state = load_file(lora_sf, device=str(device))
    set_peft_model_state_dict(model, state)
    start = ckpt['epoch'] + 1
    patience = ckpt.get('patience_counter', 0)
    log.info(f"  恢复成功: 从 epoch {start} 继续, best_val_loss={ckpt['best_val_loss']:.4f}")
    return start, ckpt['best_val_loss'], patience

def main(args):
    log = setup_logger(args.output)
    t0 = time.time()
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log.info(f"Device: {device}")
    if torch.cuda.is_available():
        log.info(f"GPU: {torch.cuda.get_device_name(0)}, "
                 f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

    log.info(f"基础模型: {args.model}")
    log.info(f"LoRA 阶段2 (v3): r={args.lora_r}, alpha={args.lora_alpha}, "
             f"dropout={args.lora_dropout}, targets={args.lora_targets}")
    log.info(f"训练: epochs={args.epochs}, bs={args.batch_size}, "
             f"accum={args.grad_accum}, lr={args.lr}")
    log.info(f"Label smoothing: {args.label_smoothing}")
    log.info(f"Early stopping patience: {args.patience}")

    train_df = load_csv(args.train_data)
    val_df = load_csv(args.val_data)
    log.info(f"训练数据: {len(train_df)} 条 ({args.train_data})")
    log.info(f"验证数据: {len(val_df)} 条 ({args.val_data})")

    os.makedirs(args.output, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float32)
    lora_cfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=args.lora_r,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=args.lora_targets.split(","), bias="none")
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model = model.to(device)

    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if use_amp:
        log.info("BF16 混合精度: ON")

    train_ds = AkkadianDataset(train_df, tokenizer, args.max_src_len, args.max_tgt_len)
    val_ds = AkkadianDataset(val_df, tokenizer, args.max_src_len, args.max_tgt_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size*2, shuffle=False,
                            num_workers=4, pin_memory=True)

    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * 0.10)  # 10% warmup
    log.info(f"Total steps: {total_steps}, warmup: {warmup_steps}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_epoch, best_val_loss, patience_counter = load_checkpoint(
        args.output, model, optimizer, scheduler, device, log)

    if start_epoch >= args.epochs:
        log.info(f"训练已完成 ({args.epochs} epochs), 跳过训练阶段")
    else:
        lora_dir = os.path.join(args.output, "best_lora")
        log.info(f"{'='*60}")
        log.info(f"开始训练: epoch {start_epoch+1} → {args.epochs}")
        log.info(f"{'='*60}")

        stopped_early = False
        for epoch in range(start_epoch, args.epochs):
            ep_t0 = time.time()
            model.train()
            ep_loss, nb = 0, 0
            pbar = tqdm(train_loader, desc=f"  E{epoch+1}/{args.epochs}")
            optimizer.zero_grad()

            for step, batch in enumerate(pbar):
                ids = batch['input_ids'].to(device)
                attn = batch['attention_mask'].to(device)
                lab = batch['labels'].to(device)
                if use_amp:
                    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                        out = model(input_ids=ids, attention_mask=attn, labels=lab)
                        loss = label_smoothed_loss(
                            out.logits, lab, smoothing=args.label_smoothing
                        ) / args.grad_accum
                    loss.backward()
                else:
                    out = model(input_ids=ids, attention_mask=attn, labels=lab)
                    loss = label_smoothed_loss(
                        out.logits, lab, smoothing=args.label_smoothing
                    ) / args.grad_accum
                    loss.backward()
                ep_loss += out.loss.item()
                nb += 1
                if (step+1) % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                pbar.set_postfix(loss=f"{ep_loss/nb:.4f}",
                                 lr=f"{scheduler.get_last_lr()[0]:.2e}")

            vl = eval_loss(model, val_loader, device, use_amp)
            ep_min = (time.time() - ep_t0) / 60
            train_loss = ep_loss / nb
            log.info(f"E{epoch+1}/{args.epochs}: train_loss={train_loss:.4f}, "
                     f"val_loss={vl:.4f}, time={ep_min:.1f}min")

            if vl < best_val_loss:
                best_val_loss = vl
                patience_counter = 0
                model.save_pretrained(lora_dir)
                tokenizer.save_pretrained(lora_dir)
                log.info(f"  ★ best model saved (val_loss={vl:.4f})")
            else:
                patience_counter += 1
                log.info(f"  No improvement. Patience: {patience_counter}/{args.patience}")
                if patience_counter >= args.patience:
                    log.info(f"  Early stopping triggered at epoch {epoch+1}")
                    stopped_early = True
                    save_checkpoint(args.output, epoch, model, optimizer, scheduler,
                                    best_val_loss, patience_counter, log)
                    break

            save_checkpoint(args.output, epoch, model, optimizer, scheduler,
                            best_val_loss, patience_counter, log)

        if not stopped_early:
            log.info("训练完成 (所有 epochs)")

    # ===== Merge LoRA → 完整模型 (跳过 BLEU, 直接 merge) =====
    lora_dir = os.path.join(args.output, "best_lora")
    scores = {'val_loss': best_val_loss}
    del model; torch.cuda.empty_cache(); gc.collect()
    base = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, lora_dir).merge_and_unload()
    merged_path = os.path.join(args.output, "merged")
    os.makedirs(merged_path, exist_ok=True)
    merged.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    log.info(f"合并模型 -> {merged_path}")
    del merged, base; torch.cuda.empty_cache(); gc.collect()

    total_min = (time.time() - t0) / 60
    scores['total_time_min'] = round(total_min, 1)
    with open(os.path.join(args.output, 'train_result.json'), 'w') as f:
        json.dump(scores, f, indent=2, ensure_ascii=False)

    log.info(f"{'='*60}")
    log.info(f"完成! 总耗时: {total_min:.1f} min")
    log.info(f"merged/ 可直接当普通模型用于推理")
    log.info(f"{'='*60}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="./byt5-large-stage1/merged")
    p.add_argument("--train_data", type=str, default="high_score_train.csv")
    p.add_argument("--val_data", type=str, default="high_score_val.csv")
    p.add_argument("--output", type=str, default="./lora-large-stage2")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)              # v3: 1.5e-4→1e-4
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--max_src_len", type=int, default=512)
    p.add_argument("--max_tgt_len", type=int, default=384)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--lora_targets", type=str, default="q,k,v,o,wi,wo")
    args = p.parse_args()
    main(args)
