"""
LoRA 微调 byt5-akkadian-mbr-v6 → lora_mbr_v6
==============================================
基座: byt5-akkadian-mbr-v6
训练数据: high_score_above_34.csv (9343条, geo_score>=34)
验证数据: high_score_val.csv (800条)

策略:
  - LoRA r=32, alpha=64, targets=q,k,v,o,wi,wo
  - lr=1e-4, cosine schedule, 10% warmup
  - label_smoothing=0.1
  - early stopping patience=3
  - BF16 混合精度
  - 训练完自动 merge → lora_mbr_v6/merged/

用法:
  python lora_mbr_v6.py
  python lora_mbr_v6.py --epochs 20 --lr 8e-5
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

def setup_logger(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for h in logging.root.handlers[:]:
        logging.root.removeHandler(h)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(output_dir, "train.log"), encoding="utf-8"),
        ],
    )
    return logging.getLogger("lora_mbr_v6")

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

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
    return df.rename(columns=col_map)

def label_smoothed_loss(logits, labels, smoothing=0.1, pad_id=-100):
    B, T, V = logits.shape
    loss_fct = torch.nn.CrossEntropyLoss(reduction='none', ignore_index=pad_id)
    ce = loss_fct(logits.view(-1, V), labels.view(-1)).view(B, T)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    smooth = -log_probs.mean(dim=-1)
    mask = (labels != pad_id).float()
    per_token = (1.0 - smoothing) * ce + smoothing * smooth
    return (per_token * mask).sum() / mask.sum().clamp(min=1)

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
        n = (lab != -100).sum().item()
        total_loss += out.loss.item() * n
        total_tok += n
    model.train()
    return total_loss / max(1, total_tok)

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
    log.info(f"  Checkpoint saved: epoch={epoch+1}, val_loss={best_val_loss:.4f}")

def load_checkpoint(output_dir, model, optimizer, scheduler, device, log):
    ckpt_path = os.path.join(output_dir, CKPT_FILE)
    last_lora = os.path.join(output_dir, "last_lora")
    if not os.path.exists(ckpt_path) or not os.path.exists(last_lora):
        return 0, float('inf'), 0
    log.info("  Found checkpoint, resuming...")
    ckpt = torch.load(ckpt_path, map_location=device)
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
    from peft import set_peft_model_state_dict
    lora_sf = os.path.join(last_lora, "adapter_model.safetensors")
    lora_bin = os.path.join(last_lora, "adapter_model.bin")
    if os.path.exists(lora_sf):
        from safetensors.torch import load_file
        state = load_file(lora_sf, device=str(device))
    else:
        state = torch.load(lora_bin, map_location=device)
    set_peft_model_state_dict(model, state)
    start = ckpt['epoch'] + 1
    patience = ckpt.get('patience_counter', 0)
    log.info(f"  Resumed from epoch {start}, best_val_loss={ckpt['best_val_loss']:.4f}")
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

    log.info(f"Base model: {args.model}")
    log.info(f"Output: {args.output}")
    log.info(f"LoRA: r={args.lora_r}, alpha={args.lora_alpha}, "
             f"dropout={args.lora_dropout}, targets={args.lora_targets}")
    log.info(f"Training: epochs={args.epochs}, bs={args.batch_size}, "
             f"accum={args.grad_accum}, lr={args.lr}")
    log.info(f"Label smoothing: {args.label_smoothing}")
    log.info(f"Early stopping patience: {args.patience}")

    train_df = load_csv(args.train_data)
    val_df = load_csv(args.val_data)
    log.info(f"Train: {len(train_df)} samples ({args.train_data})")
    log.info(f"Val:   {len(val_df)} samples ({args.val_data})")

    os.makedirs(args.output, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float32)

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_targets.split(","),
        bias="none",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    model = model.to(device)

    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    if use_amp:
        log.info("BF16 mixed precision: ON")

    train_ds = AkkadianDataset(train_df, tokenizer, args.max_src_len, args.max_tgt_len)
    val_ds = AkkadianDataset(val_df, tokenizer, args.max_src_len, args.max_tgt_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False,
                            num_workers=4, pin_memory=True)

    total_steps = len(train_loader) * args.epochs // args.grad_accum
    warmup_steps = int(total_steps * 0.10)
    log.info(f"Total steps: {total_steps}, warmup: {warmup_steps}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    start_epoch, best_val_loss, patience_counter = load_checkpoint(
        args.output, model, optimizer, scheduler, device, log)

    if start_epoch >= args.epochs:
        log.info(f"Training already done ({args.epochs} epochs), skipping to merge")
    else:
        lora_dir = os.path.join(args.output, "best_lora")
        os.makedirs(lora_dir, exist_ok=True)
        log.info(f"{'='*60}")
        log.info(f"Training: epoch {start_epoch+1} → {args.epochs}")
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

                if (step + 1) % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

                pbar.set_postfix(loss=f"{ep_loss/nb:.4f}",
                                 lr=f"{scheduler.get_last_lr()[0]:.2e}")

            vl = eval_loss(model, val_loader, device, use_amp)
            ep_min = (time.time() - ep_t0) / 60
            log.info(f"E{epoch+1}/{args.epochs}: train_loss={ep_loss/nb:.4f}, "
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
                    log.info(f"  Early stopping at epoch {epoch+1}")
                    stopped_early = True
                    save_checkpoint(args.output, epoch, model, optimizer, scheduler,
                                    best_val_loss, patience_counter, log)
                    break

            save_checkpoint(args.output, epoch, model, optimizer, scheduler,
                            best_val_loss, patience_counter, log)

        if not stopped_early:
            log.info("Training complete (all epochs)")

    # ===== Merge LoRA → full model =====
    lora_dir = os.path.join(args.output, "best_lora")
    if not os.path.exists(lora_dir):
        log.error(f"best_lora not found at {lora_dir}, cannot merge")
        return

    log.info("Merging LoRA → full model...")
    del model; torch.cuda.empty_cache(); gc.collect()

    base = AutoModelForSeq2SeqLM.from_pretrained(args.model, torch_dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, lora_dir).merge_and_unload()
    merged_path = os.path.join(args.output, "merged")
    os.makedirs(merged_path, exist_ok=True)
    merged.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)
    log.info(f"Merged model → {merged_path}")

    del merged, base; torch.cuda.empty_cache(); gc.collect()

    total_min = (time.time() - t0) / 60
    result = {
        'base_model': args.model,
        'train_data': args.train_data,
        'train_samples': len(train_df),
        'val_data': args.val_data,
        'val_samples': len(val_df),
        'best_val_loss': best_val_loss,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'lr': args.lr,
        'epochs': args.epochs,
        'label_smoothing': args.label_smoothing,
        'total_time_min': round(total_min, 1),
    }
    with open(os.path.join(args.output, 'train_result.json'), 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    log.info(f"{'='*60}")
    log.info(f"Done! Total time: {total_min:.1f} min")
    log.info(f"Merged model ready at: {merged_path}")
    log.info(f"{'='*60}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str,
                   default="./byt5-akkadian-mbr-v6")
    p.add_argument("--train_data", type=str,
                   default="./high_score_above_34.csv")
    p.add_argument("--val_data", type=str,
                   default="./high_score_val.csv")
    p.add_argument("--output", type=str,
                   default="./lora_mbr_v6")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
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
