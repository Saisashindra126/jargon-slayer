"""Step 7: LoRA fine-tune Qwen2.5-1.5B-Instruct on data/train.jsonl (never test).

AI-assisted: written with Claude (Anthropic).
  Main run:     python train.py --run_name main --out adapter
  LR ablation:  python train.py --run_name high_lr --lr 1e-2 --out adapter_high_lr
- Loss is computed only on the JSON answer tokens, not on the prompt.
- Prompts use the same chat template as infer.py, so train and test formatting are identical.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BASE_ID, build_messages, label_to_text


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode(tok, rec, end_id):
    enc = tok.apply_chat_template(build_messages(rec["text"]), add_generation_prompt=True,
                                  tokenize=True, return_dict=True)
    prompt = enc["input_ids"]
    if prompt and isinstance(prompt[0], list):
        prompt = prompt[0]
    target = tok(label_to_text(rec["label"]), add_special_tokens=False)["input_ids"] + [end_id]
    return prompt + target, [-100] * len(prompt) + target


def collate(batch, pad_id):
    longest = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), longest), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), longest), -100, dtype=torch.long)
    att = torch.zeros((len(batch), longest), dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, att, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--out", default="adapter")
    ap.add_argument("--run_name", default="main")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if "test" in Path(args.train).name:
        sys.exit("Refusing to train on a test file.")
    if not torch.cuda.is_available():
        sys.exit("No GPU found. In Colab: Runtime -> Change runtime type -> T4 GPU.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    gpu = torch.cuda.get_device_name(0)
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | "
          f"peft {peft.__version__} | {gpu}")

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, dtype=torch.float16).to("cuda")
    model.config.use_cache = False
    lora = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:  # LoRA weights in fp32 so fp16 mixed precision is stable on a T4
        p.data = p.data.float()
    model.print_trainable_parameters()

    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    data = [encode(tok, r, end_id) for r in read_jsonl(args.train)]
    print(f"{len(data)} training examples, longest {max(len(x) for x, _ in data)} tokens")

    batches_per_epoch = math.ceil(len(data) / args.batch)
    total_updates = math.ceil(batches_per_epoch / args.grad_accum) * args.epochs
    warm = max(1, int(total_updates * args.warmup))
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else max(0.0, (total_updates - s) / max(1, total_updates - warm)))
    scaler = torch.amp.GradScaler("cuda")

    log, step, updates, t0 = [], 0, 0, time.time()
    model.train()
    for epoch in range(1, args.epochs + 1):
        random.shuffle(data)
        for b in range(0, len(data), args.batch):
            ids, att, labels = [t.to("cuda") for t in collate(data[b:b + args.batch], tok.pad_token_id)]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(input_ids=ids, attention_mask=att, labels=labels).loss
            scaler.scale(loss / args.grad_accum).backward()
            step += 1
            if step % args.grad_accum == 0 or b + args.batch >= len(data):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                updates += 1
            log.append(dict(epoch=epoch, step=step, loss=round(loss.item(), 4),
                            lr=sched.get_last_lr()[0]))
            if step % 5 == 0:
                print(f"epoch {epoch} step {step:3d} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e}")

    minutes = round((time.time() - t0) / 60, 1)
    out = Path(args.out)
    model.save_pretrained(out)
    cfg = dict(vars(args), base=BASE_ID, n_train=len(data), updates=updates, minutes=minutes,
               torch=torch.__version__, transformers=transformers.__version__,
               peft=peft.__version__, gpu=gpu)
    (out / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    Path("outputs").mkdir(exist_ok=True)
    Path(f"outputs/train_log_{args.run_name}.json").write_text(json.dumps(log, indent=1), encoding="utf-8")

    def mean_loss(e):
        vals = [r["loss"] for r in log if r["epoch"] == e and not math.isnan(r["loss"])]
        return round(sum(vals) / len(vals), 4) if vals else float("nan")

    print(f"\nDone in {minutes} min, {updates} optimizer updates")
    print("mean loss per epoch: " + "  ".join(f"e{e}={mean_loss(e)}" for e in range(1, args.epochs + 1)))
    print(f"Adapter saved -> {out}/   log -> outputs/train_log_{args.run_name}.json")


if __name__ == "__main__":
    main()