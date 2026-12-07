"""Step 6/8: run the model on test messages and save raw + parsed JSON predictions.

AI-assisted: written with Claude (Anthropic).
  Base:      python infer.py --out outputs/base_predictions.jsonl
  Few-shot:  python infer.py --few_shot --out outputs/fewshot_predictions.jsonl
  Adapted:   python infer.py --adapter adapter --out outputs/adapted_predictions.jsonl
Every run uses the same system prompt, greedy decoding and max_new_tokens.
"""
import argparse
import json
import re
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BASE_ID, build_messages, label_to_text


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def few_shot_examples(train_path):
    """One hand-labelled TRAIN example per slice, fixed order. Never uses test data."""
    picked = {}
    for r in read_jsonl(train_path):
        if r["source"] == "hand" and r["slice"] not in picked:
            picked[r["slice"]] = r
    shots = []
    for s in sorted(picked):
        shots += [{"role": "user", "content": picked[s]["text"]},
                  {"role": "assistant", "content": label_to_text(picked[s]["label"])}]
    return shots


def is_strict_json(raw):
    """True only if the whole reply is one JSON object (what the prompt asked for)."""
    try:
        return isinstance(json.loads(raw), dict)
    except json.JSONDecodeError:
        return False


def parse_json(raw):
    """Lenient parse: also accepts a JSON object wrapped in extra text or code fences."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*?\}", raw, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, dict) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--few_shot", action="store_true")
    ap.add_argument("--max_new_tokens", type=int, default=96)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | {device}{gpu}")

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, torch_dtype=dtype).to(device)
    if args.adapter:
        import peft
        from peft import PeftModel
        print(f"peft {peft.__version__} | adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    shots = few_shot_examples("data/train.jsonl") if args.few_shot else []
    records = read_jsonl(args.input)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f:
        for i, r in enumerate(records, 1):
            msgs = build_messages(r["text"])
            msgs = msgs[:1] + shots + msgs[1:]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                          return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(ids, attention_mask=torch.ones_like(ids),
                                     max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
            raw = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
            pred = parse_json(raw)
            f.write(json.dumps(dict(id=r["id"], text=r["text"], slice=r["slice"],
                                    family=r["family"], gold=r["label"], raw=raw, pred=pred,
                                    strict_json=is_strict_json(raw)),
                               ensure_ascii=False) + "\n")
            print(f"[{i}/{len(records)}] {r['id']} {'ok ' if pred else 'BAD'} {raw[:90]!r}")
    print(f"Saved {len(records)} predictions -> {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()