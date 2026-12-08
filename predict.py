"""Interactive demo: type a Hinglish textile message, get the JSON.

AI-assisted: written with Claude (Anthropic).
  python predict.py                                  # LoRA adapter, interactive
  python predict.py --base                           # base model, for comparison
  python predict.py --text "neela rayon 200m bhej do"  # one message, no loop
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import BASE_ID, build_messages, validate_label
from infer import parse_json


def load(adapter="adapter"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, dtype=dtype).to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model, device


def predict(tok, model, device, text, max_new_tokens=96):
    enc = tok.apply_chat_template(build_messages(text), add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(device)
    with torch.no_grad():
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    return tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def show(raw):
    pred = parse_json(raw)
    if pred is None:
        print("  (not valid JSON)\n  raw:", raw)
        return
    print(json.dumps(pred, ensure_ascii=False, indent=2))
    problems = validate_label(pred)
    if problems:
        print("  schema problems:", problems)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="adapter")
    ap.add_argument("--base", action="store_true", help="use the base model without the adapter")
    ap.add_argument("--text", default=None, help="predict one message and exit")
    args = ap.parse_args()

    print("Loading model (first time downloads ~3 GB)...")
    tok, model, device = load(None if args.base else args.adapter)
    print(f"Ready on {device}. Model: {'base' if args.base else 'base + LoRA adapter'}")

    if args.text:
        show(predict(tok, model, device, args.text))
        return
    print("Type a message (or 'q' to quit).")
    while True:
        text = input("\nmessage> ").strip()
        if text.lower() in ("q", "quit", "exit", ""):
            break
        show(predict(tok, model, device, text))


if __name__ == "__main__":
    main()