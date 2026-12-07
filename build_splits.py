"""Step 5b: build data/train.jsonl and data/test.jsonl with no family leakage.

AI-assisted: written with Claude (Anthropic). Run: python build_splits.py
Hand labels are the truth for all 50 hand-labelled messages; auto labels are used
only for the 150 synthetic train messages.
"""
import json
import sys
from collections import Counter
from pathlib import Path

from check_labels import load_auto, load_hand
from common import validate_label

DATA = Path("data")


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    auto = load_auto()
    hand, problems = load_hand()
    if problems:
        sys.exit("Hand labels have problems. Run check_labels.py and fix them first.")

    train, test = [], []
    for rid, r in sorted(auto.items()):
        if r["role"] == "train_synth":
            label, source = r["auto_label"], "synth"
        else:
            if rid not in hand:
                sys.exit(f"{rid} has no hand label")
            label, source = hand[rid], "hand"
        rec = dict(id=rid, text=r["text"], family=r["family"], slice=r["slice"],
                   source=source, label=label)
        (test if r["split"] == "test" else train).append(rec)

    errs = []
    for rec in train + test:
        errs += [f"{rec['id']}: {e}" for e in validate_label(rec["label"])]
    if len(test) != 20:
        errs.append(f"expected 20 test records, got {len(test)}")
    if len(train) != 180:
        errs.append(f"expected 180 train records, got {len(train)}")
    if any(r["source"] != "hand" for r in test):
        errs.append("test contains non-hand labels")
    n_hand_train = sum(r["source"] == "hand" for r in train)
    if n_hand_train != 30:
        errs.append(f"expected 30 hand-labelled train records, got {n_hand_train}")

    fam_overlap = {r["family"] for r in train} & {r["family"] for r in test}
    text_overlap = {r["text"].lower() for r in train} & {r["text"].lower() for r in test}
    if fam_overlap:
        errs.append(f"families in both splits: {sorted(fam_overlap)}")
    if text_overlap:
        errs.append(f"{len(text_overlap)} identical texts in both splits")

    if errs:
        for e in errs:
            print("  " + e)
        sys.exit("Splits NOT written.")

    write_jsonl(DATA / "train.jsonl", train)
    write_jsonl(DATA / "test.jsonl", test)

    def fams(rs):
        return len({r["family"] for r in rs})

    print(f"test.jsonl:  {len(test)} records, {fams(test)} families, "
          f"slices {dict(sorted(Counter(r['slice'] for r in test).items()))}")
    print(f"train.jsonl: {len(train)} records, {fams(train)} families "
          f"({n_hand_train} hand, {len(train) - n_hand_train} synth)")
    print(f"Family overlap train/test: {len(fam_overlap)}   Text overlap: {len(text_overlap)}")


if __name__ == "__main__":
    main()