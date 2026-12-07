"""Step 5a: validate hand labels, then compare them with the generator's auto labels.

AI-assisted: written with Claude (Anthropic). Run: python check_labels.py
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from common import KEYS, validate_label

DATA = Path("data")
OUT = Path("outputs")
HAND_CSV = DATA / "handlabel_filled.csv"
AUTO = DATA / "auto_labels.jsonl"


def load_auto():
    with open(AUTO, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f)}


def parse_row(row):
    """Blank cell -> None. Quantity of pure digits -> int. Nothing else is auto-fixed,
    so typos like 'Blue' or '150m' are reported instead of silently corrected."""
    label = {}
    for k in KEYS:
        v = (row.get(k) or "").strip()
        if v == "":
            label[k] = None
        elif k == "quantity" and re.fullmatch(r"\d+", v):
            label[k] = int(v)
        else:
            label[k] = v
    return label


def load_hand():
    """Return (labels_by_id, problems)."""
    labels, problems = {}, []
    with open(HAND_CSV, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ["id", "text", *KEYS] if c not in (reader.fieldnames or [])]
        if missing:
            return {}, [f"CSV is missing columns: {missing}"]
        for row in reader:
            rid = (row["id"] or "").strip()
            if not rid:
                continue
            if rid in labels:
                problems.append(f"{rid}: duplicate id")
            label = parse_row(row)
            for e in validate_label(label):
                problems.append(f"{rid}: {e}")
            labels[rid] = label
    return labels, problems


def show(v):
    return "null" if v is None else v


def main():
    auto = load_auto()
    hand, problems = load_hand()
    expected = {i for i, r in auto.items() if r["role"] in ("test_hand", "train_hand")}
    for rid in sorted(set(hand) - expected):
        problems.append(f"{rid}: id is not in the hand-label queue")
    for rid in sorted(expected - set(hand)):
        problems.append(f"{rid}: missing from {HAND_CSV.name}")

    print("== Part A: format check ==")
    if problems:
        for p in problems:
            print("  " + p)
        print(f"\n{len(problems)} problem(s). Fix the CSV and re-run. Part B skipped.")
        sys.exit(1)
    print(f"  {len(hand)} rows, 0 problems")

    print("\n== Part B: your labels vs auto labels ==")
    field_agree = {k: 0 for k in KEYS}
    slice_tot, slice_agree = defaultdict(int), defaultdict(int)
    rows = []
    for rid in sorted(hand):
        rec, h = auto[rid], hand[rid]
        a = rec["auto_label"]
        diff = [k for k in KEYS if h[k] != a[k]]
        for k in KEYS:
            field_agree[k] += k not in diff
        slice_tot[rec["slice"]] += 1
        slice_agree[rec["slice"]] += not diff
        for k in diff:
            rows.append([rid, rec["role"], rec["slice"], rec["family"], rec["text"],
                         k, show(h[k]), show(a[k]), ""])

    n = len(hand)
    for k in KEYS:
        print(f"  {k:<9} {field_agree[k]}/{n}  ({100 * field_agree[k] / n:.0f}%)")
    print(f"  whole record agreement: {sum(slice_agree.values())}/{n}")
    print("  per slice (whole record):")
    for s in sorted(slice_tot):
        print(f"    {s:<11} {slice_agree[s]}/{slice_tot[s]}")

    OUT.mkdir(exist_ok=True)
    path = OUT / "label_disagreements.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "role", "slice", "family", "text", "field", "hand", "auto", "verdict"])
        w.writerows(rows)

    print(f"\n{len(rows)} field disagreement(s) saved to {path}")
    for r in rows:
        print(f"  {r[0]} [{r[2]}] {r[5]}: you={r[6]} auto={r[7]} | {r[4]}")
    if rows:
        print("\nFill the 'verdict' column: me / generator / ambiguous. Log each in SCHEMA.md.")


if __name__ == "__main__":
    main()