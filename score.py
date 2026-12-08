"""Step 6/8: exact-match scoring + per-field + per-slice + Wilson 95% CI.

AI-assisted: written with Claude (Anthropic).
  python score.py outputs/base_predictions.jsonl outputs/fewshot_predictions.jsonl [...]
Exact match = all 5 keys present, no extra keys, every value equal AND same type
(so "150" as a string does not match 150).
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

from common import KEYS


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def same(a, b):
    return a == b and type(a) is type(b)


def field_ok(pred, gold, k):
    return isinstance(pred, dict) and k in pred and same(pred[k], gold[k])


def exact(pred, gold):
    return isinstance(pred, dict) and set(pred) == set(KEYS) and all(same(pred[k], gold[k]) for k in KEYS)

def load_gold(path="data/test.jsonl"):
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r["label"] for r in map(json.loads, f)}

def score_file(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    gold = load_gold()
    for r in rows:
        r["gold"] = gold[r["id"]]
    n = len(rows)
    if n == 0:
        sys.exit(f"{path} is empty: the inference run probably crashed. Re-run infer.py first.")
    k = sum(exact(r["pred"], r["gold"]) for r in rows)
    lo, hi = wilson(k, n)
    slice_tot, slice_ok = defaultdict(int), defaultdict(int)
    for r in rows:
        slice_tot[r["slice"]] += 1
        slice_ok[r["slice"]] += exact(r["pred"], r["gold"])
    return {
        "file": str(path),
        "n": n,
        "exact_match": k,
        "exact_match_pct": round(100 * k / n, 1),
        "wilson_95ci_pct": [round(100 * lo, 1), round(100 * hi, 1)],
        "json_parsed": sum(r["pred"] is not None for r in rows),
        "strict_json": sum(r["strict_json"] for r in rows),
        "per_field": {key: sum(field_ok(r["pred"], r["gold"], key) for r in rows) for key in KEYS},
        "per_slice": {s: f"{slice_ok[s]}/{slice_tot[s]}" for s in sorted(slice_tot)},
        "wrong_ids": [r["id"] for r in rows if not exact(r["pred"], r["gold"])],
    }


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python score.py outputs/<name>_predictions.jsonl [...]")
    scores_path = Path("outputs/scores.json")
    all_scores = json.loads(scores_path.read_text(encoding="utf-8")) if scores_path.exists() else {}

    for p in sys.argv[1:]:
        name = Path(p).stem.replace("_predictions", "")
        s = score_file(p)
        all_scores[name] = s
        print(f"\n=== {name} ===")
        print(f"  exact match   {s['exact_match']}/{s['n']} = {s['exact_match_pct']}%  "
              f"(95% CI {s['wilson_95ci_pct'][0]}-{s['wilson_95ci_pct'][1]}%)")
        print(f"  JSON parsed   {s['json_parsed']}/{s['n']}   strict JSON only: {s['strict_json']}/{s['n']}")
        print("  per field     " + "  ".join(f"{k}={v}/{s['n']}" for k, v in s["per_field"].items()))
        print("  per slice     " + "  ".join(f"{k}={v}" for k, v in s["per_slice"].items()))
        print(f"  wrong ids     {s['wrong_ids']}")

    scores_path.parent.mkdir(exist_ok=True)
    scores_path.write_text(json.dumps(all_scores, indent=2), encoding="utf-8")
    print(f"\nSaved -> {scores_path}")


if __name__ == "__main__":
    main()