"""Generate 200 synthetic Hinglish textile messages from template FAMILIES.

Why families? A small model can memorise a sentence skeleton. If the same skeleton is in
train and test, the test is not really "unseen". So each family lives in exactly ONE split.

Five "slices" = five ways a wrong record costs the distributor money:
  plain       clean-ish digits ("500m")
  numword     Hinglish number words ("dedh sau meter")
  distractor  extra numbers that are NOT quantity (rate, GSM)
  correction  customer changes their mind ("red nahi, blue")
  missing     fields not mentioned -> must be null, never guessed

>>> EDIT FAMILIES BELOW. Rewrite the Hinglish the way people you know actually text. <<<
The more the templates sound like you, the more original and realistic the dataset is.
Placeholders: {I}=item {C}=colour {W}=wrong (corrected-away) colour {Q}=quantity+unit
              {D}=a rate in rupees (distractor) {G}=GSM number (distractor)
"""
import argparse
import csv
import json
import random
import re
from collections import namedtuple
from pathlib import Path

from common import KEYS, validate_label

Family = namedtuple("Family", "name slice split intent template")

FAMILIES = [
    # ---- plain ----
    Family("plain_price", "plain", "train", "price_check", "{I} {C} ka {Q} lena hai, aaj ka rate batao"),
    Family("plain_order", "plain", "train", "place_order", "{Q} {I} {C} mere godown bhej dena"),
    Family("plain_stock", "plain", "train", "stock_check", "{C} {I} ka maal pada hai kya? {Q} chahiye"),
    Family("plain_order_t", "plain", "test", "place_order", "bhai {C} {I} ke {Q} book kar do"),
    Family("plain_price_t", "plain", "test", "price_check", "{I} {C} ka {Q} ka bhav kya doge?"),
    # ---- numword ----
    Family("nw_order", "numword", "train", "place_order", "kal ki gaadi mein {Q} {I} {C} rakhwa dena"),
    Family("nw_price", "numword", "train", "price_check", "{I} {C} ke {Q} ka kya bhaav hai?"),
    Family("nw_stock", "numword", "train", "stock_check", "{Q} {I} milega kya {C} colour me"),
    Family("nw_order_t", "numword", "test", "place_order", "{C} {I} ke {Q} bhejne ki setting kar do"),
    Family("nw_price_t", "numword", "test", "price_check", "{Q} {I} lena hai, kitne ka padega?"),
    # ---- distractor ----
    Family("dist_price", "distractor", "train", "price_check", "{I} {C} {Q} chahiye, rate {D} tak ho to bolo"),
    Family("dist_order", "distractor", "train", "place_order", "{Q} {I} {C} de do, {D} rupay ke hisaab se"),
    Family("dist_stock", "distractor", "train", "stock_check", "{G} gsm {I} {C} hai kya? {Q} chahiye"),
    Family("dist_price_t", "distractor", "test", "price_check", "{I} {C} ka {Q} rate batao, {G} GSM wala chahiye"),
    Family("dist_order_t", "distractor", "test", "place_order", "{Q} {I} {C} confirm kar do, pichli baar {D} me diya tha"),
    # ---- correction ----
    Family("corr_order1", "correction", "train", "place_order", "{W} nahi, {C} {I} chahiye {Q}"),
    Family("corr_order2", "correction", "train", "place_order", "pehle {W} bola tha, par ab {C} {I} bhej do {Q}"),
    Family("corr_price", "correction", "train", "price_check", "{Q} {I} {W} ka rate batao... nahi {C} ka"),
    Family("corr_order_t", "correction", "test", "place_order", "{W} shade cancel, {C} {I} ke {Q} final kar do"),
    Family("corr_stock_t", "correction", "test", "stock_check", "{W} wala nahi chahiye, {C} {I} {Q} available hai?"),
    # ---- missing fields ----
    Family("miss_price", "missing", "train", "price_check", "{I} ka rate?"),
    Family("miss_stock", "missing", "train", "stock_check", "{C} {I} hai?"),
    Family("miss_sample", "missing", "train", "sample_request", "{C} {I} ka sample bhej do bhaiya"),
    Family("miss_sample_t", "missing", "test", "sample_request", "{I} ka sample bhejo"),
    Family("miss_price_t", "missing", "test", "price_check", "{Q} chahiye, rate kya hai"),
]

N_PER_TEST_FAMILY = 2    # 10 test families x 2  = 20 test messages
N_PER_TRAIN_FAMILY = 12  # 15 train families x 12 = 180 train messages
N_HAND_PER_TRAIN_FAMILY = 2  # 15 x 2 = 30 of the train messages are hand-labelled by YOU

ITEMS = {
    "poly cotton": ["poly cotton", "polycotton", "poly coton", "poly cottan"],
    "cotton": ["cotton", "coton", "cottan", "kotton", "koton","kapas"],
    "rayon": ["rayon", "rayan", "raayon"],
    "georgette": ["georgette", "jorjet", "georgete", "jorjette"],
    "crepe": ["crepe", "crep", "crape"],
    "chiffon": ["chiffon", "shifon", "chifon"],
    "satin": ["satin", "saatin", "sateen"],
    "denim": ["denim", "denem","denin"],
    "linen": ["linen", "linnen", "leenen"],
    "velvet": ["velvet", "velvit", "makhmal", "makhamal"],
}
COLORS = {
    "blue": ["blue", "neela", "nila"],
    "red": ["red", "laal", "lal"],
    "green": ["green", "hara", "harra"],
    "yellow": ["yellow", "peela", "pila"],
    "white": ["white", "safed", "safaid", "safaid"],
    "black": ["black", "kala", "kaala", "kale"],
    "pink": ["pink", "gulabi", "gulabii"],
    "orange": ["orange", "narangi", "narangee"],
    "maroon": ["maroon", "marun", "maran", "wine"],
    "grey": ["grey", "gray", "slate"],
}
UNIT_SURFACE = {
    "meter": ["m", "mtr", "meter", "metre", "mtrs", "metres", "meters","metr"],
    "kg": ["kg", "kgs", "kilo"],
    "than": ["than", "thaan"],
}
DIGIT_QTY = {
    "meter": [30, 40, 50, 60, 75, 80, 100, 120, 150, 200, 250, 300, 350, 400, 450, 500, 600, 800, 1000, 1200],
    "kg": [5, 10, 15, 20, 25, 30, 50, 100],
    "than": [2, 3, 4, 5, 6, 8, 10, 12, 15, 20],
}
WORD_QTY = {  # Hinglish number words, per unit (keeps quantities realistic)
    "meter": {50: ["pachaas"], 100: ["sau", "ek sau"], 150: ["dedh sau"], 200: ["do sau"],
              250: ["dhai sau"], 300: ["teen sau"], 350: ["saade teen sau"], 400: ["chaar sau"],
              500: ["paanch sau"], 600: ["chhe sau"], 1000: ["hazaar", "ek hazaar"],
              1500: ["dedh hazaar"], 2000: ["do hazaar"]},
    "kg": {5: ["paanch"], 10: ["das"], 20: ["bees"], 25: ["pachchees"], 50: ["pachaas"], 100: ["sau"]},
    "than": {2: ["do"], 3: ["teen"], 5: ["paanch"], 10: ["das"], 12: ["baarah"], 20: ["bees"]},
}


def typo(word, rng):
    """Cheap WhatsApp-style typo. Only touches purely alphabetic words (never digits)."""
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(["swap", "drop", "dup"])
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "drop":
        return word[:i] + word[i + 1:]
    return word[:i] + word[i] + word[i:]


def add_noise(text, rng, p_typo=0.10):
    words = [typo(w, rng) if rng.random() < p_typo else w for w in text.split(" ")]
    t = " ".join(words)
    if rng.random() < 0.30:
        t = t.replace(",", "").replace("?", "")
    if rng.random() < 0.35:
        t = rng.choice(["bhai", "bhaiya", "sir", "boss", "ji"]) + " " + t
    if rng.random() < 0.25:
        t = t + " " + rng.choice(["kal tak", "urgent", "jaldi", "aaj hi", "plz", "\U0001F64F"])
    if rng.random() < 0.08:
        t = t.upper()
    return t


def make_one(fam, rng):
    slots = set(re.findall(r"\{(\w)\}", fam.template))
    label = {k: None for k in KEYS}
    label["intent"] = fam.intent
    s = {}
    if "I" in slots:
        canon = rng.choice(list(ITEMS))
        label["item"], s["I"] = canon, rng.choice(ITEMS[canon])
    if "C" in slots:
        canon = rng.choice(list(COLORS))
        label["color"], s["C"] = canon, rng.choice(COLORS[canon])
    if "W" in slots:
        wrong = rng.choice([c for c in COLORS if c != label["color"]])
        s["W"] = rng.choice(COLORS[wrong])
    n = None
    if "Q" in slots:
        unit = rng.choices(["meter", "than", "kg"], weights=[6, 3, 1])[0]
        if fam.slice == "numword":
            n = rng.choice(list(WORD_QTY[unit]))
            s["Q"] = f"{rng.choice(WORD_QTY[unit][n])} {rng.choice(UNIT_SURFACE[unit])}"
        else:
            n = rng.choice(DIGIT_QTY[unit])
            u = rng.choice(UNIT_SURFACE[unit])
            s["Q"] = f"{n}{u}" if rng.random() < 0.5 else f"{n} {u}"
        label["quantity"], label["unit"] = n, unit
    if "D" in slots:
        d = rng.choice(range(45, 360, 5))
        while d == n:
            d = rng.choice(range(45, 360, 5))
        s["D"] = str(d)
    if "G" in slots:
        g = rng.choice([40, 60, 80, 100, 120, 150])
        while g == n:
            g = rng.choice([40, 60, 80, 100, 120, 150])
        s["G"] = str(g)
    return add_noise(fam.template.format(**s), rng), label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    seen, records = set(), []
    for fam in FAMILIES:
        n = N_PER_TEST_FAMILY if fam.split == "test" else N_PER_TRAIN_FAMILY
        made, tries = [], 0
        while len(made) < n and tries < 1000:
            tries += 1
            text, label = make_one(fam, rng)
            if text.lower() in seen:
                continue
            seen.add(text.lower())
            made.append((text, label))
        if len(made) < n:
            raise SystemExit(f"Could not make {n} unique messages for family {fam.name!r}; "
                             "add more vocabulary or lower N_PER_*_FAMILY.")
        for j, (text, label) in enumerate(made):
            problems = validate_label(label)
            assert not problems, (fam.name, text, problems)
            if fam.split == "test":
                role = "test_hand"
            elif j < N_HAND_PER_TRAIN_FAMILY:
                role = "train_hand"
            else:
                role = "train_synth"
            records.append(dict(text=text, family=fam.name, slice=fam.slice,
                                split=fam.split, role=role, auto_label=label))

    rng.shuffle(records)
    for i, r in enumerate(records, 1):
        r["id"] = f"m{i:03d}"

    with open(out / "auto_labels.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    queue = [r for r in records if r["role"] in ("test_hand", "train_hand")]
    with open(out / "handlabel_queue.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "text", "intent", "item", "quantity", "unit", "color"])
        for r in queue:
            w.writerow([r["id"], r["text"], "", "", "", "", ""])

    roles = {}
    for r in records:
        roles[r["role"]] = roles.get(r["role"], 0) + 1
    print(f"Wrote {len(records)} messages -> {out}/auto_labels.jsonl   roles: {roles}")
    print(f"Wrote {len(queue)} rows to label -> {out}/handlabel_queue.csv")
    print("\nNEXT: fill intent/item/quantity/unit/color in handlabel_queue.csv BY HAND, save it as")
    print(f"      {out}/handlabel_filled.csv, and do NOT open auto_labels.jsonl until you are done.")
    print("      Blank cell = null. Rules are in SCHEMA.md.")


if __name__ == "__main__":
    main()
