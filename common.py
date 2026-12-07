"""Shared constants. train / infer / score all import this, so they cannot drift apart.

If you change the schema, change it HERE and in SCHEMA.md, then regenerate the data.
"""
import json

BASE_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # check the model card and record the licence in README

KEYS = ["intent", "item", "quantity", "unit", "color"]
INTENTS = ["price_check", "place_order", "stock_check", "sample_request"]
UNITS = ["meter", "kg", "than"]

SYSTEM_PROMPT = """You convert WhatsApp messages sent to a textile distributor (Hinglish, with typos) into ONE JSON object.
Reply with the JSON object only. No explanation, no code fences.

Keys (all five always present, in this order): intent, item, quantity, unit, color

- intent: one of "price_check", "place_order", "stock_check", "sample_request".
  If several apply, pick the first that matches in this order: price_check, stock_check, sample_request, place_order.
- item: lowercase English fabric name, e.g. "poly cotton", "georgette", "velvet" (makhmal = velvet, kapas = cotton).
- quantity: integer, in the unit the customer used. Convert Hindi number words: pachaas=50, sau=100, dedh sau=150, dhai sau=250, saade teen sau=350, hazaar=1000. Never convert between units.
- unit: "meter", "kg" or "than".
- color: lowercase English colour name (neela=blue, laal=red, hara=green, peela=yellow, safed=white, kala=black, gulabi=pink, narangi=orange, wine=maroon, slate=grey).
- If a field is not stated, use null. Never guess.
- Rates, prices, GSM numbers and deadlines are NOT quantities. Ignore them.
- If the customer corrects themselves ("red nahi, blue"), use the final choice."""


def build_messages(text):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": text},
    ]


def label_to_text(label):
    """Canonical JSON string used as the training target."""
    return json.dumps({k: label[k] for k in KEYS}, ensure_ascii=False)


def validate_label(label):
    """Return a list of problems (empty list = label obeys the schema)."""
    if not isinstance(label, dict):
        return ["label is not a JSON object"]
    errs = []
    if set(label) != set(KEYS):
        errs.append(f"keys must be exactly {KEYS}, got {sorted(label)}")
        return errs
    if label["intent"] not in INTENTS:
        errs.append(f"intent {label['intent']!r} not in {INTENTS}")
    for k in ("item", "color"):
        v = label[k]
        if v is not None and (not isinstance(v, str) or not v or v != v.lower()):
            errs.append(f"{k} must be null or a non-empty lowercase string, got {v!r}")
    q = label["quantity"]
    if q is not None and (isinstance(q, bool) or not isinstance(q, int) or q <= 0):
        errs.append(f"quantity must be null or a positive integer, got {q!r}")
    u = label["unit"]
    if u is not None and u not in UNITS:
        errs.append(f"unit {u!r} not in {UNITS} or null")
    if u is not None and q is None:
        errs.append("unit is set but quantity is null")
    return errs
