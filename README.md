# Jargon Slayer: LoRA fine-tuning a 1.5B model to read Hinglish textile orders

Turning WhatsApp messages sent to a textile distributor (Hinglish, typos, rates, corrections)
into one strict JSON record: `intent, item, quantity, unit, color`.

**Result:** on 20 held-out messages from sentence families never seen in training, exact match went
from **0/20 (base)** and **3/20 (base + 5 few-shot examples)** to **13/20 (LoRA adapter)**.
The adapter never got a message wrong that a baseline got right. Its main remaining failure:
it invents a colour when the customer didn't give one (6 of its 7 errors).

**Video walkthrough (3 min):** https://drive.google.com/file/d/1cNd-I03k7CsfdHDWLGWgnq3xqTFnYKoc/view?usp=sharing

## 1. Results

| Model | Exact match | 95% Wilson CI | Strict JSON |
|---|---|---|---|
| Base Qwen2.5-1.5B-Instruct | 0/20 (0%) | 0.0 to 16.1% | 0/20 |
| Base + 5 few-shot examples (from train) | 3/20 (15%) | 5.2 to 36.0% | 20/20 |
| **LoRA adapter (lr 2e-4)** | **13/20 (65%)** | **43.3 to 81.9%** | **20/20** |
| LoRA ablation (lr 1e-2) | 0/20 (0%) | 0.0 to 16.1% | 0/20 parsed |

**Paired comparison (same 20 messages):** the adapter was right on every message the few-shot
model got right, plus 10 more (10 vs 0, exact McNemar p ≈ 0.002). Against the base model: 13 vs 0
(p ≈ 0.0002). With n = 20 the confidence interval is wide, so the paired result is the stronger evidence.

**Per slice (4 test messages each, so 1 message = 25 points):**

| Slice | What it tests | Base | Few-shot | Adapter |
|---|---|---|---|---|
| plain | digits, e.g. "400 metre" | 0/4 | 0/4 | 4/4 |
| correction | "red nahi, blue": final choice wins | 0/4 | 0/4 | 4/4 |
| distractor | rates / GSM that are not quantities | 0/4 | 2/4 | 3/4 |
| numword | Hindi number words, e.g. "dedh sau" | 0/4 | 1/4 | 2/4 |
| missing | fields absent, so they must be null | 0/4 | 0/4 | **0/4** |

**Per field (adapter):** intent 19/20, item 18/20, quantity 18/20, unit 20/20, color 14/20.

**Reading the baselines:** the base model wrapped every answer in a ```json code fence (0/20 strict)
and was weak on content (item 6/20, colour 5/20). Few-shot fixed the format completely (20/20 strict)
but barely fixed the content (3/20). Prompting taught the format; fine-tuning taught the schema.

Note: the score was 12/20 before I corrected one test label (m181, see Section 6).
Both versions are kept: `outputs/scores_before_label_fix.json` and `outputs/scores.json`.

## 2. Task and schema

One JSON object per message, all five keys always present. Full rules: [SCHEMA.md](SCHEMA.md).

| Key | Values |
|---|---|
| intent | price_check, place_order, stock_check, sample_request |
| item | lowercase English fabric name (jorjet → georgette, kapas → cotton) |
| quantity | integer in the customer's unit, Hindi number words converted |
| unit | meter, kg, than (never converted between units) |
| color | lowercase English (neela → blue, wine → maroon) |

Not stated means null, never guessed. Rates, GSM numbers and deadlines are not quantities.
If several intents apply: price_check > stock_check > sample_request > place_order.

## 3. Dataset

- **200 synthetic messages** from 25 template families (`generate_data.py`, seed 7), across 5 slices.
  Each slice represents one way a wrong record costs the distributor money.
- **Family split, not a random split:** 10 families are test-only and 15 are train-only, so the
  test measures new sentence shapes, not memorised ones. Verified: 0 shared families, 0 shared texts.
- **Test:** 20 messages, all hand-labelled by me. **Train:** 180 = 30 hand-labelled + 150 auto-labelled.
- **Hand labelling:** I labelled 50 messages without looking at the generator's labels, one column
  at a time (all intents, then all items, and so on) to stay consistent. Agreement with the generator:
  **49/50 (98%)**. The one disagreement (m181) is discussed in Section 6.
- **My changes to the generator:**  I rewrote or customised at least 10 templates to make the generated
messages more natural and varied. These included plain_price, plain_order, plain_stock, plain_order_t
plain_price_t, nw_order, nw_price, nw_order_t, dist_price_t, and corr_order_t. I focused on making the
messages sound more like everyday Hinglish WhatsApp conversations while preserving their intended labels
and test categories. Added vocabulary: kapas → cotton; maroon (marun, wine) and grey (gray, slate)
orange (narangi); more unit spellings (metr, etc.).
Added vocabulary: kapas → cotton; maroon (marun, wine) and grey (gray, slate); orange (narangi);
more unit spellings (metr, etc.).
- Noise: random typos, dropped punctuation, "bhai/sir/ji" prefixes, "urgent/kal tak" suffixes, 8% UPPERCASE.

## 4. Method

| | |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct, Apache 2.0 |
| Adapter | LoRA r=16, alpha=32, dropout 0.05, on q/k/v/o/gate/up/down projections, 18,464,768 trainable params |
| Training | 3 epochs, batch 4, grad accumulation 2, AdamW lr 2e-4, 10% warmup then linear decay, fp16 mixed precision, seed 42 |
| Loss | only on the JSON answer tokens (prompt tokens masked) |
| Prompt | identical system prompt for every model (`common.py`) |
| Decoding | greedy, max 96 new tokens, identical for all runs |
| Hardware | Google Colab, Tesla T4; training took 2.1 min |
| Versions | torch 2.14.1, transformers 5.24.1, peft 0.22.0 |

Training loss: 0.56 at the first step, about 0.001 at the last step (`outputs/train_log_main.json`).

## 5. Experiment log (in order)

1. **Generated data**, rewrote templates, re-ran until the messages sounded real, then froze the data (seed 7).
2. **Hand-labelled 50** and compared with the generator: 98% agreement, with 1 row flagged as ambiguous.
3. **Added my custom vocabulary to the system prompt before the baseline** (kapas, wine, slate, narangi),
   so the base model wasn't penalised for conventions it was never told. Prompt frozen after this.
4. **Inference crashed on Colab:** in transformers 5.x, `apply_chat_template(return_tensors="pt")` returns
   a BatchEncoding instead of a tensor. Fixed with `return_dict=True`, and pinned the versions.
5. **Baselines:** base 0/20, few-shot 3/20.
6. **Main LoRA run (lr 2e-4):** loss 0.56 → ~0.001, 12/20 on test.
7. **Failed run, LR ablation (lr 1e-2, 50 times higher):** the loss became NaN at epoch 1, step 39, when the learning rate was approximately 0.00794. With NaN weights, the model produced invalid outputs (`!!!!!!`), resulting in 0/20 parseable JSON predictions. This demonstrates that an excessively high learning rate can destabilise LoRA training.
8. **Error analysis** found that one "error" was my own test label (m181). Resolved by my schema rule,
   then everything re-scored: 13/20.

## 6. Decisions I made myself

**m181, `bhai kle gorgete ke 400 metre book kar do`.** During labelling I set color=null and marked
the row ambiguous, because "kle" isn't a word and my rule 1 says never guess. Error analysis later showed
the adapter predicted `black`. Before changing anything, I checked my own rules: "kle" is in the
colour position and is "kale" (black) with one letter dropped, and my schema normalises typos
(nela → blue, velvit → velvet). So null was inconsistent with my own rules, and I changed it to black.
To avoid fixing only labels that help my model, I re-audited all 20 test labels against the generator:
this was the only disagreement. Evidence: it was marked ambiguous in Step 5, before training
(`outputs/label_disagreements_before_fix.csv`, git history). The same fix lowered the base model's
colour score from 6 to 5, so it wasn't one-sided.


## 7. Error analysis (adapter, 7 errors)

| Error type | Messages | Count |
|---|---|---|
| Invented a colour that wasn't in the message | m026, m040, m043, m048, m094, m186 | 6 |
| Invented an item that wasn't in the message | m026, m048 | 2 |
| Misread a number word (baarah → 4, do sau → 100) | m094, m186 | 2 |
| Intent flipped (uppercase + typo "RATTE" for rate) | m005 | 1 |

**Root cause:** 14 of the 15 training templates contain a colour, and all 15 contain an item, so 93% of
training examples had a colour and 100% had an item. The model never learned that colour and item can
be null. It did learn null for quantity, which was absent in 3 training families. Every test message
without a colour (6/6) got an invented one. If the model had only output null for colour, exact match
would have been 15/20.

**Business cost:** an invented colour is the worst kind of error for a distributor. The wrong dye lot
gets dispatched, when a null would have triggered a cheap clarifying question.

**One error traced in full: m040**

- Input: `bhai kapas ka sample bhejo`
- Expected: `{"intent": "sample_request", "item": "cotton", "quantity": null, "unit": null, "color": null}`
- Actual: the same, except `"color": "blue"`
- Why: the only sample-request template in training is `{C} {I} ka sample bhej do bhaiya`, so every
  sample request the model saw had a colour. It got everything else right, including kapas → cotton
  and the null quantity, so this is a data-coverage failure, not a comprehension failure.

### Live probes (not part of the score)
Typed by me after training, to test the error analysis:

| Message | quantity | color | Note |
|---|---|---|---|
| bhai dho sau meter cotton order kar | 150 ✗ | blue ✗ | unseen spelling "dho"; colour invented |
| bhai do sau meter cotton order kar | 200 | blue ✗| spelling seen in training |
| bhai 200 meter cotton order kar | 200 | blue ✗ | digits |

The colour was invented every time no colour was given, which matches the Section 7 root cause.
Number words only work for the exact spellings seen in training, so the next experiment should add
spelling variants (do/dho, sau/so) and more numbers, not just more examples.

## 8. Limitations

- 20 test messages: each one is worth 5 points, and the 95% CI for the adapter is 43 to 82%.
- Test families are unseen, but the vocabulary and generator are shared with training. This measures
  generalisation to new sentence shapes, not to real customers' messages.
- No validation set: the near-zero training loss could hide memorisation. The test score is the only
  evidence of generalisation.
- The base model got a lenient JSON parser (code fences were stripped), which helps it, not the adapter.
- A single training seed, so run-to-run variance is unmeasured.

## 9. Next experiment

Add training templates where colour and item are absent (so null appears for every field), plus more
Hindi number words (baarah, do sau), retrain with the same settings, and check whether the missing
slice moves from 0/4. Prediction: colour hallucination drops, and exact match rises to about 15/20.

## 10. AI assistance

I used Claude (Anthropic) throughout. **AI-written code:** `common.py`, the `generate_data.py` scaffold,
`check_labels.py`, `build_splits.py`, `infer.py`, `score.py`, `train.py`, `predict.py` and the first draft of this README.
**My work:** rewriting 10 templates and the vocabulary, all 50 hand labels, editing SCHEMA.md and writing its decisions section, running every experiment on Colab, and resolving m181.
Suggested by Claude, carried out by me: the SCHEMA.md template, labelling one column at a time, adding my custom vocabulary to the prompt before the baseline, the few-shot baseline, the high-LR ablation, and the paired McNemar comparison.
in SCHEMA.md, running every experiment on Colab, and choosing and checking the m181 resolution.
**Where the AI was wrong:** the AI-written `infer.py` crashed under transformers 5.24.1 (Section 5,
item 4). I hit the error on Colab, the AI diagnosed it, I applied the fix and pinned the versions.


## 11. Reproduce

```bash
pip install -r requirements.txt
python generate_data.py --seed 7          # do not re-run after labelling
python check_labels.py
python build_splits.py
# Colab T4:
python infer.py --out outputs/base_predictions.jsonl
python infer.py --few_shot --out outputs/fewshot_predictions.jsonl
python train.py --run_name main --out adapter
python infer.py --adapter adapter --out outputs/adapted_predictions.jsonl
python train.py --run_name high_lr --lr 1e-2 --out adapter_high_lr
python infer.py --adapter adapter_high_lr --out outputs/high_lr_predictions.jsonl
# anywhere:
python score.py outputs/base_predictions.jsonl outputs/fewshot_predictions.jsonl outputs/adapted_predictions.jsonl outputs/high_lr_predictions.jsonl
```
## Try it
python predict.py            # type your own message, get the JSON
python predict.py --base     # same, with the base model for comparison

## 12. Repo layout

```
common.py          schema, prompt, validator (shared by everything)
generate_data.py   template families -> 200 messages
check_labels.py    validates hand labels, compares with generator
build_splits.py    family-disjoint train/test
train.py           LoRA training
infer.py           message -> JSON (base / few-shot / adapter)
score.py           exact match, per field, per slice, Wilson CI
predict.py         type your own message, get the JSON
SCHEMA.md          labelling rules + my decisions
data/              generated data, hand labels, train/test splits
adapter/           trained LoRA adapter + train_config.json
outputs/           predictions, scores, training logs, label disagreements
```