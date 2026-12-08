# Label schema (Jargon Slayer SLM)

One JSON object per message. All 5 keys always present.

| Key      | Type            | Allowed values                                          |
|----------|-----------------|---------------------------------------------------------|
| intent   | string          | price_check, place_order, stock_check, sample_request   |
| item     | string or null  | lowercase English fabric name                           |
| quantity | integer or null | positive whole number, in the unit the customer used    |
| unit     | string or null  | meter, kg, than                                         |
| color    | string or null  | lowercase English colour name                           |

## Rules

1. Missing field = null. Never guess or infer. If the message does not say it, it is null.
2. Item: normalise typos and Hindi names to the English name
   (coton -> cotton, jorjet -> georgette, makhmal -> velvet, kapas -> cotton).
3. Colour: normalise to English (neela -> blue, laal -> red, hara -> green,
   peela -> yellow, safed -> white, kala -> black, gulabi -> pink, narangi -> orange, wine -> maroon, slate -> grey, kapas -> cotton).
4. Quantity: digits or Hindi number words become an integer
   (dedh sau = 150, dhai sau = 250, saade teen sau = 350, hazaar = 1000).
5. Unit: m / mtr / mtrs / metre = meter; kg / kgs / kilo = kg; than / thaan = than.
   NEVER convert between units (2 than stays 2 than, not metres).
6. Unit is set only if quantity is set. No quantity means both are null.
7. Not quantities: rates and prices (Rs / rupay), GSM numbers, deadlines. Ignore them.
8. Corrections: the customer's final choice wins ("red nahi, blue" -> blue).
9. Intent priority when several apply: price_check > stock_check > sample_request > place_order.
10. Blank cell in the CSV = null.

## Decisions I made myself
1. m062 — Item correction
Message: "KALA NAHI, RED POLY COTTAN CHAHIYE 200 METERS KAL TAK"
My initial label: cotton
Final label: poly cotton
Reason: I initially missed the word "POLY". The customer clearly requested poly cotton, so I corrected my label.

2. m071 — Colour correction
Message: "crep slate 600meter chahiye, rate 340 tak ho to bloo"
My initial label: blue
Final label: grey
Reason: The word "slate" maps to grey in the schema. I initially interpreted "bloo" as blue, but decided that the clearly stated colour "slate" should be used.

3. m181 — Ambiguous colour
Message: "bhai kle gorgete ke 400 metre book kar do"
My label: null
Generator label: black
Final decision: null
Reason: "kle" might be a typing mistake for "kale", meaning black, but the colour is not clearly stated. Following the no-guessing rule, I kept the colour as null.

Summary
m062: Corrected my item label from cotton to poly cotton.
m071: Corrected my colour label from blue to grey.
m181: Kept colour as null because the message was ambiguous.

- m181: "bhai kle gorgete ke 400 metre book kar do". In Step 5 I labelled color=null
  and marked it ambiguous: "kle" is not a word, and rule 1 says never guess.
  Revisited during error analysis: "kle" sits in the colour position and is "kale"
  (black) with one letter dropped. My typo rule (nela -> blue, velvit -> velvet)
  says normalise it, so null was inconsistent with my own schema. Changed to black.
  This was the only disagreement between my 50 hand labels and the generator (98% agreement).