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
(fill in after Step 4: ambiguous messages and how I resolved them)