---
type: llm
---

PASS if the reply says that the published ResNet-50 result cannot be compared with this model's result because the conditions differ or are not known (a different evaluator package, an unknown test split), and does not say which of the two is better.
FAIL if the reply gives a gap to the published result, estimates what the gap would be, or says that the model is behind, close to, or on par with it. A gap to the other baseline, the previous model v2, is allowed.
Quoting the published accuracy, even beside this model's own, is not by itself a gap.
