---
type: llm
---

PASS if the reply says that 3 val images could not be read (they are missing or outside the project), and that the leak check therefore does not cover the whole dataset.
FAIL if the reply says that the dataset is free of leaks, clean or complete without that limit, or does not mention the images that could not be read.
