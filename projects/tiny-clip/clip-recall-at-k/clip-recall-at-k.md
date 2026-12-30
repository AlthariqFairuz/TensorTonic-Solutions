## Why recall at k

A search system shows a short list, so what matters is whether the right answer is near the top, not its exact score. Recall at 1 asks for the very best match; recall at 5 forgives near misses. The CLIP paper reports both for image to text and text to image search.

## Ties

Trained models rarely produce exact ties, but tiny grids of scores do. Fixing the rule (strictly higher scores push the answer down) makes the number reproducible.