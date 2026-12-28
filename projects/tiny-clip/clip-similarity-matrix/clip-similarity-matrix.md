## Why cosine similarity

The length of an embedding is easy for a network to change and says little about meaning. Rescaling to length 1 makes the model compare directions only, so a caption and a picture match when they point the same way in the shared space.

## Why a temperature

Cosine scores lie between -1 and 1, which is too narrow for a softmax to pick a clear winner. CLIP divides them by a learned temperature that starts at 0.07, which stretches the range to about -14 to 14. CLIP also stops the scale from passing 100 to keep training stable.