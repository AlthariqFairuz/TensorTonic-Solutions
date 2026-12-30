## Classes as sentences

A normal classifier learns one weight vector per class from labeled pictures. CLIP builds that vector from text instead: the class embedding is what the text encoder produces for a sentence naming the class. Any class you can write down becomes a classifier.

## Prompt ensembling

The CLIP paper found that a single prompt such as A photo of a dog is sensitive to wording. Averaging the embeddings of many prompts per class raised ImageNet accuracy by 3.5 points over the single default prompt, and prompt engineering plus ensembling together added almost 5 points.