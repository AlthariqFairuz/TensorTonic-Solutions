import torch
import torch.nn.functional as F


def zero_shot_predict(image_emb: torch.Tensor, prompt_emb: torch.Tensor) -> list[int]:
    """
    Returns the predicted class index for every picture.
    """

    image_emb = F.normalize(image_emb, dim=1)
    prompt_emb = F.normalize(prompt_emb, dim=2)                      # each sentence

    w = F.normalize(prompt_emb.mean(dim=1), dim=1)                # (C, D), one per class

    scores = image_emb @ w.T                                      # (N, C)
    return scores.argmax(dim=1).tolist()