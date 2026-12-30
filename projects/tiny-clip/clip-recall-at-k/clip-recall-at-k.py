import torch
import torch.nn.functional as F


def recall_at_k(similarity: torch.Tensor, targets: list[int], k: int) -> float:
    """
    Returns the fraction of pictures whose correct caption is among the top k.
    """
    hits = 0

    for i in range(len(similarity)):
        scores = similarity[i].tolist()
        correct = scores[targets[i]]

        higher = 0
        for j in scores:
            if j > correct:
                higher += 1

        if higher < k:
            hits += 1

    return hits / len(similarity)