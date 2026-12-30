import torch
import torch.nn.functional as F


def recall_at_k(similarity: torch.Tensor, targets: list[int], k: int) -> float:
    """
    Returns the fraction of pictures whose correct caption is among the top k.
    """
    rows = torch.arange(len(similarity))
    correct = similarity[rows, torch.tensor(targets)].unsqueeze(1)
    higher = (similarity > correct).sum(dim=1)
    return (higher < k).float().mean().item()
