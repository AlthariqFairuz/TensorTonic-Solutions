import torch
import torch.nn.functional as F


def clip_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns the symmetric contrastive loss as a 0-dimensional tensor.
    """
    labels = torch.arange(len(logits))
    img_to_txt = F.cross_entropy(logits, labels)
    txt_to_img = F.cross_entropy(logits.T, labels)
    return (img_to_txt + txt_to_img) / 2