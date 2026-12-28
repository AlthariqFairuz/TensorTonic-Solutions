import torch
import torch.nn.functional as F


def similarity_matrix(image_emb: torch.Tensor, text_emb: torch.Tensor, temperature: float) -> torch.Tensor:
    """
    Returns the (N, M) matrix of cosine similarities divided by the temperature.
    """
    image_emb = image_emb / image_emb.norm(dim=1, keepdim=True)
    text_emb = text_emb / text_emb.norm(dim=1, keepdim=True)
    return image_emb @ text_emb.T / temperature