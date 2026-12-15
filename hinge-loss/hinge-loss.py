import numpy as np

def hinge_loss(y_true: list, y_score: list, margin: float = 1.0, reduction: str = "mean") -> float:
    """
    Returns the loss as a float.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)

    if reduction == "mean" :
        return float(np.mean(np.maximum(0, margin - y_true * y_score)))
    elif reduction == "sum":
        return float(np.sum(np.maximum(0, margin - y_true * y_score)))
    else:
        return np.maximum(0, margin - y_true * y_score).tolist()