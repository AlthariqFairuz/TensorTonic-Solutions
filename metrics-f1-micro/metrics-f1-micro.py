def f1_micro(y_true: list[int], y_pred: list[int]) -> float:
    """
    Returns the micro-averaged F1 score as a Python float. Rounding to four decimals is optional.
    """
    tp = fp = fn = 0.0
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp += 1.0
        else:
            fp += 1.0   
            fn += 1.0  
    denom = 2*tp + fp + fn
    if denom == 0.0:
        return 0.0
    return round(2*tp / denom, 4)