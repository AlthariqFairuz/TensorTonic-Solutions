import numpy as np

def classification_metrics(y_true: list[int], y_pred: list[int], average: str = "micro", pos_label: int = 1) -> dict:
    """
    Returns a dictionary containing accuracy, precision, recall, and f1. Rounding to six decimals is optional.
    """
    def f1_score(tp, fp, fn):
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        return precision, recall, f1

    labels = set(y_true) | set(y_pred)
    tp = {label: 0 for label in labels}
    fp = {label: 0 for label in labels}
    fn = {label: 0 for label in labels}
    for truth, guess in zip(y_true, y_pred):
        if truth == guess:
            tp[truth] += 1
        else:
            fp[guess] += 1
            fn[truth] += 1

    total = len(y_true)
    correct = sum(tp.values())

    if average == "micro":
        precision, recall, f1 = f1_score(correct, total - correct, total - correct)

    elif average == "binary":
        precision = recall = f1 = 0
        if pos_label in labels: # cek class yg positive utk case bianry
            precision, recall, f1 = f1_score(
                tp[pos_label], fp[pos_label], fn[pos_label]
            )

    else:
        precision = recall = f1 = 0.0
        for label in labels:
            support = tp[label] + fn[label]
            weight = support / total if average == "weighted" else 1 / len(labels)
            p, r, f = f1_score(tp[label], fp[label], fn[label])
            precision += weight * p
            recall += weight * r
            f1 += weight * f

    return {     
        "accuracy": round(correct / total, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }
        

        