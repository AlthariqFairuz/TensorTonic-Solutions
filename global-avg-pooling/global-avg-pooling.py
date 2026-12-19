import numpy as np

def global_avg_pool(x: list) -> np.ndarray:
    """
    Returns a spatially averaged NumPy array with shape (C,) or (N, C).
    """
    def calculate_avg(feat_map):
        avg = []
        for channel in feat_map:
            total = 0
            count = 0
            for row in channel:
                for col in row:
                    total += col
                    count += 1
            avg.append(total / count)
        return avg

    if np.ndim(x[0][0]) == 1:
        return np.array(calculate_avg(x))

    return np.array([calculate_avg(feat_map) for feat_map in x])