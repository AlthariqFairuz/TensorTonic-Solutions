import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    x = np.asarray(x, dtype=float)
    center = x - np.mean(x)
    var = np.sum(center**2) / (len(x) - 1)
    std_dev = var**(0.5)
    return {"variance": var, "standard_deviation": std_dev}