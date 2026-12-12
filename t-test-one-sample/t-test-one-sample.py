import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:
    """
    Returns the t-statistic as a float.
    """
    x = np.asarray(x, dtype=float)
    mean = np.mean(x) - mu0 

    std_error = np.std(x, ddof=1) / np.sqrt(x.size)

    return mean / std_error
    
    