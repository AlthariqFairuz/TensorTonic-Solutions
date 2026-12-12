import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    x = np.array(x)
    
    rng = np.random.default_rng(seed)
    index_matrix = rng.integers(0, x.size, size=(n_bootstrap, x.size))

    boot_mean = np.mean(x[index_matrix], axis=1)
    boot_mean = np.sort(boot_mean)
    alpha = 1 - ci
    lower, upper = np.quantile(boot_mean, [(alpha / 2), (1 - alpha / 2)])

    return {"bootstrap_mean": np.mean(boot_mean), "lower": lower, "upper": upper}