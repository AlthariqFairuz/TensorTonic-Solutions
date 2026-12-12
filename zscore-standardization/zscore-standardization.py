import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -> np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    # Write code here
    X = np.asarray(X, dtype = float)
    X_mean = np.mean(X, keepdims=True, axis = axis)
    X_dev = np.std(X, keepdims=True, axis=axis)
    X_dev = np.where(X_dev > eps, X_dev, 1.0)
    return (X - X_mean) / X_dev