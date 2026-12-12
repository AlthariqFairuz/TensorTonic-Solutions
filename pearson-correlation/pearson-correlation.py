import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the correlation matrix as a NumPy array.
    """
    data = np.asarray(X, dtype = float)
    num_samples = data.shape[0]
    feature_mean = np.mean(data, axis = 0)
    centered = data - feature_mean
    cov_mat = np.dot(centered.T, centered) / (num_samples - 1)
    feature_stds = np.sqrt(np.diag(cov_mat))
    std_outer_product = np.outer(feature_stds, feature_stds)
    corr_matrix = cov_mat / std_outer_product

    return corr_matrix