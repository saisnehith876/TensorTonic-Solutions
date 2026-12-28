import numpy as np

def covariance_matrix(X: list) -> np.ndarray:
    """
    Returns the covariance matrix as a NumPy array.
    """
    # Write code here

    X = np.asarray(X, dtype = float)

    N = X.shape[0]

    mean = np.mean(X,axis=0)

    x_center = X - mean

    covariance = (x_center.T @ x_center) / (N-1)

    return covariance