
import numpy as np

def pearson_correlation(X: list) -> np.ndarray:
    """
    Returns the Pearson correlation matrix as a NumPy array.
    """

    # Step 1: Convert input to NumPy array
    X = np.asarray(X, dtype=float)

    # Step 2: Center the data
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    # Step 3: Calculate sample covariance matrix
    n = X.shape[0]
    cov = (X_centered.T @ X_centered) / (n - 1)

    # Step 4: Calculate standard deviation of each feature
    std = np.sqrt(np.diag(cov))

    # Step 5: Calculate outer product of standard deviations
    denominator = np.outer(std, std)

    # Step 6: Initialize correlation matrix with NaN
    correlation = np.full(cov.shape, np.nan)

    # Step 7: Calculate correlation where denominator is nonzero
    np.divide(
        cov,
        denominator,
        out=correlation,
        where=denominator != 0
    )

    return correlation
