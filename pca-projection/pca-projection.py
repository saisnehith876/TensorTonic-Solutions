import numpy as np

def pca_projection(X: list, k: int) -> list:
    """
    Returns the centered data projected onto the top components.
    """

    # Convert input to NumPy array
    X = np.asarray(X, dtype=float)

    # Number of samples
    n = X.shape[0]

    # Step 1: Center the data
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    # Step 2: Compute sample covariance matrix
    cov = (X_centered.T @ X_centered) / (n - 1)

    # Step 3: Find eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Step 4: Sort eigenvalues in descending order
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]

    # Step 5: Select top-k eigenvectors
    W = eigenvectors[:, :k]

    # Make eigenvector signs deterministic
    for j in range(k):
        i = np.argmax(np.abs(W[:, j]))
        if W[i, j] < 0:
            W[:, j] *= -1

    # Step 6: Project centered data
    X_projected = X_centered @ W

    return X_projected.tolist()