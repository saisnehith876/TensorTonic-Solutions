import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    rows = len(A)
    cols = len(A[0])

    #ans = np.zeros((cols,rows), dttype = np.asaaray(A).dttype)
    result = np.zeros((cols, rows), dtype=np.asarray(A).dtype)

    for i in range(rows):
        for j in range(cols):
            result[j][i] = A[i][j]

    return result
    pass
