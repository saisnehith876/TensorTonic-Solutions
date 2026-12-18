import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    x = np.asarray(x, dtype=np.float64)

    if rng is not None:
        r = rng.random(x.shape)

    else:
        r= rng.random.random(x.shape)

    mask = (r< (1-p))/ (1-p)
    ans = x * mask

    return ans, mask
    