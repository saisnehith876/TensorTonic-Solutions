import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    pos = np.arange(seq_len)[:, None]          # column of positions: 0,1,2,...
    j = np.arange(d_model)[None, :]            # row of column numbers: 0,1,2,...

    two_i = (j // 2) * 2                       # Part 7: pair → "2i"
    angle = pos / (base ** (two_i / d_model))  # Part 4: pos / divisor

    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle[:, 0::2])       # even columns → sin
    pe[:, 1::2] = np.cos(angle[:, 1::2])       # odd columns  → cos
    return pe
    # Write code here
    