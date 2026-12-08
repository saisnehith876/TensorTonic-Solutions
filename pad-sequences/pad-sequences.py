import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    if not seqs:
        return np.empty((0,0), dtype=int)

    L= max_len if max_len is not None else max(len(s) for s in seqs)

    #out = np.full((len(s),L), pad_value, dtype=int)
    out = np.full((len(seqs), L), pad_value, dtype=int)  

    for i,s in enumerate(seqs):
        n = min(len(s),L)
        out[i,:n] = s[:n]

    return out