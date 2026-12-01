import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    # Write code here
    top = 0
    mag_a = 0
    mag_b = 0

    for i in range(len(a)):
        top += a[i] * b[i]

        mag_a += a[i] ** 2
        mag_b += b[i] ** 2

    bottom = math.sqrt(mag_a) * math.sqrt(mag_b)

    if bottom == 0:
        return 0.0

    return float(top / bottom)

        
    pass