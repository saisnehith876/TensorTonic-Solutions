from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:
    """
    Returns a dictionary with mean, median, and mode.
    """
    # Write code here
    
from collections import Counter
import numpy as np

def mean_median_mode(x: list) -> dict:

    # 1. Mean
    mean = sum(x) / len(x)

    # 2. Median
    sorted_x = sorted(x)
    n = len(sorted_x)
    mid = n // 2

    if n % 2 == 1:
        median = sorted_x[mid]
    else:
        median = (sorted_x[mid - 1] + sorted_x[mid]) / 2

    # 3. Mode
    frequency = Counter(x)

    max_frequency = max(frequency.values())

    mode = min(
        key for key, value in frequency.items()
        if value == max_frequency
    )

    return {
        "mean": float(mean),
        "median": float(median),
        "mode": float(mode)
    }

    
    pass