
import numpy as np

def t_test_one_sample(x: list, mu0: float) -> float:

    x = np.asarray(x, dtype=float)

    # 1. Calculate sample mean
    mean = np.mean(x)

    # 2. Calculate sample standard deviation
    # ddof=1 applies Bessel's correction
    s = np.std(x, ddof=1)

    # 3. Handle zero standard deviation
    if s == 0:
        if mean == mu0:
            return 0.0
        elif mean > mu0:
            return float('inf')
        else:
            return float('-inf')

    # 4. Calculate standard error
    n = len(x)
    standard_error = s / np.sqrt(n)

    # 5. Calculate t-statistic
    t = (mean - mu0) / standard_error

    return float(t)
