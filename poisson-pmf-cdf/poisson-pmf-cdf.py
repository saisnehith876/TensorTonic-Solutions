import math

def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """

    # Probability of zero events
    probability = math.exp(-lam)

    # CDF starts with probability of zero events
    cdf = probability

    # Calculate probabilities from 1 through k
    for i in range(1, k + 1):

        # Recurrence relationship
        probability = probability * lam / i

        # Add current probability to CDF
        cdf += probability

    # At the end, probability contains P(X = k)
    pmf = probability

    return {
        "pmf": float(pmf),
        "cdf": float(cdf)
    }