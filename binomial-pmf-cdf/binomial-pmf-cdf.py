import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    # Write code here

    # Calculate PMF: exactly k successes
    pmf = (
        math.comb(n, k)
        * (p ** k)
        * ((1 - p) ** (n - k))
    )

    # Calculate CDF: at most k successes
    cdf = 0.0

    for i in range(k + 1):
        probability = (
            math.comb(n, i)
            * (p ** i)
            * ((1 - p) ** (n - i))
        )

        cdf += probability

    return {
        "pmf": float(pmf),
        "cdf": float(cdf)
    }
