# Binomial Probability Mass Function (PMF) and Cumulative Distribution Function
## 1. What is this problem about?

A **Bernoulli trial** is an experiment with only two possible outcomes:

- **Success**
- **Failure**

For example, tossing a coin is a Bernoulli trial:

- Probability of getting Heads (success): `p = 0.5`
- Probability of getting Tails (failure): `1 - p = 0.5`

A **binomial distribution** describes the number of successes in a fixed
number of independent Bernoulli trials.

This problem asks us to calculate two probabilities:

1. **PMF:** Probability of getting exactly `k` successes.
2. **CDF:** Probability of getting at most `k` successes.

---
## 2. PMF --- Probability Mass Function

The PMF calculates the probability of getting **exactly **`k`** successes**
in `n` independent trials.
### Formula

\[ P(X = k) = \binom{n}{k} p^k (1-p)^{n-k} \]

Where:

---

Symbol Meaning

---

`n` Total number of trials

`k` Required number of successes

`p` Probability of success in one trial

`1 - p` Probability of failure in one trial
## `C(n, k)`, or ,`n choose k`, Number of ways to arrange ,`k`,
,successes among ,`n`, trials

The combination term is calculated as:

\[ \binom{n}{k} = \frac{n!}{k!(n-k)!} \]
### Example: Exactly 2 heads in 5 coin tosses

Given:

```
n = 5
p = 0.5
k = 2
```

**Step 1: Calculate the number of combinations.**

\[ \binom{5}{2} = \frac{5!}{2!3!} = 10 \]

There are 10 possible arrangements containing exactly two successes.

**Step 2: Calculate the probability of the successes.**

\[ p^k = 0.5^2 = 0.25 \]

**Step 3: Calculate the probability of the failures.**

There are `n - k = 3` failures.

\[ (1-p)^{n-k} = 0.5^3 = 0.125 \]

**Step 4: Multiply all three parts.**

\[ P(X=2) = 10 \times 0.25 \times 0.125 \]\[ \boxed{P(X=2) = 0.3125} \]

Therefore, the probability of getting exactly two heads in five fair
coin tosses is `0.3125`, or `31.25%`.

---
## 3. CDF --- Cumulative Distribution Function

The CDF calculates the probability of getting **at most **`k`** successes**.

In other words, it includes every possible success count from zero up to
and including `k`.
### Formula

\[ P(X \leq k) = \sum_{i=0}^{k} \binom{n}{i}p^i(1-p)^{n-i} \]

Here, `i` represents each possible number of successes.

For example, if `k = 2`, the CDF adds:

- Probability of 0 successes.
- Probability of 1 success.
- Probability of 2 successes.
### Example: At most 2 heads in 5 coin tosses

Using the same values:

```
n = 5
p = 0.5
k = 2
```

Calculate each probability separately.

**Exactly 0 successes:**

\[ P(X=0) = \binom{5}{0}(0.5)^0(0.5)^5 \]\[ P(X=0) = 0.03125 \]

**Exactly 1 success:**

\[ P(X=1) = \binom{5}{1}(0.5)^1(0.5)^4 \]\[ P(X=1) = 0.15625 \]

**Exactly 2 successes:**

\[ P(X=2) = \binom{5}{2}(0.5)^2(0.5)^3 \]\[ P(X=2) = 0.3125 \]

Now add all three probabilities:

\[ P(X \leq 2) = 0.03125 + 0.15625 + 0.3125 \]\[ \boxed{P(X \leq 2) = 0.5} \]

Therefore, the probability of getting at most two heads in five fair
coin tosses is `0.5`, or `50%`.
### PMF vs. CDF

PMF CDF

---

Exactly `k` successes At most `k` successes
Calculates one probability Adds multiple probabilities
Uses one success count Uses counts from `0` through `k`

---
## 4. Python implementation

Python's standard-library `math` module provides `math.comb(n, k)`.

It calculates the number of combinations: the number of ways to choose
`k` items from `n` items.

Example:

```
import math

math.comb(5, 2)
# 10
```

We can use this function instead of implementing factorial calculations
ourselves.
### Complete solution

```
import math

def binomial_pmf_cdf(n: int, p: float, k: int) -&gt; dict:
    """
    Returns a dictionary with pmf and cdf.
    """

    # PMF: probability of exactly k successes
    pmf = (
        math.comb(n, k)
        * (p ** k)
        * ((1 - p) ** (n - k))
    )

    # CDF: probability of at most k successes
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
```

---
## 5. Understand the code step by step
### Step 1: Import the math module

```
import math
```

We need `math.comb()` to calculate combinations.
### Step 2: Calculate PMF

```
pmf = (
    math.comb(n, k)
    * (p ** k)
    * ((1 - p) ** (n - k))
)
```

This directly implements the PMF formula:

\[ P(X = k) = \binom{n}{k}p^k(1-p)^{n-k} \]

It calculates the probability of exactly `k` successes.
### Step 3: Initialize CDF

```
cdf = 0.0
```

We start at zero because we will add the probabilities of different
success counts.

Using `0.0` also makes it clear that the result is a floating-point
value.
### Step 4: Loop from zero through k

```
for i in range(k + 1):
```

Why `k + 1`?

Python's `range()` excludes its ending value.

For example:

```
range(3)
```

Produces:

```
0, 1, 2
```

Therefore, `range(k + 1)` includes all success counts from `0` through
`k`.
### Step 5: Calculate each probability

```
probability = (
    math.comb(n, i)
    * (p ** i)
    * ((1 - p) ** (n - i))
)
```

This calculates the probability of exactly `i` successes.

We use `i` instead of `k` because the loop calculates several
probabilities.
### Step 6: Add each probability

```
cdf += probability
```

Each iteration adds the newly calculated probability to the cumulative
total.
### Step 7: Return the result

```
return {
    "pmf": float(pmf),
    "cdf": float(cdf)
}
```

The function returns exactly two dictionary keys:

- `pmf`
- `cdf`

Both values are Python floats.

---
## 6. Dry run

Input:

```
n = 5
p = 0.5
k = 2
```
### PMF

```
pmf = math.comb(5, 2) * (0.5 ** 2) * (0.5 ** 3)

# 0.3125
```
### CDF

Initially:

```
cdf = 0.0
```

The loop executes for `i = 0`, `i = 1`, and `i = 2`.

```
`i` Meaning                 Probability   Cumulative value

```

---

```
  0 Exactly 0 successes         0.03125            0.03125
  1 Exactly 1 success           0.15625            0.18750
  2 Exactly 2 successes         0.31250            0.50000
```

Final output:

```
{
    "pmf": 0.3125,
    "cdf": 0.5
}
```

---
## 7. Edge cases to understand

Condition Expected behavior

---

`k = 0` PMF and CDF both equal the probability of zero successes
`k = n` CDF equals `1.0`
`p = 0` Zero successes are certain
`p = 1` Exactly `n` successes are certain
`k = n` and `p = 1` PMF = `1.0`, CDF = `1.0`
### Why is CDF equal to 1 when ,`k = n`,?

If we allow at most `n` successes in `n` trials, every possible outcome
is included.

The number of successes can only be between zero and `n`.

Therefore, the cumulative probability is:

\[ P(X \leq n) = 1 \]

The total probability of all possible outcomes must equal 1.

---
## 8. Time and space complexity

Let `n` be the number of trials and `k` the required number of
successes.

- PMF performs one combination calculation.
- CDF performs `k + 1` combination calculations.

The CDF loop executes `k + 1` times.

**Loop complexity:** `O(k + 1)` combination calculations.

**Auxiliary space complexity:** `O(1)` variables, excluding the internal
space used by Python's integer arithmetic.

---
## 9. Interview takeaways

Remember these points:

1. A Bernoulli trial has two outcomes: success or failure.
2. A binomial distribution models the number of successes across
independent trials.
3. PMF means exactly `k` successes.
4. CDF means at most `k` successes.
5. `math.comb(n, k)` calculates combinations.
6. `range(k + 1)` ensures that the CDF includes `k`.
7. The CDF is the sum of the PMF values from zero through `k`.
8. The Python standard library is sufficient; NumPy is not required.
### The most important distinction

**PMF:**

\[ P(X=k) \]

Exactly `k` successes.

**CDF:**

\[ P(X\leq k) \]

Zero through `k` successes.

If you remember this distinction and understand why the CDF uses a loop,
you understand the core logic of this problem.