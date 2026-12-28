This problem is interesting because it combines two concepts: **PMF (Probability Mass Function)** and **CDF (Cumulative Distribution Function)**.

The important part is that the question specifically asks us to use a **recurrence relationship**, instead of calculating factorials repeatedly.

Let's understand it step by step.
## **1. What is a Poisson distribution?**

A Poisson distribution calculates the probability of a particular number of events occurring within a fixed interval of time, distance, area, etc.

For example:

Imagine a server receives an average of 3 requests per minute.

- What is the probability of receiving exactly 2 requests?
- What is the probability of receiving at most 2 requests?

These are the two questions we solve using PMF and CDF.

Here:

- \(\lambda\) (lam) = average number of events.
- \(k\) = number of events we are interested in.
- \(X\) = random variable representing the number of events.
## **2. PMF – Probability Mass Function**

PMF calculates the probability of getting **exactly k events**.

The formula is:

\[ P(X=k)=\frac{e^{-\lambda}\lambda^k}{k!} \]

Let's understand each component.

Component

Meaning

\(e\)

Euler's number (approximately 2.71828)

\(\lambda\)

Average event rate

\(k\)

Exact number of events

\(k!\)

Factorial of k

\(e^{-\lambda}\)

Exponential term
### **Example: lam = 3, k = 2**

We want the probability of exactly 2 events when the average event rate is 3.

Substitute the values:

\[ P(X=2)=\frac{e^{-3}\times3^2}{2!} \]

Calculate:

\[ =\frac{0.049787\times9}{2} \]

\[ =0.224042 \]

PMF = 0.224042

This means there is approximately a 22.4% probability of exactly 2 events.
## **3. CDF – Cumulative Distribution Function**

CDF calculates the probability of getting **at most k events**.

In simple terms, it adds the probabilities of all event counts from zero through k.

The formula is:

\[ P(X\leq k)=\sum_{i=0}^{k} \frac{e^{-\lambda}\lambda^i}{i!} \]

For example, if `k = 2`, we need to add:

\[ P(X\leq2)=P(X=0)+P(X=1)+P(X=2) \]

Let's calculate each one.

For \(\lambda=3\):

**Probability of zero events:**

\[ P(X=0)=e^{-3}=0.049787 \]

**Probability of one event:**

\[ P(X=1)=e^{-3}\times3=0.149361 \]

**Probability of two events:**

\[ P(X=2)=\frac{e^{-3}\times3^2}{2}=0.224042 \]

Now add them:

\[ CDF=0.049787+0.149361+0.224042 \]

\[ CDF=0.423190 \]

CDF = 0.423190

The CDF is cumulative: it includes the probability of zero events, one event, and two events.
## **4. The important concept: Recurrence relationship**

This is the main requirement in your coding problem.

Instead of calculating the PMF formula from scratch for every value of `i`, we can calculate the next probability using the previous probability.

Let's derive it.

We know:

\[ P(X=i)=\frac{e^{-\lambda}\lambda^i}{i!} \]

The next probability is:

\[ P(X=i+1)=\frac{e^{-\lambda}\lambda^{i+1}}{(i+1)!} \]

Divide the next probability by the current probability:

\[ \frac{P(X=i+1)}{P(X=i)} =\frac{\lambda}{i+1} \]

Therefore:

\[ \boxed{P(X=i+1)=P(X=i)\times\frac{\lambda}{i+1}} \]

This is called the **recurrence relationship**.
### **Why is this useful?**

We only need to calculate the probability of zero events initially.

\[ P(X=0)=e^{-\lambda} \]

Then calculate every subsequent probability using the previous one.

For \(\lambda=3\):

Event count

Calculation

Probability

0

\(e^{-3}\)

0.049787

1

\(0.049787\times3/1\)

0.149361

2

\(0.149361\times3/2\)

0.224042

Notice that we never needed to calculate factorials!
## **5. Python implementation**

Complete solution

```
import math

def poisson_pmf_cdf(lam: float, k: int) -&gt; dict:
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
```
## **6. Dry run**

Input:

```
lam = 3.0
k = 2
```

**Step 1: Initialize probability**

```
probability = math.exp(-3.0)
cdf = probability
```

Both become approximately:

```
0.049787
```

**Step 2: First iteration (i = 1)**

```
probability = probability * lam / i
```

Substitute:

\[ 0.049787\times\frac{3}{1}=0.149361 \]

Add to CDF:

\[ CDF=0.049787+0.149361=0.199148 \]

**Step 3: Second iteration (i = 2)**

\[ 0.149361\times\frac{3}{2}=0.224042 \]

Add to CDF:

\[ CDF=0.199148+0.224042 \]

\[ CDF=0.423190 \]

Final output:

```
{
    "pmf": 0.22404180765538775,
    "cdf": 0.42319008112684364
}
```
## **7. Understanding the Python functions**

Function

Purpose

`math.exp(-lam)`

Calculates \(e^{-\lambda}\)

`range(1, k + 1)`

Iterates from 1 through k

`probability * lam / i`

Calculates the next probability

`cdf += probability`

Adds probability to cumulative total

`float()`

Ensures Python float output

**One important detail:** We start the loop at `1`, not `0`, because the probability of zero events has already been calculated.

Also, when `k = 0`, the loop doesn't execute. Therefore, PMF and CDF both remain equal to \(e^{-\lambda}\), which is exactly what we want.
## **8. Time and space complexity**

- **Time complexity:** \(O(k)\), because we iterate through the event counts up to k.
- **Space complexity:** \(O(1)\), because we only maintain a few variables.



**Interview takeaway:** Remember this sequence:

1. Start with `P(X=0) = math.exp(-lam)`.
2. Use recurrence to calculate the next probability.
3. Keep adding each probability to CDF.
4. The final probability is PMF, and the accumulated sum is CDF.