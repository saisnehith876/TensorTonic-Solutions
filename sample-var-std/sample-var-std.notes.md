For this problem, NumPy provides a built-in function called `np.var()` that calculates variance. However, we need to use `ddof=1` for unbiased sample variance (Bessel's correction).
## **1. Optimal solution using NumPy**

```

import numpy as np

def sample_var_std(x: list) -&gt; dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """

    arr = np.asarray(x, dtype=float)

    variance = np.var(arr, ddof=1)
    standard_deviation = np.sqrt(variance)

    return {
        "variance": float(variance),
        "standard_deviation": float(standard_deviation)
    }

```
## **2. Understanding ddof=1**

This is the most important concept in this problem.

By default:

```
np.var(arr)
```

NumPy calculates population variance, dividing by `n`.

But the question asks for **sample variance**, which divides by `n-1`.

That's why we use:

```
np.var(arr, ddof=1)
```

Parameter

Divisor

`ddof=0`

n (population variance)

`ddof=1`

n - 1 (sample variance)
## **3. Example walkthrough**

Input:

```
x = [1, 2, 3]
```

\(s^2\)

\(s^2=\frac{\sum(x_i-\bar{x})^2}{6}=\text{1.934}\)

\(\sigma\)

\(n\)

xbar=-0.01s^2 ~ 1.934

Give feedback

**Step 1: Calculate mean**

\[ \bar{x} = \frac{1+2+3}{3}=2 \]

**Step 2: Calculate squared deviations**

Value

Deviation

Squared deviation

1

-1

1

2

0

0

3

1

1

Sum = 2

**Step 3: Calculate sample variance**

\[ s^2 = \frac{2}{3-1}=1 \]

**Step 4: Calculate standard deviation**

\[ s = \sqrt{1}=1 \]

Output:

```
{
    "variance": 1.0,
    "standard_deviation": 1.0
}
```
## **4. NumPy functions to remember**

Function

Purpose

`np.asarray()`

Convert list into array

`np.mean()`

Calculate mean

`np.var()`

Calculate variance

`np.std()`

Calculate standard deviation

`np.sqrt()`

Calculate square root

**Another shortcut:** You can calculate both values directly:

```
variance = np.var(arr, ddof=1)
standard_deviation = np.std(arr, ddof=1)
```

Both use the same Bessel's correction.

**Interview takeaway:** Whenever you see _unbiased sample variance_, remember `ddof=1`. This is the key to solving this problem correctly.

------------------------------------------------------------------------------------------
`ddof=1` tells NumPy to use **N - 1 instead of N** when calculating variance.

Here, `ddof` means **Delta Degrees of Freedom**.

Let's understand why we use it.
### **1. Population variance vs. sample variance**

There are two ways to calculate variance:

**Population variance:**

\[ \sigma^2 = \frac{\sum (x_i-\mu)^2}{N} \]

We divide by `N` because we have the entire population.

**Sample variance:**

\[ s^2 = \frac{\sum (x_i-\bar{x})^2}{N-1} \]

We divide by `N-1` because we are calculating variance from a sample and estimating the population variance.
### **2. Example**

Suppose we have:

```
x = [1, 2, 3]
```

Mean:

\[ \bar{x} = \frac{1+2+3}{3}=2 \]

Squared differences:

\[ (1-2)^2+(2-2)^2+(3-2)^2 \]

\[ =1+0+1=2 \]

Now compare:

Calculation

Formula

Result

Population variance

2 / 3

0.667

Sample variance

2 / (3-1)

1.0
### **3. How NumPy handles it**

```
import numpy as np

x = [1, 2, 3]

print(np.var(x))           # 0.6667
print(np.var(x, ddof=1))   # 1.0
```

NumPy uses this formula internally:

\[ \text{Variance} = \frac{\sum(x_i-\bar{x})^2}{N-\text{ddof}} \]

- `ddof=0` → divide by N.
- `ddof=1` → divide by N-1.
### **4. Why N-1?**

When we use a sample mean to calculate deviations, the deviations are constrained: their sum must be zero. This means only N-1 deviations can vary independently.

Dividing by N-1 corrects the tendency of sample variance to underestimate the true population variance, making it an unbiased estimator (under the usual independent, identically distributed sampling assumptions).

**Interview takeaway:** Use `ddof=0` for population variance and `ddof=1` for unbiased sample variance.