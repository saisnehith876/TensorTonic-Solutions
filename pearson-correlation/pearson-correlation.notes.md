# **Compute Pearson Correlation Matrix — Explained Simply**

Pearson correlation measures the **strength and direction of the linear relationship between two features**.

In simple terms, it tells us whether two variables move together, move in opposite directions, or have little linear relationship.

This problem is closely related to the covariance matrix problem we just covered.

The main difference is:

- Covariance measures how two features vary together.
- Correlation normalizes covariance so that the result always falls between -1 and +1 (when both features have nonzero variance).
## **1. Understand Pearson correlation**

Pearson correlation has three important interpretations:
# **+1**

**Perfect positive correlation**

Both features increase or decrease together.
# **0**

**No linear correlation**

There is no linear relationship.
# **-1**

**Perfect negative correlation**

One feature increases while the other decreases.

Drag points

2468102468\(X\)\(Y\)

Linear correlation is positive (r = 0.98).

NegativeNear zeroPositive

Give feedback

Remember: correlation measures linear relationships, not causation.
## **2. Understand the formula**

The problem provides:

\[ R_{ij}=\frac{\Sigma_{ij}}{\sigma_i\sigma_j} \]

Let's break it down.

Symbol

Meaning

\(R_{ij}\)

Correlation between features i and j

\(\Sigma_{ij}\)

Covariance between features i and j

\(\sigma_i\)

Standard deviation of feature i

\(\sigma_j\)

Standard deviation of feature j

In simple terms:

**Correlation = Covariance / (Standard deviation of feature 1 × Standard deviation of feature 2)**

Why do we divide by standard deviations?

Because covariance depends on the scales of the features. Dividing by their standard deviations removes those scales and produces a standardized value between -1 and +1.
## **3. Step 1: Convert input into a NumPy array**

Consider:

```
X = [
    [1, 2],
    [2, 3],
    [3, 5]
]
```

Convert it:

```
X = np.asarray(X, dtype=float)
```

Shape:

```
(3, 2)
```

We have 3 samples and 2 features.
## **4. Step 2: Center the data**

Calculate the mean of each column.

First feature:

\[ \mu_1=\frac{1+2+3}{3}=2 \]

Second feature:

\[ \mu_2=\frac{2+3+5}{3}=\frac{10}{3} \]

Mean vector:

```
[2, 3.3333]
```

Subtract the mean:

\[ X_c=X-\mu \]

Result:

```
[[-1, -1.3333],
 [ 0, -0.3333],
 [ 1,  1.6667]]
```

NumPy:

```
mean = np.mean(X, axis=0)

X_centered = X - mean
```
## **5. Step 3: Calculate the sample covariance matrix**

We already covered this in the previous problem.

The formula:

\[ \Sigma=\frac{X_c^T X_c}{N-1} \]

Here:

\[ N=3 \]

NumPy:

```
n = X.shape[0]

cov = (X_centered.T @ X_centered) / (n - 1)
```

For this example, the covariance matrix is approximately:

\[ \Sigma = \begin{bmatrix} 1 &amp; 1.5\\ 1.5 &amp; 2.3333 \end{bmatrix} \]

What does this tell us?

- Feature 1 variance = 1.
- Feature 2 variance = 2.3333.
- Covariance between features = 1.5.
## **6. Step 4: Calculate standard deviation of each feature**

Standard deviation is the square root of variance.

Remember: The diagonal elements of the covariance matrix represent individual feature variances.

Our covariance matrix:

\[ \Sigma = \begin{bmatrix} 1 &amp; 1.5\\ 1.5 &amp; 2.3333 \end{bmatrix} \]

Take the square root of the diagonal elements.

\[ \sigma_1=\sqrt{1}=1 \]

\[ \sigma_2=\sqrt{2.3333}\approx1.5275 \]

In NumPy:

```
std = np.sqrt(np.diag(cov))
```

Let's understand these functions:

- `np.diag(cov)` extracts the diagonal values.
- `np.sqrt()` calculates their square roots.

Output:

```
[1.0, 1.5275]
```
## **7. Step 5: Calculate the outer product**

This is an important NumPy operation.

Our standard deviations are:

```
std = [1.0, 1.5275]
```

We need to calculate:

\[ \sigma_i\sigma_j \]

For every pair of features.

This is called the **outer product**.

\[ \sigma\sigma^T = \begin{bmatrix} 1\\ 1.5275 \end{bmatrix} \begin{bmatrix} 1 &amp; 1.5275 \end{bmatrix} \]

Result:

\[ \begin{bmatrix} 1 &amp; 1.5275\\ 1.5275 &amp; 2.3333 \end{bmatrix} \]

NumPy:

```
denominator = np.outer(std, std)
```

Output:

```
[[1.0000, 1.5275],
 [1.5275, 2.3333]]
```

**Why do we use **`np.outer()`**?**

Because we need the product of every standard deviation with every other standard deviation.

For two features:

- Feature 1 × Feature 1
- Feature 1 × Feature 2
- Feature 2 × Feature 1
- Feature 2 × Feature 2
## **8. Step 6: Calculate the correlation matrix**

Now we have everything.

Covariance matrix:

\[ \Sigma = \begin{bmatrix} 1 &amp; 1.5\\ 1.5 &amp; 2.3333 \end{bmatrix} \]

Outer product:

\[ D = \begin{bmatrix} 1 &amp; 1.5275\\ 1.5275 &amp; 2.3333 \end{bmatrix} \]

Divide element by element:

\[ R=\frac{\Sigma}{D} \]

Result:

\[ R = \begin{bmatrix} 1 &amp; 0.981981\\ 0.981981 &amp; 1 \end{bmatrix} \]

In NumPy:

```
correlation = cov / denominator
```

Notice that:

- Diagonal values are 1.
- Off-diagonal values are approximately 0.982.
- Both features have a strong positive linear relationship.
## **9. Important: Handle zero variance**

Consider:

```
X = [
    [1, 5],
    [2, 5],
    [3, 5]
]
```

The second feature never changes.

Its variance is zero.

Therefore:

\[ \sigma_2=0 \]

When calculating correlation involving feature 2, we get division by zero.

The problem specifically requires `NaN` for every correlation involving a zero-variance feature, including its diagonal.

Expected output:

```
[[1.0, NaN],
 [NaN, NaN]]
```

We can handle this using:

```
denominator = np.outer(std, std)

correlation = np.full(cov.shape, np.nan)

np.divide(
    cov,
    denominator,
    out=correlation,
    where=denominator != 0
)
```

Let's understand this:

`np.full()`

```
correlation = np.full(cov.shape, np.nan)
```

Creates a matrix filled with NaN values.

`np.divide()`

```
np.divide(cov, denominator, out=correlation, where=denominator != 0)
```

- Divides covariance by the standard deviation products.
- Stores the result in `correlation`.
- Performs division only where the denominator is nonzero.
- Leaves the other positions as NaN.

This is safer than directly dividing the matrices because we explicitly handle zero denominators.
## **10. Complete Python implementation**

```

import numpy as np

def pearson_correlation(X: list) -&gt; np.ndarray:
    """
    Returns the Pearson correlation matrix as a NumPy array.
    """

    # Step 1: Convert input to NumPy array
    X = np.asarray(X, dtype=float)

    # Step 2: Center the data
    mean = np.mean(X, axis=0)
    X_centered = X - mean

    # Step 3: Calculate sample covariance matrix
    n = X.shape[0]
    cov = (X_centered.T @ X_centered) / (n - 1)

    # Step 4: Calculate standard deviation of each feature
    std = np.sqrt(np.diag(cov))

    # Step 5: Calculate outer product of standard deviations
    denominator = np.outer(std, std)

    # Step 6: Initialize correlation matrix with NaN
    correlation = np.full(cov.shape, np.nan)

    # Step 7: Calculate correlation where denominator is nonzero
    np.divide(
        cov,
        denominator,
        out=correlation,
        where=denominator != 0
    )

    return correlation

```
## **11. Dry run: Follow the complete execution**

Input:

```
X = [
    [1, 2],
    [2, 3],
    [3, 5]
]
```

Step

Operation

Result

1

Calculate mean

`[2, 3.3333]`

2

Center data

Subtract column means

3

Covariance

`[[1, 1.5], [1.5, 2.3333]]`

4

Standard deviation

`[1, 1.5275]`

5

Outer product

`[[1, 1.5275], [1.5275, 2.3333]]`

6

Divide covariance

Correlation matrix

Expected output

```
[
    [1.0,      0.981981],
    [0.981981, 1.0]
]
```
## **12. Important interview questions**

**Q1. What is the difference between covariance and correlation?**

Covariance tells us whether two features vary together. Its value is not restricted to a fixed range.

Correlation standardizes covariance and always falls between -1 and +1 when both features have nonzero variance.

**Q2. Why is the diagonal of a correlation matrix normally 1?**

A feature is perfectly correlated with itself.

\[ Corr(X,X)=1 \]

However, if its variance is zero, the problem requires NaN instead.

**Q3. Why do we use **`np.outer(std, std)`**?**

To calculate every possible pairwise product of feature standard deviations.

**Q4. Why do we use sample covariance divided by N - 1?**

Because we are estimating covariance from a sample rather than calculating population covariance.

**Q5. What does a correlation of -0.95 mean?**

A strong negative linear relationship. When one feature increases, the other tends to decrease.

**Q6. Can correlation be zero even if two variables have a relationship?**

Yes. Pearson correlation measures linear relationships. A nonlinear relationship can exist even when Pearson correlation is zero.

**Q7. Why do we use **`np.divide()`** instead of normal division?**

To control where division happens and preserve NaN values wherever the denominator is zero.
## 
,**Final revision: Connect the three problems**

You've now covered three closely related linear algebra problems.

Problem

Main operation

What it calculates

Covariance Matrix

\(X_c^TX_c/(N-1)\)

How features vary together

PCA Projection

\(X_cW\)

Projects data onto principal components

Pearson Correlation

\(\Sigma_{ij}/(\sigma_i\sigma_j)\)

Standardized relationship between features

**Remember this connection:**

1. Covariance tells you how features move together.
2. PCA uses covariance to discover directions of maximum variance.
3. Pearson correlation standardizes covariance to make relationships comparable across different feature scales.

These three concepts are frequently connected in machine learning, statistics, and data processing interviews.