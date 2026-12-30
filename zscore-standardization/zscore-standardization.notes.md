## **1. NumPy implementation**

```
import numpy as np

def zscore_standardize(X: list, axis: int = 0, eps: float = 1e-12) -&gt; np.ndarray:
    """
    Returns population Z-scores as a NumPy array matching the shape of X.
    """
    X = np.asarray(X, dtype=float)

    mean = np.mean(X, axis=axis, keepdims=True)
    std = np.std(X, axis=axis, keepdims=True)

    std = np.where(std &lt;= eps, 1, std)

    z = (X - mean) / std

    return z
```
## **2. Understand the problem**

Z-score standardization converts numerical values into a common scale.

The objective is:

- Mean becomes 0.
- Population standard deviation becomes 1.
- Values are represented by how far they are from their mean.

\(z = \frac{x - \mu}{\sigma}\)

\(z=\frac{(\text{4})-(\text{1.5})}{\text{1.8}}=\text{1.389}\)

\(\Phi(z)\approx \text{91.8\%}\)

\(x\)

\(\mu\)

\(\sigma\)

μxΦ(z)

Give feedback

The formula is:

\[ z = \frac{x-\mu}{\sigma} \]

Where:

Symbol

Meaning

\(x\)

Original value

\(\mu\)

Mean

\(\sigma\)

Population standard deviation

\(z\)

Standardized value
## **3. Understand axis**

This is the most important part of the problem.

Consider:

```
X = np.array([
    [1, 2],
    [3, 6],
    [5, 10]
])
```

**axis = 0 → Column-wise standardization**

We calculate the mean and standard deviation separately for each column.

**Column 1:** [1, 3, 5]

Mean = 3

**Column 2:** [2, 6, 10]

Mean = 6

The calculations happen vertically:

\[ \mu = [3,6] \]

\[ \sigma = [1.633,3.266] \]

Result:

```
[[-1.224745, -1.224745],
 [ 0.000000,  0.000000],
 [ 1.224745,  1.224745]]
```

**axis = 1 → Row-wise standardization**

Now we calculate the mean and standard deviation separately for each row.

- Row 1: [1, 2]
- Row 2: [3, 6]
- Row 3: [5, 10]

Each row gets its own mean and standard deviation.
## **4. Understand the code line by line**

**Step 1: Convert input into a NumPy array**

```
X = np.asarray(X, dtype=float)
```

Why?

The input is a Python list. NumPy functions make calculating means, standard deviations and broadcasting easier.

We use `dtype=float` because standardized values can contain decimals.

**Step 2: Calculate mean**

```
mean = np.mean(X, axis=axis, keepdims=True)
```

Here:

- `axis=0`: Calculate column means.
- `axis=1`: Calculate row means.
- `keepdims=True`: Preserve dimensions for broadcasting.

For example:

```
np.mean(X, axis=0)
# [3, 6]
```

But:

```
np.mean(X, axis=0, keepdims=True)
# [[3, 6]]
```

Why preserve dimensions?

Because we want NumPy to subtract the corresponding column mean from every element in that column.

**Step 3: Calculate population standard deviation**

```
std = np.std(X, axis=axis, keepdims=True)
```

Important: NumPy's default `np.std()` uses population standard deviation (`ddof=0`).

Population standard deviation divides by \(N\), not \(N-1\).

**Step 4: Handle zero standard deviation**

```
std = np.where(std &lt;= eps, 1, std)
```

Why do we need this?

Imagine:

```
X = [[5, 10],
     [5, 20],
     [5, 30]]
```

The first column contains only 5.

Its standard deviation is zero.

Dividing by zero creates invalid numerical results.

Instead, we replace standard deviations at most `eps` with 1.

Since:

\[ \frac{x-\mu}{1} = 0 \]

All values in that constant slice become zero.

**Step 5: Calculate Z-scores**

```
z = (X - mean) / std
```

Subtract the corresponding mean and divide by the corresponding standard deviation.

NumPy broadcasting automatically handles the dimensions.

**Step 6: Return the result**

```
return z
```

The result is a NumPy floating-point array.
## 

**Interview takeaway:** Remember these three things:

1. `axis=0` → Column-wise.
2. `axis=1` → Row-wise.
3. `keepdims=True` → Makes broadcasting work correctly.

One small improvement to remember: using `np.where` to replace small standard deviations avoids division by zero while preserving the original array shape.