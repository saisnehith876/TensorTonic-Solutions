# **Matrix Normalization — Explained Simply**

Matrix normalization means **scaling values in a matrix based on a selected norm so that each selected group has a norm of 1.**

In this problem, we have three types of normalization:

1. L1 normalization
2. L2 normalization
3. Maximum (L-infinity) normalization

We can also decide whether to normalize:

- Each column (`axis=0`)
- Each row (`axis=1`)
- The entire matrix (`axis=None`)

Let's understand each part with examples.
## **1. First, understand what normalization does**

Consider this matrix:

```
matrix = [
    [3, 4],
    [1, 0]
]
```

Suppose we want L2 normalization across rows.

The first row is:

```
[3, 4]
```

Its L2 norm is:

\[ \sqrt{3^2+4^2}=\sqrt{25}=5 \]

Divide every value in that row by 5:

```
[3/5, 4/5] = [0.6, 0.8]
```

Second row:

```
[1, 0]
```

Its L2 norm is:

\[ \sqrt{1^2+0^2}=1 \]

Divide by 1:

```
[1, 0]
```

Final result:

```
[
    [0.6, 0.8],
    [1.0, 0.0]
]
```

Notice that each row has an L2 norm of 1.

[Fast Inverse Square Root Breakdown](https://images.openai.com/static-rsc-4/ACFmy6Q3KETLAuWIinReBFHUHoxSEr3BGMDUZzwRo-9JX6AngQ7alzTo-jP5cMiNwW5zRUvNZuE_76LHitNoDC1pCXl1vOHo2f6aW_CUn5bUZUBYQs8c6xpsJGFT7RSoRCeh3WO5fd89mjFndMRUzN98NCNZDtzMPF6ZdOMXo58?purpose=inline)

[calculusgaming.com](http://calculusgaming.com)
## **2. Understand the three norm types**
### **A. L1 normalization**

L1 norm is the sum of the absolute values.

Formula:

\[ \|x\|_1=\sum_i |x_i| \]

Example:

```
x = [3, -4, 2]
```

Calculate:

\[ |3|+|-4|+|2| \]

\[ =3+4+2=9 \]

So the L1 normalized vector becomes:

```
[3/9, -4/9, 2/9]
```

Result:

```
[0.3333, -0.4444, 0.2222]
```

NumPy:

```
np.sum(np.abs(matrix), axis=axis)
```

**Remember:** L1 uses absolute values and addition.
### **B. L2 normalization**

L2 norm is the square root of the sum of squared values.

Formula:

\[ \|x\|_2=\sqrt{\sum_i x_i^2} \]

Example:

```
x = [3, 4]
```

Calculate:

\[ \sqrt{3^2+4^2} \]

\[ =\sqrt{9+16}=5 \]

Normalized vector:

```
[3/5, 4/5]
```

Result:

```
[0.6, 0.8]
```

NumPy:

```
np.sqrt(np.sum(matrix ** 2, axis=axis))
```

**Remember:** L2 squares the values, adds them, and takes the square root.
### **C. Maximum normalization (L-infinity)**

Maximum norm simply finds the largest absolute value.

Formula:

\[ \|x\|_\infty=\max_i |x_i| \]

Example:

```
x = [2, -8, 4]
```

Calculate:

\[ \max(2,8,4)=8 \]

Divide every value by 8:

```
[0.25, -1.0, 0.5]
```

NumPy:

```
np.max(np.abs(matrix), axis=axis)
```

**Remember:** Maximum norm finds the largest absolute value.
## **3. Understand the axis parameter**

This is probably the most important part of the implementation.

Consider:

```
matrix = [
    [1, 2],
    [3, 4]
]
```
### **A. axis = 0 → Normalize columns**

We calculate a separate norm for each column.

**Original matrix**

**1**
**3**

Column 1

**2**
**4**

Column 2

- Column 1: [1, 3]
- Column 2: [2, 4]

Using L1 normalization:

First column:

\[ |1|+|3|=4 \]

Second column:

\[ |2|+|4|=6 \]

Divide each column by its own norm:

\[ \begin{bmatrix} 1/4 &amp; 2/6\\ 3/4 &amp; 4/6 \end{bmatrix} \]

Output:

```
[[0.25, 0.333333],
 [0.75, 0.666667]]
```

NumPy:

```
norms = np.sum(np.abs(matrix), axis=0, keepdims=True)
```
### **B. axis = 1 → Normalize rows**

Now calculate a separate norm for each row.

First row:

```
[1, 2]
```

L1 norm:

\[ 1+2=3 \]

Second row:

```
[3, 4]
```

L1 norm:

\[ 3+4=7 \]

Divide each row by its corresponding norm:

```
[[1/3, 2/3],
 [3/7, 4/7]]
```

NumPy:

```
norms = np.sum(np.abs(matrix), axis=1, keepdims=True)
```
### **C. axis = None → Normalize the entire matrix**

Here, we don't normalize individual rows or columns.

We calculate one norm using every element in the matrix.

For L1:

\[ 1+2+3+4=10 \]

Divide every element by 10:

```
[[0.1, 0.2],
 [0.3, 0.4]]
```

NumPy:

```
norms = np.sum(np.abs(matrix), axis=None, keepdims=True)
```
### **Quick comparison**

Axis

What gets normalized?

Number of norms

`0`

Each column

D

`1`

Each row

N

`None`

Entire matrix

1
## **4. Important concept: Why do we use keepdims=True?**

This is particularly important for NumPy broadcasting.

Consider:

```
matrix = np.array([
    [1, 2],
    [3, 4]
])
```

If we calculate:

```
norms = np.sum(np.abs(matrix), axis=1)
```

Output:

```
[3, 7]
```

Shape:

```
(2,)
```

But our original matrix has shape:

```
(2, 2)
```

We want to divide each row by its corresponding norm.

Instead, use:

```
norms = np.sum(
    np.abs(matrix),
    axis=1,
    keepdims=True
)
```

Now the output is:

```
[[3],
 [7]]
```

Shape:

```
(2, 1)
```

NumPy broadcasting automatically divides:

```
[[1, 2],    [[3],    [[1/3, 2/3],
 [3, 4]]  /  [7]]  =  [3/7, 4/7]]
```

**What is broadcasting?**

Broadcasting allows NumPy to perform operations between arrays of compatible shapes without manually repeating values.

`keepdims=True` preserves the dimensions needed for this operation.

Interview tip

Whenever you normalize rows or columns, remember `keepdims=True`. It makes the division much easier.
## **5. Handle zero-norm slices**

Consider:

```
matrix = np.array([
    [0, 0],
    [3, 4]
])
```

If we normalize rows using L2:

First row:

\[ \sqrt{0^2+0^2}=0 \]

Second row:

\[ \sqrt{3^2+4^2}=5 \]

We cannot divide the first row by zero.

The problem specifically says that a zero-norm slice should remain zero.

One simple solution:

```
safe_norms = np.where(norms == 0, 1, norms)
```

What happens here?

- If norm = 0, replace it with 1.
- Otherwise, keep the original norm.

Then:

```
normalized = matrix / safe_norms
```

The zero row remains:

```
[0/1, 0/1] = [0, 0]
```

The second row becomes:

```
[3/5, 4/5] = [0.6, 0.8]
```

This avoids division by zero.
## **6. Complete Python implementation**

Now let's combine everything.

```

import numpy as np

def matrix_normalization(matrix: list, axis=None, norm_type: str = "l2") -&gt; np.ndarray:
    """
    Returns a NumPy array with the same shape as matrix.
    """

    # Convert input into NumPy array
    matrix = np.asarray(matrix, dtype=float)

    # Step 1: Calculate the selected norm
    if norm_type == "l1":
        norms = np.sum(np.abs(matrix), axis=axis, keepdims=True)

    elif norm_type == "l2":
        norms = np.sqrt(
            np.sum(matrix ** 2, axis=axis, keepdims=True)
        )

    elif norm_type == "max":
        norms = np.max(np.abs(matrix), axis=axis, keepdims=True)

    # Step 2: Handle zero-norm slices
    safe_norms = np.where(norms == 0, 1, norms)

    # Step 3: Normalize the matrix
    normalized = matrix / safe_norms

    return normalized

```
## **7. Dry run: Understand how the code works**

Let's take the first example:

```
matrix = [[3, 4], [1, 0]]

axis = 1
norm_type = "l2"
```

**Step 1: Convert to NumPy array**

```
[[3, 4],
 [1, 0]]
```

**Step 2: Calculate L2 norms**

```
np.sqrt(np.sum(matrix ** 2, axis=1, keepdims=True))
```

Calculation:

First row:

\[ \sqrt{3^2+4^2}=5 \]

Second row:

\[ \sqrt{1^2+0^2}=1 \]

Output:

```
[[5],
 [1]]
```

**Step 3: Handle zero norms**

```
safe_norms = np.where(norms == 0, 1, norms)
```

Output remains:

```
[[5],
 [1]]
```

**Step 4: Divide the matrix by the norms**

```
normalized = matrix / safe_norms
```

Output:

```
[[3/5, 4/5],
 [1/1, 0/1]]
```

Final answer:

```
[[0.6, 0.8],
 [1.0, 0.0]]
```
## **8. Important interview questions**

**Q1. What is the difference between L1 and L2 normalization?**

- L1: Sum of absolute values.
- L2: Square root of the sum of squared values.

**Q2. Why do we use absolute values in L1 and maximum normalization?**

Because negative values should contribute their magnitude, not reduce the norm.

**Q3. Why do we use **`keepdims=True`**?**

To preserve dimensions so that NumPy broadcasting works correctly during division.

**Q4. What happens if the norm is zero?**

We replace the zero denominator with 1, keeping the original zero slice unchanged.

**Q5. What is the difference between normalization and standardization?**

Normalization

Standardization

Scales values using a norm

Centers and scales using mean and standard deviation

Often produces unit norm

Often produces mean 0 and standard deviation 1

Useful for vector magnitudes

Useful for features with different scales

**Q6. Does L2 normalization always make values between 0 and 1?**

No. Negative values remain negative. However, the absolute value of each element cannot exceed 1.
## 
## **Final revision notes**

Keep these NumPy operations in mind:

Operation

NumPy

Absolute values

`np.abs(matrix)`

L1 norm

`np.sum(np.abs(matrix), axis=axis, keepdims=True)`

L2 norm

`np.sqrt(np.sum(matrix**2, axis=axis, keepdims=True))`

Maximum norm

`np.max(np.abs(matrix), axis=axis, keepdims=True)`

Handle zeros

`np.where(norms == 0, 1, norms)`

Normalize

`matrix / safe_norms`

**The main idea:** First calculate the norm of the selected group, then divide every element in that group by its norm.

Once you understand `axis`, `keepdims`, and broadcasting, this problem becomes much easier.