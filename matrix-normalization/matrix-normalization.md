## What normalization preserves

Imagine a row containing two signed measurements, $[-3,4]$. Dividing both entries by the same positive number changes the scale while preserving their signs and their relative sizes. A **norm** determines which measure of size becomes one.

## Three ways to measure size

For that same row, each norm gives a different divisor.

* **L1** measures total absolute magnitude. The divisor is $3+4=7$, so the result is $[-3/7,4/7]$. The absolute values sum to one. The signed values need not.
* **L2** measures Euclidean length. The divisor is $\sqrt{9+16}=5$, so the result is $[-0.6,0.8]$. This vector has length one.
* **Maximum norm** measures the largest absolute entry. The divisor is 4, so the result is $[-0.75,1]$. A large negative value can determine this norm just as a positive one can.

## Which entries share a divisor?

Consider a matrix with two rows.

$$
A = \begin{bmatrix}
-3 & 4 \\
0 & 2
\end{bmatrix}
$$

For the L1 norm, the choice of axis changes what is being compared.

* **Row normalization** (axis 1) gives divisors 7 and 2. Each row sets its own scale.
* **Column normalization** (axis 0) gives divisors 3 and 6. Each feature is scaled across the observations.
* **Whole-matrix normalization** (axis None) gives a single divisor of 9. All four entries retain their relative magnitudes.

The shape stays the same in all three cases. Whole-matrix norms in this exercise treat all entries as one vector.

## When the norm is zero

A slice of all zeros has no direction and cannot be scaled to unit length. It stays zero. Other slices with nonzero norms still receive their own normalization. A row such as $[-2,2]$ has a signed sum of zero, but its L1 norm is 4 and it can be normalized normally.