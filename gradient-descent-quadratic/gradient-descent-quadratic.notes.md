## Gradient Descent on a 1D Quadratic
### Step 0: Understand the problem

We have a bowl-shaped function (when `a &gt; 0`):

```
f(x) = a·x² + b·x + c
```

We want to find the bottom of the bowl, but **we pretend we don't know where it is**. All we can do is stand at some `x`, feel the slope under our feet, and take a small step downhill.

```
 f(x)
  |\                 /
  | \               /
  |  \             /
  |   \___     ___/
  |       \___/   ← minimum (we want to get here)
  └────────────────── x
```

- **Slope &gt; 0** (going up to the right) → move **left**.
- **Slope &lt; 0** (going down to the right) → move **right**.

So we always move **opposite to the slope**. That's why the update has a minus sign.

---
### Step 1: Derive the gradient (this is part of the task)

The gradient in 1D is just the **derivative**: the slope of the curve at a point.

Using the power rule (`d/dx of xⁿ = n·xⁿ⁻¹`):

```
f(x)  = a·x²  +  b·x  +  c
f'(x) = 2a·x  +  b   +  0
```

- `a·x²` → `2a·x`
- `b·x` → `b`
- `c` (a constant) → `0`

So:

```
gradient = 2·a·x + b
```

**Sanity check with Example 1** (`a=1, b=-4, x=0`): gradient = `2·1·0 + (-4) = -4`. Negative slope → move right. And the minimum is at `x = 2`, which is to the right ✅.

---
### Step 2: The update rule

```
x ← x − lr · gradient
```

- `lr` (learning rate) = how big each step is.
- Too small → slow. Too big → you overshoot and may bounce away.

We repeat this **exactly **`steps`** times**.

---
### Step 3: Brute force vs optimal

For this problem there's no meaningful "brute force vs optimal" split in the usual sense. The loop **is** the required solution. But two things are worth knowing:

**What we must NOT do (closed form):** The true minimum is where the gradient is zero: `x* = -b / (2a)`. The problem explicitly says not to return this. We must run the updates.

**The solution:**

python

```python
def gradient_descent_quadratic(a: float, b: float, c: float, x0: float, lr: float, steps: int) -&gt; float:
    x = float(x0)
    for _ in range(steps):
        grad = 2 * a * x + b      # derivative at the current x
        x = x - lr * grad         # step downhill
    return float(x)
```

- **Time:** O(steps). Each iteration is a few arithmetic operations.
- **Space:** O(1).

Notes:

- `c` is never used, because a constant shifts the curve up/down but doesn't change its slope.
- The gradient is recomputed from the **current** `x` every iteration (a requirement).

---
### Step 4: Dry run

**Example 1:** `a=1, b=-4, c=3, x0=0, lr=0.1, steps=50`

Gradient is `2x - 4`. Update: `x ← x - 0.1·(2x - 4)`.

stepx (before)grad = 2x − 4x (after) = x − 0.1·grad10.0000−4.00000.400020.4000−3.20000.720030.7200−2.56000.976040.9760−2.04801.1808............50≈1.99997≈−0.00006≈1.999971

Notice how the steps **shrink** as we approach the bottom. The slope gets flatter, so `lr · grad` gets smaller. That's why we approach `2` but never jump straight to it. Final: **≈ 1.999971** ✅

**Example 2:** `a=2, b=8, x0=10, lr=0.05, steps=200`

Gradient is `4x + 8`, minimum at `x = -8/4 = -2`.

```
x ← x − 0.05·(4x + 8)
  = x − 0.2x − 0.4
  = 0.8x − 0.4
```

Starting at 10: `7.6 → 5.68 → 4.14 → ...` shrinking toward `-2`. After 200 steps the leftover error is `12 · 0.8²⁰⁰`, which is about `10⁻²⁰`, so the result is `-2.0` to float precision ✅

---
### A neat insight (why it converges)

For this quadratic, the update simplifies to:

```
x_new − x* = (1 − 2·a·lr) · (x_old − x*)
```

So the distance to the minimum gets multiplied by `(1 − 2·a·lr)` each step:

- If `|1 − 2·a·lr| &lt; 1` → distance shrinks → **converges**.
- Example 1: `1 − 2·1·0.1 = 0.8` → shrinks by 20% each step.
- If `lr` is too big, e.g. `lr = 1.2` with `a = 1`: factor = `1 − 2.4 = −1.4`, so `|−1.4| &gt; 1` and **it diverges**, bouncing farther each time.

That's exactly what the "lr 0.3 / steep" demo in the problem is showing.

---
### Quick recap

1. **Gradient** of `ax² + bx + c` is `2ax + b`.
2. **Update:** `x = x - lr * (2*a*x + b)`, repeated exactly `steps` times.
3. **Don't** return `-b/(2a)` directly; the problem forbids it.
4. **Return** a Python `float`.
5. **Gotcha:** `c` doesn't matter for the gradient
