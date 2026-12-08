# Logistic Regression Training Loop - Notes

Binary logistic regression trained with full-batch gradient descent, NumPy only.

## Table of contents

1. [The idea in one picture](#the-idea-in-one-picture)
2. [Key terms](#key-terms)
3. [Sigmoid: turning a score into a chance](#sigmoid-turning-a-score-into-a-chance)
4. [Loss: measuring how wrong the machine is](#loss-measuring-how-wrong-the-machine-is)
5. [The gradient: which way to turn each dial](#the-gradient-which-way-to-turn-each-dial)
6. [Gradient descent: nudging the dials](#gradient-descent-nudging-the-dials)
7. [The code, line by line](#the-code-line-by-line)
8. [Dry run on the example](#dry-run-on-the-example)
9. [Interview points and gotchas](#interview-points-and-gotchas)

---

## The idea in one picture

Goal: from hours studied, predict the chance of passing. Four students: 0 and 1 hours failed, 2 and 3 hours passed.

| Hours studied (x) | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Passed? (y) | 0 | 0 | 1 | 1 |

The machine has two dials, `w` and `b`. It starts clueless (every chance is 0.5) and learns by repeating four steps:

```mermaid
flowchart LR
    S([start: w = 0, b = 0]) --> A
    A["1. Score<br/>logits = X @ w + b"] --> B["2. Squash<br/>preds = sigmoid(logits)"]
    B --> C["3. Check<br/>error = preds - y"]
    C --> D["4. Nudge<br/>w -= lr * grad_w<br/>b -= lr * grad_b"]
    D -->|repeat for steps rounds| A
    D --> E([end: return w, b])
```

In one line: guess, check how wrong, nudge the dials, repeat. Every section below explains one of these steps.

---

## Key terms

Every name in the code maps to one plain idea. Running example: 4 students, hours studied (X) and pass/fail (y).

| Term | Plain meaning | In the code |
| --- | --- | --- |
| X | The inputs, one row per sample, one column per feature. Hours studied: `[[0],[1],[2],[3]]` | `X`, shape (N, D) |
| y | The true answers, 0 = fail, 1 = pass | `y`, shape (N,) |
| N | Number of samples (students) | `N` |
| D | Number of features (just hours, so 1) | `D` |
| w (weight) | Dial 1: how much each feature matters | `w`, shape (D,) |
| b (bias) | Dial 2: the starting score when all inputs are 0 | `b`, a float |
| logits | Raw score = w x hours + b. Any real number | `logits = X @ w + b` |
| sigmoid | Squashes any score into a chance between 0 and 1 | `_sigmoid(...)` |
| preds | The machine's predicted chance of class 1 | `preds` |
| error | preds - y. Positive = guessed too high, negative = too low | `preds - y` |
| gradient | Which way, and how strongly, to turn a dial to reduce the error | `grad_w`, `grad_b` |
| lr (learning rate) | How big each nudge is | `lr` |
| steps | How many rounds of learning | `steps` |
| X.T | X transposed: rows become columns. Shape (D, N) | `X.T` |
| @ | Matrix multiply: multiply pairs, then add them up (dot product) | `@` |
| * | Element-by-element multiply, no adding | `*` |

Quick check on `@` vs `*`:

```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
a * b    # [4, 10, 18]  multiply each pair
a @ b    # 32           multiply each pair, then add: 4 + 10 + 18
```

---

## Sigmoid: turning a score into a chance

A linear score can be any number from -infinity to +infinity, but a probability must sit between 0 and 1. Sigmoid is the squasher that converts one into the other.

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

| Score z | -5 | -2 | 0 | 2 | 5 |
| --- | --- | --- | --- | --- | --- |
| sigmoid(z) | 0.007 | 0.12 | 0.50 | 0.88 | 0.99 |

Big positive score gives a value near 1, big negative gives near 0, and a score of exactly 0 gives 0.5.

**Why this formula.** Assume the log-odds are linear in the features: `log(p / (1 - p)) = z`. Solving for `p` gives exactly `1 / (1 + e^-z)`, so sigmoid is not arbitrary.

**Its derivative uses its own output.** This is what makes the gradient so clean later:

$$\sigma'(z) = \sigma(z)\,\big(1 - \sigma(z)\big)$$

At z = 0 the slope is 0.5 x 0.5 = 0.25, its maximum.

**The stable version in code.** Computing `e^(large positive number)` overflows to infinity, so the code uses two equivalent formulas and always picks the one with a safe exponent:

```python
def _sigmoid(z):
    return np.where(z >= 0,
                    1 / (1 + np.exp(-z)),         # safe when z >= 0
                    np.exp(z) / (1 + np.exp(z)))  # safe when z < 0
```

- `np.where(cond, A, B)` means: per element, use A where the condition is true, else B.
- The two branches are equal: multiply top and bottom of `1/(1+e^-z)` by `e^z` to get `e^z/(e^z+1)`.
- Caveat: `np.where` evaluates both branches, so a huge `|z|` can still print an overflow warning. The returned values are correct, because the bad branch is discarded.

---

## Loss: measuring how wrong the machine is

The loss is one number that says how bad the current predictions are. Training means pushing it down. Logistic regression uses binary cross-entropy (BCE):

$$L = -\frac{1}{N}\sum_{i=1}^{N}\Big[\,y_i \log p_i + (1-y_i)\log(1-p_i)\,\Big]$$

**Where it comes from.** For one sample the model gives `P(y=1) = p` and `P(y=0) = 1 - p`. Both cases fit one formula: `p^y x (1-p)^(1-y)`. Multiply over all samples (the likelihood), take the log to turn the product into a sum, then flip the sign because optimizers minimize. So minimizing BCE is the same as maximizing the likelihood of the data.

**Why confident mistakes hurt most.** The log makes wrong-but-sure predictions very expensive:

| True y | Predicted p | Loss for that sample | Meaning |
| --- | --- | --- | --- |
| 1 | 0.99 | 0.01 | confident and right |
| 1 | 0.50 | 0.69 | unsure |
| 1 | 0.01 | 4.6 | confident and wrong |

At the start every `p = 0.5`, so the loss is `-log(0.5) = 0.693` for every sample.

**Note:** the training code never computes this loss. It only needs the gradient (next section). You would compute the loss only to monitor progress:

```python
eps = 1e-12   # stops log(0)
loss = -np.mean(y * np.log(preds + eps) + (1 - y) * np.log(1 - preds + eps))
```

---

## The gradient: which way to turn each dial

The gradient tells each dial whether to go up or down. For logistic regression with BCE it simplifies to one idea: **error x input**.

**The chain, for one sample.** `z = w x + b`, then `p = sigmoid(z)`, then loss `L`. We want `dL/dw` and `dL/db`, so we go backwards through the chain.

1. Loss with respect to p: `dL/dp = (p - y) / (p(1 - p))`
2. p with respect to z (sigmoid derivative): `dp/dz = p(1 - p)`
3. Multiply them. The `p(1 - p)` terms cancel:

$$\frac{\partial L}{\partial z} = p - y$$

The gradient at the score is simply prediction minus truth. Then:

- `dz/dw = x`, so `dL/dw = (p - y) x`
- `dz/db = 1`, so `dL/db = (p - y)`

Averaged over all N samples, in matrix form:

$$\nabla_w L = \frac{1}{N} X^{\top}(p - y) \qquad\qquad \frac{\partial L}{\partial b} = \frac{1}{N}\sum_i (p_i - y_i)$$

**In plain words:**

- `grad_w` = multiply each student's error by their input, add up, divide by N.
- `grad_b` = average error. No input multiplier, because `b` adds the same amount to everyone.
- Negative gradient = the dial is too low, push it up. Positive gradient = too high, push it down.

**Why `X.T @ (preds - y)`.** Shapes: `X.T` is (D, N) and `(preds - y)` is (N,), so the product is (D,), one gradient per weight. The `@` does the multiply-then-add over all samples for every feature at once. The loop version, for reference:

```python
grad_w = np.zeros(D)
for i in range(N):
    grad_w += (preds[i] - y[i]) * X[i]
grad_w /= N
```

**Why divide by N.** The loss is an average, so its gradient is an average. Without it, the effective step size would grow with the dataset size.

---

## Gradient descent: nudging the dials

The gradient points uphill (toward more loss), so each step moves the opposite way, scaled by the learning rate:

$$w \leftarrow w - \eta\,\nabla_w L \qquad\qquad b \leftarrow b - \eta\,\frac{\partial L}{\partial b}$$

In code: `w -= lr * grad_w` and `b -= lr * grad_b`. The `-=` means `w = w - ...`. Two minuses make a plus, so a negative gradient raises the dial.

**Learning rate behavior**

| lr | What happens |
| --- | --- |
| Too small (e.g. 0.001) | Converges, but slowly. 500 steps may not be enough |
| Good (e.g. 0.1 here) | Smooth descent toward the minimum |
| Too large (e.g. 5+) | Overshoots, oscillates, can fail to settle |

**Why it is safe to start at zero.** Logistic loss is convex: one global minimum, no bad local minima. Zero init has no symmetry problem here because there is a single layer (unlike neural nets).

**Full-batch.** Every step uses all N samples. Fine here since N is at most 200 and D at most 10.

---

## The code, line by line

```python
import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X, y, lr=0.1, steps=1000):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    N, D = X.shape
    w = np.zeros(D)
    b = 0.0
    for _ in range(steps):
        logits = X @ w + b
        preds = _sigmoid(logits)
        grad_w = X.T @ (preds - y) / N
        grad_b = np.mean(preds - y)
        w -= lr * grad_w
        b -= lr * grad_b
    return w, b
```

**Setup**

- `np.asarray(X, float)`: converts lists to float arrays, so plain lists work as input and there is no integer-division surprise.
- `N, D = X.shape`: N samples, D features. For the example, (4, 1).
- `w = np.zeros(D)`, `b = 0.0`: both dials start at zero, so every prediction starts at 0.5.

**One round of the loop**

| Line | What it does | Shape |
| --- | --- | --- |
| `logits = X @ w + b` | Score for every sample. `b` is added to all | (N,D) @ (D,) = (N,) |
| `preds = _sigmoid(logits)` | Score to chance | (N,) |
| `preds - y` | Error per sample | (N,) |
| `grad_w = X.T @ (preds - y) / N` | Average of error x input, per feature | (D,N) @ (N,) = (D,) |
| `grad_b = np.mean(preds - y)` | Average error | scalar |
| `w -= lr * grad_w` | Nudge weights | (D,) |
| `b -= lr * grad_b` | Nudge bias | scalar |

**Notes**

- The `_` in `for _ in range(steps)` means the loop counter is not used.
- `w -=` changes the array in place. That is safe because `w` is created inside the function.
- Returns the tuple `(w, b)`, with `w` of shape (D,) and `b` a float.
- Complexity: O(steps x N x D) time, O(N + D) extra memory.

---

## Dry run on the example

Data: `X = [[0],[1],[2],[3]]`, `y = [0,0,1,1]`, `lr = 0.1`.

**Round 1** (w = 0, b = 0)

| Hours | logit | pred | truth | error (pred - y) | error x hours |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.5 | 0 | +0.5 | 0 |
| 1 | 0 | 0.5 | 0 | +0.5 | +0.5 |
| 2 | 0 | 0.5 | 1 | -0.5 | -1.0 |
| 3 | 0 | 0.5 | 1 | -0.5 | -1.5 |

- `grad_w = (0 + 0.5 - 1.0 - 1.5) / 4 = -0.5`
- `grad_b = (0.5 + 0.5 - 0.5 - 0.5) / 4 = 0`
- `w = 0 - 0.1 x (-0.5) = 0.05`, `b = 0`

The negative gradient pushed `w` up, which matches the pattern: more hours means more likely to pass.

**Round 2** (w = 0.05, b = 0)

- logits = `[0, 0.05, 0.10, 0.15]`, preds = `[0.5, 0.5125, 0.5250, 0.5374]`
- errors = `[+0.5, +0.5125, -0.475, -0.4626]`
- `grad_w` is about -0.456, `grad_b` is about +0.019
- `w` is about 0.0956, `b` is about -0.0019

**Progress over rounds**

| Round | w | b | Chance of pass at 3 hours |
| --- | --- | --- | --- |
| 0 | 0 | 0 | 0.50 |
| 1 | 0.05 | 0 | 0.54 |
| 2 | 0.096 | -0.002 | 0.57 |
| 500 | 2.5272 | -3.4307 | 0.98 |

**Final result after 500 steps:** `w = 2.5272`, `b = -3.4307`.

| Hours | Score = 2.53 x hours - 3.43 | Chance (after sigmoid) | Truth |
| --- | --- | --- | --- |
| 0 | -3.43 | 0.03 | fail |
| 1 | -0.90 | 0.29 | fail |
| 2 | +1.62 | 0.84 | pass |
| 3 | +4.15 | 0.98 | pass |

**Decision boundary.** The model says 50% where the score is 0, i.e. `x = -b / w = 3.4307 / 2.5272`, about 1.357 hours. That sits between the failing students (0, 1) and the passing students (2, 3).

To watch the dials move yourself:

```python
for step in [1, 10, 100, 500]:
    w, b = train_logistic_regression([[0],[1],[2],[3]], [0,0,1,1], lr=0.1, steps=step)
    print(step, w, b)
```

---

## Interview points and gotchas

- **One-line summary:** guess, measure the mistake, nudge the dials, repeat.
- **Model:** `p = sigmoid(Xw + b)`. Loss: binary cross-entropy. Optimizer: full-batch gradient descent.
- **Key result to state:** the gradient at the logit is `p - y`, so `grad_w = X.T @ (p - y) / N` and `grad_b = mean(p - y)`.
- **Convexity:** the loss is convex, so there is one global minimum and zero init is safe.
- **Separable data:** if the classes can be perfectly split (as in the example), the loss keeps falling as the weights grow, so `w` and `b` depend on `steps`. The loss never reaches exactly 0. L2 regularization fixes this.
- **Stability:** the two-branch sigmoid avoids overflow. Clip or add `eps` before `log` if you compute the loss.
- **Complexity:** O(steps x N x D) time.

**Common mistakes**

| Mistake | Fix |
| --- | --- |
| Forgetting `/ N` in the gradient | The gradient must be an average, matching the mean loss |
| Using `*` instead of `@` for `X.T` and errors | `@` multiplies and sums. `*` leaves the sum undone |
| Shape mismatch on `X.T` | `X.T` must be (D, N) against errors of shape (N,) |
| Updating `w` and `b` before computing both gradients | Compute `grad_w` and `grad_b` first, then update |
| Initializing `w` as a Python list | Use `np.zeros(D)` so `-=` works element-wise |

**Practice extensions**

- Track the BCE loss every 50 steps and watch it fall from 0.693.
- L2-regularized version: add `lam * w` to `grad_w`.
- Mini-batch or stochastic version: compute the gradient on a random subset each step.
- Predict function: return `_sigmoid(X @ w + b) >= 0.5` to get class labels.
