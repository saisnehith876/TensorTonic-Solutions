### Level 1: The problem with plain SGD

Plain gradient descent: `w = w − lr · g`

- Parameter A has gradient 100: it moves by 0.1·100 = **10**, which overshoots wildly.
- Parameter B has gradient 0.01: it moves by 0.1·0.01 = **0.001**, which is barely anything.

One learning rate for all parameters does not work when gradient scales differ. In a narrow ravine, SGD bounces across the steep walls and crawls along the flat floor.
### Level 2: The RMSProp idea

> Give every parameter its own learning rate, by dividing by how big its gradients have typically been.

To measure "how big gradients typically are", keep a running average of **squared** gradients:

```
s = β · s_old + (1 − β) · g²
```

- **Squared** removes the sign, so we only measure magnitude.
- **β = 0.9** means "keep 90% of the old memory, add 10% of the new squared gradient." This is an exponential moving average (EMA).
- Memory length is about 1/(1−β) = **10 steps**.

Then the update:

```
w = w − lr · g / √(s + ε)
```

Here √s is the **RMS (root mean square)** of recent gradients. That is where the name comes from: **Root Mean Square Propagation**.
### Level 3: Why dividing by √s works

Read the update as `lr · (g / RMS(g))`. The ratio g/RMS(g) is the gradient **normalized to roughly size 1**.

ParamGradient size√sg/√sStepA100~100~1~lrB0.01~0.01~1~lr

Both move by about **lr**, regardless of gradient scale. Big-gradient parameters get damped, small-gradient parameters get boosted.
### Level 4: Why ε and where it goes

If s = 0 (for example at the start with zero gradient), we would divide by zero. ε (1e-8) is a safety number.

**Important detail:** in _this_ problem's formula, ε is **inside** the sqrt: `√(s + ε)`. Your code does this correctly.

Don't confuse it with Adam, where it is **outside**: `√v̂ + ε`. Different formulas, different placement. In an interview, always write the formula the interviewer gives you.
### Level 5: Walk through the other examples

**Example 2 (zero gradient):** `w=[5.0], g=[0.0], s=[0.1]`

- s_new = 0.9·0.1 + 0.1·0 = **0.09** (memory decays)
- w_new = 5.0 − lr/√(0.09) · 0 = **5.0** (no movement)

Lesson: with g = 0, the weights stay put, but `s` still **decays** toward 0. Memory fades when gradients vanish.

**Example 3 (2D input):** `w=[[1.0, 2.0]], g=[[0.1, 0.2]], s=[[0.01, 0.04]]`

- s_new = 0.9·0.01 + 0.1·0.01 = **0.01**, and 0.9·0.04 + 0.1·0.04 = **0.04** (unchanged: the gradient² equals the old s, so the average stays the same)
- √s = 0.1 and 0.2, so g/√s = 1 and 1
- w_new = [1 − 0.1·1, 2 − 0.1·1] = **[0.9, 1.9]**

Lesson: when g equals the typical RMS, the step is exactly lr.
### Level 6: Why your code works for any shape

python

```python
w = np.asarray(w, dtype=np.float64)
```

NumPy operations are **elementwise**, so the same lines work for 1D, 2D, or any shape. There are no loops, so it is vectorized and fast for D up to 10⁵.

One small cleanup: your return type says `tuple[list, list]` but you return NumPy arrays. This is fine for the judge, just be aware of it.
### Level 7: The big weakness, and why Adam exists

**1. No bias correction.** `s` starts at 0, so early on it is biased low.

Example: g = 1 constant, β = 0.9.

- t=1: s = 0.1 (the true value is 1, so it is 10× too small)
- √s = 0.316, so the step is lr·1/0.316 = **3.16 × lr**. The first steps are too large.

Adam fixes this with the `1 − β^t` correction.

**2. No momentum.** RMSProp scales steps but has no direction memory. Adam adds `m`.
### Level 8: Interview Q&amp;A

**Q: Who invented RMSProp?** Geoffrey Hinton, in his Coursera lecture slides (never formally published as a paper).

**Q: What problem did it fix?** AdaGrad. AdaGrad accumulates ALL past squared gradients (`s += g²`), so s only grows and the learning rate shrinks to zero, and training stalls. RMSProp uses an EMA, which **forgets old gradients**, so the learning rate stays alive.

**Q: Why square the gradient?** To measure magnitude without sign.

**Q: What does β control?** The memory length. High β (0.99) gives a long, smooth memory. Low β gives fast adaptation but noisy estimates.

**Q: RMSProp vs Adam?** Adam = RMSProp + momentum + bias correction.

**Q: When is RMSProp a good choice?** Recurrent networks (RNNs/LSTMs), non-stationary problems, and reinforcement learning, where gradient scales change over time.

**Q: Time and space complexity?** O(n) time per step, O(n) extra memory for `s`.

**Q: What if lr is too big?** Each step is about lr in size per parameter, so it oscillates around the minimum and never settles.
### Level 9: Optimizer family tree (very common interview question)

```
SGD:            w -= lr · g                          (no memory)
Momentum:       direction memory (m)                 (smooth direction)
AdaGrad:        sum of g²  (never forgets)           (lr decays to 0)
RMSProp:        EMA of g²  (forgets)                 (fixes AdaGrad)
Adam:           momentum + RMSProp + bias correction (default choice)
```
### One-line cheat sheet

> **RMSProp = divide the gradient by the running RMS of past gradients, so every parameter takes a step of roughly the same size (about lr). The EMA forgets old gradients, which fixes AdaGrad's dying learning rate.**
### Comparison: RMSProp vs Adam in code

python

```python
# RMSProp
s = beta*s + (1-beta)*g**2
w = w - lr * g / np.sqrt(s + eps)

# Adam
m = b1*m + (1-b1)*g
v = b2*v + (1-b2)*g**2
w = w - lr * (m/(1-b1**t)) / (np.sqrt(v/(1-b2**t)) + eps)
```

Compare them line by line: Adam is RMSProp with the numerator replaced by the momentum `m`, plus bias correction on both.