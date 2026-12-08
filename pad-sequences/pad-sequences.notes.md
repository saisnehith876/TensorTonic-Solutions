# Padding Sequences in Machine Learning (NumPy)
## 1. What is padding?

In machine learning, especially Natural Language Processing (NLP),
inputs are often grouped into batches. Models commonly expect every
sequence in a batch to have the same length.

However, sentences can contain different numbers of tokens:

```
seqs = [
    [10, 20, 30],
    [40, 50],
    [60, 70, 80, 90]
]
```

These are **ragged sequences** because their lengths differ:

Sequence Length

---

`[10, 20, 30]` 3
`[40, 50]` 2
`[60, 70, 80, 90]` 4

Padding makes the sequences equal in length by adding a chosen value
(commonly `0`) to shorter sequences.

```
[
    [10, 20, 30,  0],
    [40, 50,  0,  0],
    [60, 70, 80, 90]
]
```

The resulting array has shape `(3, 4)`: 3 sequences (rows), each with 4
positions (columns).
## 2. Complete code

```
import numpy as np

def pad_sequences(
    seqs: list,
    pad_value: int = 0,
    max_len: int | None = None
) -&gt; np.ndarray:
    if not seqs:  # Empty input -&gt; shape (0, 0)
        return np.empty((0, 0), dtype=int)

    L = max_len if max_len is not None else max(len(s) for s in seqs)

    out = np.full((len(seqs), L), pad_value, dtype=int)

    for i, s in enumerate(seqs):
        n = min(len(s), L)
        out[i, :n] = s[:n]

    return out
```
## 3. Understanding the parameters

```
def pad_sequences(seqs, pad_value=0, max_len=None):
```

- `seqs`: A list containing the input sequences.
- `pad_value`: The value used to fill unused positions. It
defaults to `0`.
- `max_len`: The required output length for every sequence. If it
is `None`, the function finds the longest input sequence.
- **Return type**: A NumPy array (`np.ndarray`).
## 4. Line-by-line explanation
### Step 1: Handle empty input

```
if not seqs:
    return np.empty((0, 0), dtype=int)
```

An empty Python list evaluates to `False`, so `if not seqs` checks
whether there are no sequences.

`np.empty((0, 0), dtype=int)` returns an empty NumPy array with zero
rows and zero columns. This check also prevents trying to find the
maximum length of an empty collection.
### Step 2: Decide the output sequence length

```
L = max_len if max_len is not None else max(len(s) for s in seqs)
```

This is a conditional expression:

- If the caller provides `max_len`, use that value.
- Otherwise, calculate the length of every sequence and use the
largest length.

For example:

```
seqs = [[10, 20, 30], [40, 50], [60, 70, 80, 90]]
L = max(len(s) for s in seqs)
print(L)  # 4
```

The expression `len(s) for s in seqs` is a generator expression. It
visits each sequence and produces its length.

**What is **`s`**?** It is a variable representing one individual sequence
from `seqs`. As the generator iterates, `s` refers to each row in turn.
### Step 3: Create an array filled with the padding value

```
out = np.full((len(seqs), L), pad_value, dtype=int)
```

`np.full(shape, fill_value)` creates a NumPy array of the requested
shape and fills every position with the specified value.

For three sequences and `L = 4`:

```
out = np.full((3, 4), 0, dtype=int)
```

Initially, the array is:

```
[
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0]
]
```

- `len(seqs)` determines the number of rows.
- `L` determines the number of columns.
- `pad_value` fills every position initially.
- `dtype=int` makes the array contain integers.
### Step 4: Iterate over the sequences

```
for i, s in enumerate(seqs):
```

`enumerate()` provides both the index and the corresponding item.

For the example input, the loop produces:

Iteration `i` (index) `s` (sequence)

---

1 0 `[10, 20, 30]`
2 1 `[40, 50]`
3 2 `[60, 70, 80, 90]`

Remember:

- `i` is the row index in the output array.
- `s` is the current sequence (a list of tokens).
### Step 5: Find how many elements fit

```
n = min(len(s), L)
```

`n` is the number of elements to copy.

Using `min()` handles both cases:

**A sequence is shorter than the output length:**

```
s = [10, 20]
L = 4
n = min(2, 4)  # 2
```

Two values are copied; the remaining positions keep the padding value.

**A sequence is longer than the output length:**

```
s = [10, 20, 30, 40, 50]
L = 3
n = min(5, 3)  # 3
```

Only the first three values are copied. The rest are truncated.
### Step 6: Copy the sequence into the output row

```
out[i, :n] = s[:n]
```

This statement uses slicing on both sides.

- `s[:n]` selects the first `n` elements from the current sequence.
- `out[i, :n]` selects the first `n` columns of row `i` in the NumPy
array.
- Assignment copies those sequence values into the selected output
positions.

For example:

```
s = [10, 20, 30]
i = 0
n = 3

out[0, :3] = s[:3]
```

The first row changes from:

```
[0, 0, 0, 0]
```

to:

```
[10, 20, 30, 0]
```

The final `0` remains because the assignment only overwrites the first
three positions.
### Step 7: Return the padded array

```
return out
```

The function returns the completed NumPy array.
## 5. Complete dry run

Input:

```
seqs = [
    [10, 20, 30],
    [40, 50],
    [60, 70, 80, 90]
]
```

The longest sequence has length `4`, so the initial output array is:

```
[
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 0]
]
```

After iteration 1 (`i = 0`, `s = [10, 20, 30]`, `n = 3`):

```
[
    [10, 20, 30, 0],
    [ 0,  0,  0, 0],
    [ 0,  0,  0, 0]
]
```

After iteration 2 (`i = 1`, `s = [40, 50]`, `n = 2`):

```
[
    [10, 20, 30, 0],
    [40, 50,  0, 0],
    [ 0,  0,  0, 0]
]
```

After iteration 3 (`i = 2`, `s = [60, 70, 80, 90]`, `n = 4`):

```
[
    [10, 20, 30,  0],
    [40, 50,  0,  0],
    [60, 70, 80, 90]
]
```

Final shape: `(3, 4)`.
## 6. Example: Providing ,`max_len`

You can choose a fixed output length instead of automatically using the
longest sequence.

```
seqs = [
    [10, 20],
    [30, 40, 50, 60, 70]
]

result = pad_sequences(seqs, pad_value=0, max_len=3)
print(result)
```

Output:

```
[
    [10, 20,  0],
    [30, 40, 50]
]
```

The first sequence is padded to length 3. The second sequence is
truncated to its first 3 elements.
## 7. Key Python and NumPy concepts

---

Concept What it does

---

`if not seqs` Checks whether the list is empty

`np.empty((0, 0))` Creates an empty array with shape
`(0, 0)`

`max()` Finds the largest value

`len(s)` Gets the length of the current
sequence

Generator expression Produces values one at a time
during iteration

`np.full()` Creates an array filled with a
specified value

`enumerate()` Provides an index and an item while
iterating

`min()` Chooses the smaller of two values

`s[:n]` Selects the first `n` elements of a
sequence
## `out[i, :n]`, Selects the first ,`n`, columns in,
,row ,`i`
## 8. Important takeaways

1. **Padding** makes shorter sequences the same length as the other
sequences by adding a chosen value.
2. **Truncation** removes values beyond the selected maximum length.
3. `s` represents one individual sequence; `i` represents its row
index.
4. `np.full()` creates the output array with padding values already in
place.
5. `out[i, :n] = s[:n]` copies the real sequence values into the
correct row.
6. The output is a rectangular NumPy array suitable for batching
sequences.

**In one sentence:** The function creates a fixed-size NumPy array,
fills it with a padding value, copies each sequence into its row, and
truncates sequences that exceed the chosen length.