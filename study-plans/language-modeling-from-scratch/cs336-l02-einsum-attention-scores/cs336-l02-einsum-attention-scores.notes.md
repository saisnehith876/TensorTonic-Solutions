# **Named-Dimension Batched Attention Scores — Complete Beginner-Friendly Explanation**

Let's understand this problem from the ground up.

This problem is about **how Transformers calculate attention scores using multiple attention heads**.

Before jumping into PyTorch or `torch.einsum`, we'll understand:

1. What attention is and why we need it.
2. What Query (Q) and Key (K) represent.
3. Why we divide the model dimension into multiple heads.
4. The mathematics behind scaled dot-product attention.
5. How tensor dimensions change at every step.
6. The complete PyTorch implementation using `torch.einsum`.
7. A step-by-step dry run.
8. Edge cases and interview questions.
## **1. First, what is attention and why do we need it?**

Imagine this sentence:

> The animal didn't cross the road because it was tired.

When a language model processes the word `it`, it needs to understand what `it` refers to.

It could refer to the animal, not the road.

Humans understand this using context. Transformers use a mechanism called **attention** to determine which other words are important when processing a particular word.

For example:

**Sentence: The animal didn't cross the road because it was tired.**

The

**animal**

didn't

cross

the

road

because

**it**

was

tired

Strong attention connection

Illustrative example: the word "it" may assign a higher attention score to "animal".

Attention allows each token to look at other tokens and determine how relevant they are.

But how does the model calculate that relevance?

That's where Query and Key come in.
## **2. Understanding Query (Q) and Key (K)**

Think of attention like a search system.

- **Query (Q):** What information am I looking for?
- **Key (K):** What information does each token offer?
- **Value (V):** What information should I retrieve if that token is relevant?

For this problem, we only calculate Query-Key similarity. We don't use Values.

Let's take a simple example.

Suppose we have:

\[ Q = [1,0] \]

\[ K_1 = [1,0] \]

\[ K_2 = [0,1] \]

We calculate the dot product between Q and each Key.

Dot product formula:

\[ Q \cdot K = q_1k_1+q_2k_2 \]

For the first key:

\[ (1\times1)+(0\times0)=1 \]

For the second key:

\[ (1\times0)+(0\times1)=0 \]

Therefore:

\[ Scores=[1,0] \]

**Query compared against two keys**

Q = [1, 0]

Key 1: 1

High similarity

[1, 0] · [1, 0] = 1

Q = [1, 0]

Key 2: 0

No overlap in this example

[1, 0] · [0, 1] = 0

The higher the dot product, the stronger the alignment between the Query and Key vectors (assuming comparable vector magnitudes).

This is the basic idea behind attention scores.
## **3. Why do we need multiple attention heads?**

Now let's understand the most important concept in this problem.

Suppose a Transformer has a model dimension:

\[ D=4 \]

And we want:

\[ H=2 \text{ attention heads} \]

Instead of making one attention head process all four dimensions, we divide those dimensions into two groups.

Head dimension:

\[ d_h=\frac{D}{H} \]

\[ d_h=\frac{4}{2}=2 \]

So each head receives two dimensions.

**One token with model dimension 4**
# **[1, 0, 0, 1]**

Four-dimensional token representation

**Head 1**
# **[1, 0]**

Dimensions 1–2

**Head 2**
# **[0, 1]**

Dimensions 3–4

Each attention head independently calculates how relevant each key is to each query.

Why do we do this?

Different heads can learn different relationships between tokens.

For example:

- One head might learn relationships between subjects and verbs.
- Another might focus on nearby words.
- Another might learn long-distance relationships.

These are illustrative possibilities, not fixed roles assigned to heads.

**Important:** In this problem, the input is already arranged into consecutive head blocks. We are not learning or applying Q/K projection matrices. We are simply splitting the existing dimensions into heads.
## **4. Mathematics behind scaled dot-product attention**

We have calculated dot products. But Transformers don't directly use those raw scores. They scale them.

The formula is:

\[ A_{b,h,i,j} = \frac{ \sum_{r=1}^{d_h}Q_{b,h,i,r}K_{b,h,j,r} }{ \sqrt{d_h} } \]

Let's break this down.
### **Step 1: Calculate the dot product**

For every Query token, compare it with every Key token.

\[ Q\cdot K = \sum_{r=1}^{d_h}Q_rK_r \]

For example:

\[ Q=[2,3] \]

\[ K=[4,5] \]

Dot product:

\[ (2\times4)+(3\times5)=23 \]
### **Step 2: Divide by the square root of head dimension**

The scaled score is:

\[ Score=\frac{Q\cdot K}{\sqrt{d_h}} \]

Why do we divide by \(\sqrt{d_h}\)?

Imagine a vector containing many dimensions.

As the number of dimensions increases, the dot product can become larger in magnitude.

For example:

- With 2 dimensions, we sum 2 multiplication results.
- With 64 dimensions, we sum 64 multiplication results.
- With 512 dimensions, we sum 512 multiplication results.

This can make the scores increasingly large.

Large attention scores can cause the softmax function to become extremely concentrated, resulting in very small gradients for some inputs.

Dividing by the square root of the head dimension helps keep the scores at a more manageable scale.

**Remember this for interviews:**

We divide by \(\sqrt{d_h}\), not \(d_h\), to control the variance of dot products as the head dimension increases.
### **Step 3: Why don't we apply softmax here?**

A complete scaled dot-product attention mechanism usually looks like this:

\[ Attention(Q,K,V)= Softmax\left( \frac{QK^T}{\sqrt{d_h}} \right)V \]

There are three operations:

1. Calculate Query-Key dot products.
2. Apply softmax to convert scores into attention weights.
3. Multiply the attention weights by Values.

But our problem specifically asks for:

> Compute scaled query-key dot products without a softmax or mask.

Therefore, we stop after step 1 and step 2.

Our output contains raw scaled scores, not normalized probabilities.
## **5. Understand the tensor dimensions**

This is probably the most important part of the coding problem.

We are given:

\[ Q:(B,S_q,D) \]

\[ K:(B,S_k,D) \]

Let's understand each dimension.

Symbol

Meaning

B

Batch size

S_q

Number of query tokens

S_k

Number of key tokens

D

Model dimension

H

Number of attention heads

d_h

Dimensions belonging to each head

We calculate:

\[ d_h=\frac{D}{H} \]

Our original tensors have three dimensions.

However, we need to introduce a separate dimension for attention heads.
### **Step 1: Reshape Query**

Original Query:

\[ (B,S_q,D) \]

After splitting into heads:

\[ (B,S_q,H,d_h) \]

But we want the head dimension immediately after the batch dimension.

Therefore, we rearrange the dimensions:

\[ (B,H,S_q,d_h) \]
### **Step 2: Reshape Key**

Original Key:

\[ (B,S_k,D) \]

After splitting:

\[ (B,S_k,H,d_h) \]

After rearranging:

\[ (B,H,S_k,d_h) \]
### **Step 3: Calculate attention scores**

We now have:

\[ Q:(B,H,S_q,d_h) \]

\[ K:(B,H,S_k,d_h) \]

We compare every query with every key, independently for each batch and head.

The final shape becomes:

\[ \boxed{(B,H,S_q,S_k)} \]

Why?

- B remains the same.
- H remains the same.
- Each query token gets one score against every key token.
- Therefore, the last two dimensions are \(S_q\) and \(S_k\).

**Visualizing the dimension transformation**

Query
## **(B, S_q, D)**

Original input
## **(B, H, S_q, d_h)**

Query after reshape and permutation

Key
## **(B, S_k, D)**

Original input
## **(B, H, S_k, d_h)**

Key after reshape and permutation

**Attention scores**
# **(B, H, S_q, S_k)**

Final output
## **6. Understanding torch.einsum()**

The problem explicitly requires `torch.einsum`.

Before implementing the solution, let's understand what it does.

`torch.einsum()` lets us specify tensor operations using dimension labels.

For example:

```
torch.einsum("ij,ij-&gt;", A, B)
```

This calculates the dot product of two matrices element by element and sums all the results into a scalar.

The letters represent dimensions.

- `i` represents the first dimension.
- `j` represents the second dimension.
- `-&gt;` specifies the output dimensions.

For our attention problem, we use:

```
torch.einsum("bhid,bhjd-&gt;bhij", q, k)
```

Let's decode it.

Letter

Meaning

b

Batch

h

Attention head

i

Query position

j

Key position

d

Dimension inside a head

Our Query tensor:

\[ Q:(B,H,S_q,d_h) \]

Our Key tensor:

\[ K:(B,H,S_k,d_h) \]

The einsum expression:

```
"bhid,bhjd-&gt;bhij"
```

means:

- `b` appears in both tensors: keep the same batch.
- `h` appears in both tensors: keep the same head.
- `i` appears only in Query: retain query positions.
- `j` appears only in Key: retain key positions.
- `d` appears in both inputs but not the output: multiply and sum over this dimension.

Mathematically:

\[ A_{b,h,i,j}= \sum_d Q_{b,h,i,d}K_{b,h,j,d} \]

This is exactly the dot product we need.

Then we divide the result by:

\[ \sqrt{d_h} \]

**One important thing to remember:** The dimensions represented by the same letter must have matching sizes. Here, both tensors share batch size, head count, and head dimension.
## **7. Complete PyTorch implementation**

```

import torch

def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -&gt; torch.Tensor:
    """
    Returns scaled attention scores of shape:
    (batch, heads, query_length, key_length)
    """

    # Step 1: Get dimensions
    B, S_q, D = q.shape
    _, S_k, _ = k.shape

    # Step 2: Calculate dimensions per head
    d_h = D // num_heads

    # Step 3: Split Query into multiple heads
    q = q.reshape(B, S_q, num_heads, d_h)
    q = q.permute(0, 2, 1, 3)

    # Step 4: Split Key into multiple heads
    k = k.reshape(B, S_k, num_heads, d_h)
    k = k.permute(0, 2, 1, 3)

    # Step 5: Calculate dot products independently per head
    scores = torch.einsum("bhid,bhjd-&gt;bhij", q, k)

    # Step 6: Scale the scores
    scores = scores / (d_h ** 0.5)

    return scores

```

Now let's understand every line.
### **Step-by-step code explanation**

**Step 1: Extract dimensions**

```
B, S_q, D = q.shape
_, S_k, _ = k.shape
```

Suppose:

```
q.shape = (1, 2, 4)
k.shape = (1, 2, 4)
```

We get:

```
B = 1
S_q = 2
S_k = 2
D = 4
```

Why are we using `_`?

We already know the batch size and model dimension from Query. We only need the key sequence length from Key.

`_` is a Python convention for a value we don't need.

**Step 2: Calculate head dimension**

```
d_h = D // num_heads
```

Suppose:

```
D = 4
num_heads = 2
```

Then:

```
d_h = 4 // 2
d_h = 2
```

Each head gets two dimensions.

**Step 3: Reshape Query**

```
q = q.reshape(B, S_q, num_heads, d_h)
```

Original shape:

```
(1, 2, 4)
```

New shape:

```
(1, 2, 2, 2)
```

We have introduced two new dimensions:

- Number of heads = 2
- Dimensions per head = 2

Now:

```
q = q.permute(0, 2, 1, 3)
```

This changes the order of dimensions.

Before:

```
(B, S_q, H, d_h)
```

After:

```
(B, H, S_q, d_h)
```

What do the numbers mean?

```
permute(0, 2, 1, 3)
```

- `0`: Keep batch dimension in position 0.
- `2`: Move head dimension to position 1.
- `1`: Move sequence dimension to position 2.
- `3`: Keep head dimension's internal coordinates in position 3.

**Step 4: Reshape Key**

```
k = k.reshape(B, S_k, num_heads, d_h)
k = k.permute(0, 2, 1, 3)
```

Exactly the same process, but using key sequence length instead of query sequence length.

**Step 5: Calculate dot products**

```
scores = torch.einsum("bhid,bhjd-&gt;bhij", q, k)
```

This compares every Query against every Key within the same batch and attention head.

The output shape is:

```
(B, H, S_q, S_k)
```

**Step 6: Scale scores**

```
scores = scores / (d_h ** 0.5)
```

This divides every attention score by the square root of the head dimension.

Finally:

```
return scores
```

That's our complete solution.
## **8. Complete dry run using Example 1**

This is where everything should come together.

Given:

```
q = [[[1, 0, 0, 1],
      [0, 1, 1, 0]]]

k = [[[1, 0, 1, 0],
      [0, 1, 0, 1]]]

num_heads = 2
```
### **Step 1: Identify dimensions**

Query:

```
q.shape = (1, 2, 4)
```

Key:

```
k.shape = (1, 2, 4)
```

Therefore:

\[ B=1,\quad S_q=2,\quad S_k=2,\quad D=4 \]

Number of heads:

\[ H=2 \]

Head dimension:

\[ d_h=\frac{4}{2}=2 \]
### **Step 2: Split Query into heads**

Original Query:

```
[
    [1, 0, 0, 1],
    [0, 1, 1, 0]
]
```

Each token contains four values.

We divide each token into two groups of two values.

**Query splitting**

Token 1

**Head 1**
# **[1, 0]**

**Head 2**
# **[0, 1]**

Token 2

**Head 1**
# **[0, 1]**

**Head 2**
# **[1, 0]**

So our Query after splitting is:

```
Head 1:
[[1, 0],
 [0, 1]]

Head 2:
[[0, 1],
 [1, 0]]
```
### **Step 3: Split Key into heads**

Original Key:

```
[
    [1, 0, 1, 0],
    [0, 1, 0, 1]
]
```

After splitting:

```
Head 1:
[[1, 0],
 [0, 1]]

Head 2:
[[1, 0],
 [0, 1]]
```

Notice something important:

Both heads get their own Query and Key representations.

They don't calculate scores using another head's values.
### **Step 4: Calculate scores for Head 1**

Query:

```
[[1, 0],
 [0, 1]]
```

Key:

```
[[1, 0],
 [0, 1]]
```

We calculate all possible Query-Key combinations.

**Head 1 — Dot product calculations**

Rows represent queries; columns represent keys.

Key 1 [1,0]

Key 2 [0,1]

Query 1 [1,0]

1

0

Query 2 [0,1]

0

1

**Result before scaling**
# **[[1, 0], [0, 1]]**

Let's calculate one cell:

Query 1 with Key 1:

\[ (1\times1)+(0\times0)=1 \]

Query 1 with Key 2:

\[ (1\times0)+(0\times1)=0 \]

The remaining calculations follow the same process.

Now scale:

\[ \sqrt{d_h}=\sqrt{2}=1.4142 \]

Divide every element by 1.4142:

\[ A_1= \begin{bmatrix} 0.707107 &amp; 0\\ 0 &amp; 0.707107 \end{bmatrix} \]
### **Step 5: Calculate scores for Head 2**

Query:

```
[[0, 1],
 [1, 0]]
```

Key:

```
[[1, 0],
 [0, 1]]
```

Calculate the dot products:

Key 1 [1,0]

Key 2 [0,1]

Query 1 [0,1]

0

1

Query 2 [1,0]

1

0

Before scaling:

\[ \begin{bmatrix} 0&amp;1\\ 1&amp;0 \end{bmatrix} \]

After scaling:

\[ A_2= \begin{bmatrix} 0&amp;0.707107\\ 0.707107&amp;0 \end{bmatrix} \]
### **Step 6: Combine both heads**

We have:

Head 1:

\[ \begin{bmatrix} 0.707107&amp;0\\ 0&amp;0.707107 \end{bmatrix} \]

Head 2:

\[ \begin{bmatrix} 0&amp;0.707107\\ 0.707107&amp;0 \end{bmatrix} \]

Since we have:

- Batch size = 1
- Number of heads = 2
- Query length = 2
- Key length = 2

Our final shape is:

\[ (1,2,2,2) \]

Final output:

```
[
    [
        [
            [0.707107, 0],
            [0, 0.707107]
        ],
        [
            [0, 0.707107],
            [0.707107, 0]
        ]
    ]
]
```

This matches the expected output!
## **9. Dry run using Example 2**

This example is useful because the query has only one token, but the key has two tokens.

Input:

```
q = [[[1, 2, 3, 4]]]

k = [[[1, 0, 1, 0],
      [0, 1, 0, 1]]]

num_heads = 2
```

Dimensions:

\[ B=1,\quad S_q=1,\quad S_k=2,\quad D=4 \]

\[ H=2,\quad d_h=2 \]

Split Query:

```
Head 1: [1, 2]
Head 2: [3, 4]
```

Split Key:

```
Head 1:
[[1, 0],
 [0, 1]]

Head 2:
[[1, 0],
 [0, 1]]
```

**Head 1 calculations**

Query = `[1, 2]`

First key:

\[ (1\times1)+(2\times0)=1 \]

Second key:

\[ (1\times0)+(2\times1)=2 \]

After scaling:

\[ [1,2]/\sqrt{2} \]

\[ =[0.707107,1.414214] \]

**Head 2 calculations**

Query = `[3, 4]`

First key:

\[ (3\times1)+(4\times0)=3 \]

Second key:

\[ (3\times0)+(4\times1)=4 \]

After scaling:

\[ [3,4]/\sqrt{2} \]

\[ =[2.12132,2.828427] \]

Final output:

```
[
    [
        [[0.707107, 1.414214]],
        [[2.12132, 2.828427]]
    ]
]
```

Output shape:

\[ (1,2,1,2) \]

Notice that query and key lengths don't have to be equal.
## **10. Edge cases you should understand**

Let's go through the important edge cases an interviewer might ask.
### **Case 1: Only one attention head**

Input:

```
q = torch.tensor([[[2.0, 0.0]]])
k = torch.tensor([[[1.0, 3.0]]])

num_heads = 1
```

Here:

\[ D=2,\quad H=1,\quad d_h=2 \]

Dot product:

\[ (2\times1)+(0\times3)=2 \]

Scaled score:

\[ \frac{2}{\sqrt{2}}=1.414214 \]

Output:

```
[[[[1.414214]]]]
```

This is simply ordinary single-head attention score calculation.
### **Case 2: Number of heads equals model dimension**

Suppose:

```
D = 4
num_heads = 4
```

Then:

\[ d_h=4/4=1 \]

Each head receives exactly one value.

Scaling factor:

\[ \sqrt{1}=1 \]

Therefore, no numerical scaling is necessary.
### **Case 3: Different query and key lengths**

Suppose:

```
q.shape = (2, 3, 8)
k.shape = (2, 5, 8)
num_heads = 2
```

Then:

\[ d_h=8/2=4 \]

Final output:

\[ (2,2,3,5) \]

Each of the three query tokens compares against all five key tokens.
### **Case 4: Batch size greater than one**

Suppose:

```
q.shape = (4, 3, 8)
k.shape = (4, 5, 8)
num_heads = 2
```

Output:

```
(4, 2, 3, 5)
```

Each batch is processed independently.

There is no comparison between tokens belonging to different batches.
### **Case 5: Float64 input**

If both inputs are `torch.float64`, the output also remains `torch.float64`.

Our implementation does not explicitly convert tensors to another dtype.

Similarly, the tensors remain on their original device, whether CPU or GPU.
### **Case 6: Noncontiguous input**

This is an important implementation detail.

A tensor can be noncontiguous when its elements are not stored in the standard sequential layout.

For example:

```
q = q.transpose(1, 2)
```

This can produce a noncontiguous tensor.

Our implementation uses:

```
q.reshape(...)
```

rather than relying on:

```
q.view(...)
```

`reshape()` can handle noncontiguous tensors by creating a suitable copy when necessary.

`view()` generally requires a compatible memory layout.

Therefore, using `reshape()` makes our implementation more robust.
### **Case 7: No input modification**

We don't modify the original input values.

`reshape`, `permute`, `einsum`, and division produce the necessary views or new results without performing in-place modifications to the input tensors.
## **11. Time and space complexity**

Let:

- \(B\) = batch size
- \(H\) = number of heads
- \(S_q\) = query length
- \(S_k\) = key length
- \(d_h\) = dimensions per head

Every query compares against every key, and each comparison performs \(d_h\) multiplications and additions.

Therefore, time complexity:

\[ O(B\times H\times S_q\times S_k\times d_h) \]

Since:

\[ H\times d_h=D \]

We can simplify:

\[ \boxed{O(B\times S_q\times S_k\times D)} \]

Output space complexity:

\[ \boxed{O(B\times H\times S_q\times S_k)} \]

This is the space required to store the attention scores.
## 
## **14. Final revision notes — remember these five things**

Concept

Remember

Head dimension

\(d_h=D/H\)

Query shape

\((B,H,S_q,d_h)\)

Key shape

\((B,H,S_k,d_h)\)

Einsum

`"bhid,bhjd-&gt;bhij"`

Scaling

Divide by \(\sqrt{d_h}\)

**The complete logic in five steps:**

1. Extract the input dimensions.
2. Divide model width into multiple heads using `reshape()`.
3. Rearrange dimensions using `permute()`.
4. Calculate Query-Key dot products using `torch.einsum()`.
5. Divide scores by the square root of head dimension.
###