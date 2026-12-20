# **Train a Deterministic BPE Vocabulary — Beginner-Friendly Deep Dive**

Let's understand this from the ground up. Before writing code, I want you to understand **why BPE exists, what problem it solves, the mathematics behind it, and why each step of the algorithm works.**

This is an important concept in Large Language Models (LLMs), because tokenization is one of the first steps that happens before text enters a language model.

We'll divide this into two major parts:

1. **BPE fundamentals:** Theory, motivation, mathematics, examples and algorithm.
2. **Python implementation:** Build the algorithm step by step, understand every line, and solve the interview problem.
# **Part 1 — Understanding BPE**
## **1. First, what is tokenization?**

Imagine you give an LLM the following sentence:

```
I love programming.
```

A computer doesn't directly understand this sentence as humans do.

Before processing it, the text is converted into smaller units called **tokens**.

Tokenization is the process of breaking text into smaller units that a machine can represent using numerical IDs.

For example, a tokenizer might produce:

```
"I love programming."
       |
       v
["I", " love", " program", "ming", "."]
       |
       v
[40, 582, 1294, 837, 13]
```

The numbers above are illustrative token IDs.

The language model works with these numerical IDs rather than directly processing the original text.
### **What can a token represent?**

A token doesn't necessarily mean one complete word.

It could be:

- A complete word: `apple`
- Part of a word: `program`, `ming`
- A character: `a`
- A punctuation mark: `.`
- A space combined with text: `hello`

This brings us to an important question.
## **2. Why do we need BPE?**

Let's understand the problem that existed with simpler tokenization approaches.

There are three common ways to think about tokenization.
### **Approach 1: Word-level tokenization**

Suppose our training data contains:

```
I love coding
I love programming
I love Python
```

A word-level tokenizer creates a vocabulary like:

```
vocab = {
    "I": 0,
    "love": 1,
    "coding": 2,
    "programming": 3,
    "Python": 4
}
```

Looks simple, right?

But imagine the model encounters:

```
I love machinelearning
```

The word `machinelearning` was never seen during training.

What happens?

Problem: Out-of-vocabulary words

The tokenizer doesn't have an ID for the unseen word.

This is called the **Out-of-Vocabulary (OOV) problem**.

We could add every possible word to the vocabulary, but languages have:

- Millions of possible words.
- New words appearing constantly.
- Different spellings and inflections.
- Names, technical terms and abbreviations.

Maintaining an enormous vocabulary becomes impractical.
### **Approach 2: Character-level tokenization**

What if we tokenize every character instead?

For example:

```
programming
```

Becomes:

```
['p', 'r', 'o', 'g', 'r', 'a', 'm', 'm', 'i', 'n', 'g']
```

Now we can represent almost any word using individual characters.

Advantage: No unknown words

But there is another problem.

Consider:

```
internationalization
```

Character-level tokenization might produce 20+ tokens.

This means the model needs to process many tokens to understand a single word.

More tokens generally mean:

- Longer input sequences.
- More computation.
- Greater memory requirements.
- More difficult long-range sequence processing.
### **Approach 3: Subword tokenization (BPE)**

This is where Byte Pair Encoding comes in.

BPE combines the advantages of both approaches.

Instead of storing every complete word or splitting everything into individual characters, it learns frequently occurring combinations of smaller units.

For example:

```
playing
```

Could become:

```
['play', 'ing']
```

And:

```
played
```

Could become:

```
['play', 'ed']
```

The tokenizer learns reusable pieces of words.

Best of both worlds

- Common words can be represented using fewer tokens.
- Uncommon words can be represented using smaller subword pieces.
- New words can generally be represented using existing basic units.

**The main idea of BPE: Start with small units and repeatedly combine the most frequently occurring adjacent pairs.**
## **3. What exactly is Byte Pair Encoding?**

BPE is a data-driven tokenization algorithm.

It builds a vocabulary by repeatedly identifying the most frequent adjacent pair of tokens and merging them into a new token.

Let's understand this with a very small example.

Suppose our corpus contains:

```
corpus = ["banana"]
```

Initially, we represent every character as an individual token.

```
b a n a n a
```

Now identify adjacent pairs.

```
(b, a)
(a, n)
(n, a)
(a, n)
(n, a)
```

Count their frequencies:

Pair

Frequency

(b, a)

1

(a, n)

2

(n, a)

2

There is a tie between `(a, n)` and `(n, a)`.

For this simplified example, suppose we choose `(a, n)`.

We merge it:

```
Before:

b a n a n a

After:

b [an] [an] a
```

Now the sequence is:

```
b an an a
```

The new token `an` becomes part of our vocabulary.

Next, count adjacent pairs again:

```
(b, an)
(an, an)
(an, a)
```

Suppose `(an, an)` wins.

Merge it:

```
b [anan] a
```

Next, `(b, anan)` and `(anan, a)` are candidates.

The algorithm continues until we reach our target vocabulary size or no adjacent pair remains.

Notice something important:

**Every merge creates a new token from two existing tokens.**

This is the foundation of BPE.
## **4. Why does BPE choose the most frequent pair?**

This is the most important reasoning behind the algorithm.

Imagine our corpus contains:

```
hug
pug
hugs
```

Represent it as characters:

```
h u g
p u g
h u g s
```

Count all adjacent pairs:

Pair

Frequency

(h, u)

2

(u, g)

3

(p, u)

1

(g, s)

1

The pair `(u, g)` occurs three times.

If we merge it:

```
hug  → h [ug]
pug  → p [ug]
hugs → h [ug] s
```

We have replaced three occurrences of two tokens with one token.

This is useful because frequently occurring combinations can be represented more efficiently.

Think of it this way:

If a particular combination appears repeatedly throughout your training corpus, creating a reusable token for that combination can reduce the number of tokens required to represent the text.

That is why BPE prioritizes frequency.
# **Part 2 — Mathematics behind BPE**
## **5. Frequency calculation**

Let's formalize what we just did.

Suppose a sequence of tokens is:

\[ S = [t_1,t_2,t_3,\ldots,t_n] \]

We want to calculate how frequently an adjacent pair \((a,b)\) occurs.

The frequency is:

\[ \boxed{ F(a,b)=\sum_{i=1}^{n-1} \mathbf{1}(t_i=a \land t_{i+1}=b) } \]

Here:

- \(F(a,b)\) = frequency of the pair.
- \(t_i\) = token at position \(i\).
- \(\mathbf{1}\) = indicator function.
- The indicator returns 1 when the condition is true and 0 otherwise.

In simple terms:

**Go through every adjacent position. If the two tokens match our pair, add 1.**
### **Example: **,`aaab`

Initially:

```
a a a b
```

Adjacent pairs:

```
(a, a)
(a, a)
(a, b)
```

Frequency:

\[ F(a,a)=2 \]

\[ F(a,b)=1 \]

Therefore, `(a, a)` wins.

After merging:

```
[aa] [aa] b
```

Notice that the original two occurrences of `(a,a)` overlap.

But replacement happens without overlap.

This distinction is extremely important:

- Frequency counting includes overlapping pairs.
- Replacement does not allow overlapping matches.

We'll implement this carefully in Python.
## **6. Why do we need byte-level BPE?**

Our interview question specifically says:

> Train a deterministic byte-pair encoding vocabulary from the UTF-8 bytes of the supplied strings.

This is slightly different from the character-level example.

Instead of starting with characters, we start with bytes.

Computers represent text using encoding systems such as UTF-8.

For example:

```
text = "A"
print(text.encode("utf-8"))
```

Output:

```
b'A'
```

The integer value of this byte is:

```
65
```

Now consider:

```
text = "é"
print(list(text.encode("utf-8")))
```

Output:

```
[195, 169]
```

Notice something interesting.

Although `é` is one Unicode character, its UTF-8 representation consists of two bytes.

This is why byte-level BPE is useful.
### **Initial vocabulary**

A byte can have any integer value between 0 and 255.

Therefore, our initial vocabulary contains exactly 256 tokens.

Token ID

Byte value

0

0

1

1

2

2

...

...

65

65

...

...

255

255

Each initial token represents one byte.

In Python, we don't actually need to create a dictionary containing all 256 tokens for this problem because the token ID of each initial byte is already its byte value.

For example:

```
text = "cat"

tokens = list(text.encode("utf-8"))

print(tokens)
```

Output:

```
[99, 97, 116]
```

Here:

- `99` represents `c`.
- `97` represents `a`.
- `116` represents `t`.

These are also their initial token IDs.

When we merge two tokens, we create a new token ID starting from 256.

For example:

```
(c, a) → token 256
```

The new token stores the combined byte sequence:

```
[99, 97]
```

This distinction is important:

- Token ID identifies a token.
- Byte values describe the actual content represented by that token.
## **7. How do we represent merged tokens?**

Suppose we have:

```
a = token 97
b = token 98
c = token 99
```

We merge:

```
(a, b) → 256
```

Our vocabulary now contains:

```
{
    256: [97, 98]
}
```

Now suppose we merge:

```
(256, 99) → 257
```

What should token 257 contain?

Token 256 already represents:

```
[97, 98]
```

Token 99 represents:

```
[99]
```

Therefore:

```
vocab[257] = [97, 98, 99]
```

Mathematically:

\[ B_{\text{new}} = B_{\text{left}} + B_{\text{right}} \]

Here, \(+\) means concatenation of byte sequences.

This is why we need to maintain the byte sequence for every newly created token.
## **8. Understanding deterministic BPE**

You might think:

"If two pairs have the same frequency, we can choose either one."

Not in this problem.

The question specifically requires deterministic behavior.

Deterministic means:

**Given the same input, the algorithm must always produce exactly the same merges and vocabulary.**

To guarantee that, the problem defines a tie-breaking rule.

When frequencies are equal:

1. Choose the pair whose left token has the lexicographically greater byte string.
2. If left byte strings are equal, choose the pair whose right token has the lexicographically greater byte string.
3. Never compare token IDs.
### **Example**

Suppose two pairs have equal frequencies:

```
Pair A: (a, b)
Pair B: (c, d)
```

Their byte representations are:

```
a = [97]
b = [98]

c = [99]
d = [100]
```

Compare the left tokens:

```
[97] vs [99]
```

Since:

\[ [99] &gt; [97] \]

Pair B wins.

Now consider:

```
Pair A: (a, b)
Pair B: (a, c)
```

Both left tokens are identical.

Therefore, compare the right tokens:

```
[98] vs [99]
```

Pair B wins.

In Python, lists support lexicographic comparison directly:

```
[99] &gt; [97]       # True
[97, 98] &gt; [97]   # True
```

We can use this property when implementing the tie-breaking rule.
# **Part 3 — Complete algorithm**
## **9. What exactly happens in each BPE round?**

Let's convert everything into an algorithm.
## **BPE training workflow**

1. **Convert corpus into UTF-8 bytes**

Each string becomes a list of integer byte values.
2. **Count adjacent token pairs**

Count every pair within each string, including overlapping occurrences.
3. **Find the most frequent pair**

If frequencies tie, apply the specified byte-string comparison.
4. **Create a new token**

Concatenate the byte sequences of the two selected tokens.
5. **Replace occurrences**

Replace matching adjacent pairs from left to right without overlap.
6. **Repeat**

Continue until the vocabulary reaches the requested size or no pair remains.
### **Important stopping condition**

The initial vocabulary already contains 256 tokens.

Therefore:

\[ \text{Number of merges} = \max(0,\text{vocab\_size}-256) \]

For example:

vocab_size

Maximum merges

100

0

256

0

257

1

258

2

259

3

300

44

We also stop if there are no adjacent pairs remaining.
# **Part 4 — Python implementation**

Now let's translate the theory into Python.

Before looking at the complete solution, understand the four main data structures we need.
## **10. Data structures required**

We need four things.
### **1. **,`sequences`

Stores the current token IDs for every string in the corpus.

```
corpus = ["abc", "abd"]
```

After UTF-8 conversion:

```
sequences = [
    [97, 98, 99],
    [97, 98, 100]
]
```

Why a list of lists?

Because we must never count or merge pairs across different strings.

For example:

```
["ab", "cd"]
```

Must remain:

```
[
    [97, 98],
    [99, 100]
]
```

We must never create a pair between `b` and `c`.
### **2. **,`token_bytes`

This dictionary stores the actual byte sequence represented by each token ID.

```
token_bytes = {
    97: [97],
    98: [98],
    99: [99],
    256: [98, 99]
}
```

Why do we need this?

Because when comparing pairs during a frequency tie, we compare their byte strings, not their token IDs.

It also helps us construct new tokens.
### **3. **,`vocab`

Stores only newly created tokens.

```
vocab = [
    [256, [98, 99]],
    [257, [97, 98, 99]]
]
```

Remember: initial tokens 0–255 must not be included in the returned vocabulary.
### **4. **,`merges`

Stores the history of every merge.

```
merges = [
    [98, 99, 256],
    [97, 256, 257]
]
```

Each entry means:

```
[left_token_id, right_token_id, new_token_id]
```

This is important because a BPE tokenizer needs to know the order in which merges were learned.
## **11. Step 1 — Convert strings into UTF-8 bytes**

Code:

```
sequences = [
    list(text.encode("utf-8"))
    for text in corpus
]
```

Let's understand each operation.

Consider:

```
corpus = ["cat", "car"]
```

First:

```
"cat".encode("utf-8")
```

Produces:

```
b'cat'
```

Then:

```
list(b'cat')
```

Produces:

```
[99, 97, 116]
```

Therefore:

```
sequences = [
    [99, 97, 116],
    [99, 97, 114]
]
```

Notice that we haven't performed any merging yet.

Every byte is still an individual token.
## **12. Step 2 — Count adjacent pairs**

This is where Python's `zip()` becomes useful.

Consider:

```
tokens = [97, 97, 97, 98]
```

We want:

```
(97, 97)
(97, 97)
(97, 98)
```

We can generate these pairs using:

```
pairs = zip(tokens, tokens[1:])
```

Let's understand why.

```
tokens
# [97, 97, 97, 98]

tokens[1:]
# [97, 97, 98]
```

Now:

```
list(zip(tokens, tokens[1:]))
```

Output:

```
[
    (97, 97),
    (97, 97),
    (97, 98)
]
```

This automatically counts overlapping pairs.

Now we need to count their frequencies.

We can use a normal dictionary:

```
pair_counts = {}

for left, right in pairs:
    pair = (left, right)

    pair_counts[pair] = pair_counts.get(pair, 0) + 1
```

Output:

```
{
    (97, 97): 2,
    (97, 98): 1
}
```

Why `.get(pair, 0)`?

It means:

- If the pair already exists, retrieve its current count.
- Otherwise, start with zero.
- Add one.
### **Counting across the entire corpus**

We repeat this process for every sequence:

```
pair_counts = {}

for sequence in sequences:
    for left, right in zip(sequence, sequence[1:]):
        pair = (left, right)

        pair_counts[pair] = pair_counts.get(pair, 0) + 1
```

Notice that `zip()` runs separately for each sequence.

This guarantees that pairs are never counted across string boundaries.
## **13. Step 3 — Find the winning pair**

We have the following frequency dictionary:

```
pair_counts = {
    (97, 98): 3,
    (99, 100): 3,
    (101, 102): 1
}
```

The most frequent pairs are:

```
(97, 98) → 3
(99, 100) → 3
```

Both have the same frequency.

We need to apply the tie-breaking rule.

Remember:

1. Compare the left token's byte sequence.
2. If equal, compare the right token's byte sequence.
3. Choose the lexicographically greater pair.

We can implement this using Python's `max()`:

```
best_pair = max(
    pair_counts,
    key=lambda pair: (
        pair_counts[pair],
        tuple(token_bytes[pair[0]]),
        tuple(token_bytes[pair[1]])
    )
)
```

Let's break this down.

The `max()` function selects the pair with the highest key.

For every pair, we construct:

```
(
    frequency,
    left_token_bytes,
    right_token_bytes
)
```

For example:

```
(
    3,
    (97,),
    (98,)
)
```

Python compares tuples from left to right.

First, it compares frequency.

If frequency is equal, it compares the left byte sequences.

If those are equal, it compares the right byte sequences.

This implements the exact deterministic tie-breaking rule.

**Important:** We never compare token IDs to break a tie.
## **14. Step 4 — Create the new token**

Suppose our winning pair is:

```
best_pair = (98, 99)
```

The left token represents:

```
token_bytes[98] = [98]
```

The right token represents:

```
token_bytes[99] = [99]
```

Our next token ID should be:

```
new_id = 256 + len(vocab)
```

Initially, `len(vocab)` is zero.

Therefore:

```
new_id = 256
```

Now combine the byte sequences:

```
new_bytes = (
    token_bytes[98] + token_bytes[99]
)
```

Output:

```
[98, 99]
```

Store the new token:

```
token_bytes[new_id] = new_bytes
```

And add it to the learned vocabulary:

```
vocab.append([new_id, new_bytes])
```

Finally, record the merge:

```
merges.append([
    best_pair[0],
    best_pair[1],
    new_id
])
```

At this point, we have created the new token, but we haven't replaced its occurrences in the corpus yet.

That's our next step.
## **15. Step 5 — Replace matching pairs without overlap**

This is probably the most important coding section.

Suppose our current sequence is:

```
tokens = [97, 97, 97, 98]
```

The winning pair is:

```
best_pair = (97, 97)
```

We want to replace it with token 256.

Expected result:

```
[256, 97, 98]
```

Why?

Original sequence:

```
a a a b
```

First two `a` characters merge:

```
[aa] a b
```

We cannot reuse the second `a` in another merge during this same replacement operation.

This is why we need a left-to-right scan.
### **Implementation**

```
new_sequence = []
i = 0

while i &lt; len(tokens):

    if (
        i + 1 &lt; len(tokens)
        and (tokens[i], tokens[i + 1]) == best_pair
    ):
        new_sequence.append(new_id)
        i += 2

    else:
        new_sequence.append(tokens[i])
        i += 1
```

Let's understand the logic.

**First condition:**

```
i + 1 &lt; len(tokens)
```

Checks whether a next token exists.

We don't want to access an index outside the list.

**Second condition:**

```
(tokens[i], tokens[i + 1]) == best_pair
```

Checks whether the current two adjacent tokens match the pair we want to merge.

**When a match occurs:**

```
new_sequence.append(new_id)
i += 2
```

We add the newly created token and skip both original tokens.

**When there is no match:**

```
new_sequence.append(tokens[i])
i += 1
```

We preserve the current token and move forward by one position.
### **Visual walkthrough**

**Original sequence**

**a**

Index 0

**a**

Index 1

**a**

Index 2

**b**

Index 3

Merge first two a's

**256**

aa

**a**

**b**

Final sequence: [256, 97, 98]

This approach ensures that replacement happens without overlap.
# **Part 5 — Complete Python solution**

Now let's combine everything.
## **16. Complete code**

```

def train_bpe(corpus: list[str], vocab_size: int) -&gt; dict:

    # Step 1: Convert every string into UTF-8 byte tokens
    sequences = [
        list(text.encode("utf-8"))
        for text in corpus
    ]

    # Step 2: Store the byte sequence represented by each token ID
    # Initial token IDs 0-255 represent individual bytes
    token_bytes = {
        i: [i] for i in range(256)
    }

    # Store only newly created tokens
    vocab = []

    # Store merge history
    merges = []

    # Step 3: Continue until target vocabulary size is reached
    while 256 + len(vocab) &lt; vocab_size:

        # Step 4: Count adjacent pairs across all sequences
        pair_counts = {}

        for sequence in sequences:

            for left, right in zip(sequence, sequence[1:]):

                pair = (left, right)

                pair_counts[pair] = pair_counts.get(pair, 0) + 1

        # Step 5: Stop if no adjacent pairs exist
        if not pair_counts:
            break

        # Step 6: Find the most frequent pair
        # Ties are resolved using lexicographically greater
        # left byte sequence, then right byte sequence.
        best_pair = max(
            pair_counts,
            key=lambda pair: (
                pair_counts[pair],
                tuple(token_bytes[pair[0]]),
                tuple(token_bytes[pair[1]])
            )
        )

        # Step 7: Create a new token ID
        new_id = 256 + len(vocab)

        # Combine the byte sequences of both tokens
        new_bytes = (
            token_bytes[best_pair[0]]
            + token_bytes[best_pair[1]]
        )

        # Store the new token
        token_bytes[new_id] = new_bytes

        # Record vocabulary entry
        vocab.append([new_id, new_bytes])

        # Record merge operation
        merges.append([
            best_pair[0],
            best_pair[1],
            new_id
        ])

        # Step 8: Replace matching pairs in every sequence
        for idx, sequence in enumerate(sequences):

            new_sequence = []
            i = 0

            while i &lt; len(sequence):

                if (
                    i + 1 &lt; len(sequence)
                    and (sequence[i], sequence[i + 1]) == best_pair
                ):
                    # Merge the matching pair
                    new_sequence.append(new_id)

                    # Skip both tokens to prevent overlapping merges
                    i += 2

                else:
                    # Preserve the original token
                    new_sequence.append(sequence[i])
                    i += 1

            # Update the sequence after replacement
            sequences[idx] = new_sequence

    # Step 9: Return exactly two keys
    return {
        "vocab": vocab,
        "merges": merges
    }

```
# **Part 6 — Dry run: Understand the entire execution**

Let's execute the code manually using the third example from your question.

```
corpus = ["abc"]
vocab_size = 1000
```
### **Initial state**

UTF-8 conversion:

```
sequences = [
    [97, 98, 99]
]
```

Initial token mapping:

```
97 → [97]
98 → [98]
99 → [99]
```

Our target is 1000, but we only have three bytes.

Let's start merging.
### **Round 1: Count pairs**

```
[97, 98, 99]
```

Adjacent pairs:

```
(97, 98)
(98, 99)
```

Frequencies:

```
{
    (97, 98): 1,
    (98, 99): 1
}
```

Both have equal frequencies.

Apply tie-breaking:

```
Left bytes of (97, 98) → [97]
Left bytes of (98, 99) → [98]
```

Since `[98]` is lexicographically greater, `(98, 99)` wins.

Create token:

```
new_id = 256
new_bytes = [98, 99]
```

Vocabulary:

```
[[256, [98, 99]]]
```

Merge history:

```
[[98, 99, 256]]
```

Replace the pair:

```
Before: [97, 98, 99]

After:  [97, 256]
```
### **Round 2: Count pairs again**

Now our sequence is:

```
[97, 256]
```

Only one adjacent pair exists:

```
(97, 256)
```

Frequency:

```
{
    (97, 256): 1
}
```

Create the next token:

```
new_id = 257
```

Combine byte sequences:

```
token_bytes[97]  = [97]
token_bytes[256] = [98, 99]
```

Therefore:

```
new_bytes = [97, 98, 99]
```

Replace:

```
[97, 256] → [257]
```

Now the sequence contains just one token.

There are no more adjacent pairs.

The algorithm stops even though the target vocabulary size is 1000.
### **Final output**

```
{
    "vocab": [
        [256, [98, 99]],
        [257, [97, 98, 99]]
    ],
    "merges": [
        [98, 99, 256],
        [97, 256, 257]
    ]
}
```

This matches the expected answer.
# **Part 8 — Interview preparation: Important observations**
## **17. Time and space complexity**

Let:

- \(N\) = total number of tokens across all corpus strings.
- \(V\) = number of merges performed.
- \(L\) = maximum token byte-sequence length.

For each round:

Operation

Complexity

Count adjacent pairs

\(O(N)\)

Find winning pair

\(O(P \cdot L)\) approximately

Replace matching pairs

\(O(N)\)

Store new token bytes

Depends on merged token length

Here, \(P\) is the number of distinct adjacent pairs.

Overall, a simplified upper-bound description is:

\[ O(V \cdot (N + P\cdot L)) \]

The actual cost can decrease as merging reduces sequence lengths.

Space complexity:

\[ O(N + V\cdot L) \]

This includes the token sequences and the byte sequences stored for learned vocabulary entries.
## **18. Common interview questions**

**Q1. Why do we count overlapping pairs but replace without overlap?**

Because frequency counting must capture every adjacent occurrence. But a single token cannot participate in two merges during the same replacement round.

**Q2. Why do we recalculate frequencies after every merge?**

Because merging changes the token sequences and therefore changes which adjacent pairs exist. New combinations can appear.

**Q3. Why do we use UTF-8 bytes instead of Unicode characters?**

UTF-8 byte-level tokenization provides a fixed initial vocabulary of 256 possible byte values and can represent arbitrary valid Unicode text without needing a separate initial token for every character.

**Q4. Why do we need **`token_bytes`**?**

Token IDs alone don't tell us the underlying byte sequence. We need that sequence to construct merged tokens and implement deterministic tie-breaking.

**Q5. Why don't we modify the original corpus?**

We create separate token sequences from the corpus. All merging happens on those sequences, preserving the supplied strings.

**Q6. Why does the algorithm stop before reaching vocab_size sometimes?**

If no sequence contains an adjacent pair, there is nothing left to merge.
## **19. The most important mental model**

Remember this entire algorithm as five operations:
## **BPE in five steps**

**1. Count**

Find how frequently adjacent pairs occur.

**2. Select**

Choose the most frequent pair, applying tie-breaking.

**3. Create**

Assign a new ID and concatenate byte sequences.

**4. Replace**

Merge matching occurrences from left to right without overlap.

**5. Repeat**

Recalculate frequencies and continue until stopping conditions are met.

**My recommendation:** Before memorizing the code, make sure you can independently explain why we need `sequences`, `pair_counts`, `token_bytes`, `vocab`, and `merges`. If you understand the purpose of these five structures, you understand most of the implementation.

The next useful exercise is to implement the solution yourself without looking at the complete code, then compare your implementation against the three supplied examples and an additional Unicode test case.