# **Apply Ranked BPE Merges — Beginner-Friendly Deep Dive**

This problem is the next step after **Train a Deterministic BPE Vocabulary**.

In the previous problem, we learned how to _train_ a BPE tokenizer by discovering which token pairs should be merged.

In this problem, we are given the merge rules already. Our job is to **use those rules to encode text and decode token IDs back into text**.

There are two functions to implement:

1. `encode()` — Convert text into token IDs by applying ordered BPE merge rules.
2. `decode()` — Convert token IDs back into the original text using a supplied vocabulary.

Let's understand the concepts first, then the mathematics, logic, and Python implementation.
# **Part 1 — Understanding the problem**
## **1. Where does this problem fit in an LLM?**

Remember the general process of how an LLM handles text:

**Input text**

`low`

**UTF-8 byte conversion**

`[108, 111, 119]`

**BPE encoding**

`[257]`

**Language model**

Processes numerical token IDs.

After the model generates token IDs, the reverse operation happens:

```
Token IDs → Byte sequences → UTF-8 decoding → Text
```

This is why we need both encoding and decoding.
## **2. Difference between the previous problem and this one**

Let's distinguish the two problems.

Previous problem

Current problem

Train a BPE vocabulary

Apply an existing BPE vocabulary

Discover frequent pairs

Follow supplied merge rules

Create new token IDs

Use existing token IDs

Maintain merge history

Read merge rules in order

Produce vocabulary and merges

Produce encoded IDs and decoded text

Think about it this way:

- Previous problem: Build the dictionary and instructions.
- Current problem: Use the dictionary and instructions.

We are no longer calculating pair frequencies.

We are no longer deciding which pair is the most frequent.

We simply follow the supplied merge rules in their specified order.
# **Part 2 — Understanding encoding**
## **3. What does encoding mean?**

Encoding converts a text string into a sequence of token IDs.

For example:

```
text = "low"
```

Initially, convert the text into UTF-8 bytes:

```
list(text.encode("utf-8"))
```

Output:

```
[108, 111, 119]
```

At this point, every byte is treated as an individual token.

Our goal is to apply the supplied merge rules and reduce the number of tokens.

Suppose we receive:

```
merges = [
    [108, 111, 256],
    [256, 119, 257]
]
```

Each merge contains three values:

```
[left_token_id, right_token_id, new_token_id]
```

Let's understand these rules.
### **Rule 1**

```
[108, 111, 256]
```

Means:

```
108 + 111 → 256
```

Or, using characters:

```
l + o → lo
```
### **Rule 2**

```
[256, 119, 257]
```

Means:

```
256 + 119 → 257
```

Or:

```
lo + w → low
```

Notice that the second rule uses token 256, which was created by the first rule.

This is why the order of the merge rules matters.
## **4. How does ranked merging work?**

The problem says:

> Apply each rule once in list order, replacing all non-overlapping matches from left to right.

There are three important things to understand here.
### **A. Apply rules in list order**

Consider:

```
merges = [
    [108, 111, 256],
    [256, 119, 257]
]
```

First, apply:

```
108 + 111 → 256
```

Then apply:

```
256 + 119 → 257
```

If we reverse the rules, the result can change.

Why?

Because token 256 doesn't exist in the initial byte sequence. It becomes available only after the first rule.
### **B. Each rule is applied once**

Suppose:

```
tokens = [97, 97, 97, 97]
```

And the only rule is:

```
[97, 97, 256]
```

We replace all non-overlapping occurrences:

```
Before:

a a a a

After:

[aa] [aa]
```

Result:

```
[256, 256]
```

We don't repeatedly apply the same rule to newly created tokens.

For example, the same rule doesn't automatically turn token 256 into another token.

Only the next supplied rule can do that.
### **C. Replace matches from left to right without overlap**

Consider:

```
tokens = [97, 97, 97]
```

Rule:

```
[97, 97, 256]
```

The possible overlapping pairs are:

```
Position 0: (97, 97)
Position 1: (97, 97)
```

But both cannot be merged because they share the middle token.

We scan from left to right:

```
a a a
|---|
Merge first two.
```

Result:

```
[aa] a
```

Python representation:

```
[256, 97]
```

This is exactly the same non-overlapping replacement logic we used in the previous problem.
# **Part 3 — Mathematics behind ranked BPE**
## **5. Representing a merge rule mathematically**

A merge rule at position \(k\) can be represented as:

\[ (l_k,r_k)\rightarrow n_k \]

Where:

- \(l_k\): Left token ID.
- \(r_k\): Right token ID.
- \(n_k\): New token ID.
- \(k\): Position or rank of the rule.

Suppose:

\[ R_1=(108,111)\rightarrow256 \]

\[ R_2=(256,119)\rightarrow257 \]

Initial sequence:

\[ S_0=[108,111,119] \]

After applying the first rule:

\[ S_1=[256,119] \]

After applying the second rule:

\[ S_2=[257] \]

Therefore:

\[ \boxed{S_0 \xrightarrow{R_1} S_1 \xrightarrow{R_2} S_2} \]

The final encoded result is:

```
[257]
```
## **6. Why does merge order matter mathematically?**

Merge operations are generally not commutative.

In simple terms:

\[ R_1(R_2(S)) \neq R_2(R_1(S)) \]

Consider the same example:

```
text = "low"
```

Initial sequence:

```
[108, 111, 119]
```

Correct order:

```
Rule 1: (108, 111) → 256

[108, 111, 119]
       ↓
[256, 119]

Rule 2: (256, 119) → 257

[256, 119]
       ↓
[257]
```

Reversed order:

```
Rule 2: (256, 119) → 257

[108, 111, 119]
```

Nothing happens because token 256 doesn't exist.

Then:

```
Rule 1: (108, 111) → 256

[256, 119]
```

Final result:

```
[256, 119]
```

The results are different.

This is why we must never sort the merge rules or choose them based on frequency during encoding.

**The position of a rule in the supplied list determines its priority.**
# **Part 4 — Understanding the decoding process**
## **7. What does decoding mean?**

Encoding converts text into token IDs.

Decoding does the opposite.

Suppose we receive:

```
ids = [257]
```

And the vocabulary is:

```
vocab = {
    256: [108, 111],
    257: [108, 111, 119]
}
```

What does this mean?

Our vocabulary tells us:

```
256 → [108, 111]     → "lo"
257 → [108, 111, 119] → "low"
```

Therefore, when we receive:

```
ids = [257]
```

We look up token 257:

```
vocab[257]
```

Output:

```
[108, 111, 119]
```

Now convert these bytes back into text.

```
bytes([108, 111, 119]).decode("utf-8")
```

Output:

```
low
```

That's decoding.
## **8. Why do we concatenate bytes before decoding?**

This is a particularly important detail in the question.

It says:

> Decoding concatenates the vocabulary bytes in token order before interpreting the complete sequence as UTF-8.

Why?

Because a single Unicode character can occupy multiple UTF-8 bytes.

Consider:

```
text = "é"
```

Its UTF-8 representation is:

```
[195, 169]
```

Suppose the vocabulary contains:

```
vocab = {
    256: [195],
    257: [169]
}
```

And the input IDs are:

```
ids = [256, 257]
```

We must reconstruct the complete byte sequence:

```
[195] + [169]
```

Result:

```
[195, 169]
```

Then decode:

```
bytes([195, 169]).decode("utf-8")
```

Output:

```
é
```

Notice that neither `[195]` nor `[169]` is independently a complete UTF-8 character.

Therefore, this approach is incorrect:

```
for token_id in ids:
    print(bytes(vocab[token_id]).decode("utf-8"))
```

It attempts to decode each token separately.

Instead, we must:

1. Look up every token's bytes.
2. Concatenate all byte sequences in their original order.
3. Decode the complete byte sequence once.

This is one of the most important requirements in the problem.
# **Part 5 — Python implementation**

Now that we understand both operations, let's implement them.
## **9. Implementing **,`encode()`

We already know the first step:

Convert the text into UTF-8 byte IDs.

```
tokens = list(text.encode("utf-8"))
```

For:

```
text = "low"
```

We get:

```
[108, 111, 119]
```

Now iterate through the merge rules.

```
for left, right, new_id in merges:
```

For each rule, we scan the current token sequence from left to right.

We use:

- `new_tokens`: Stores the updated sequence.
- `i`: Tracks the current position.
- `while`: Allows us to skip two positions when a merge occurs.

The replacement logic is:

```
new_tokens = []
i = 0

while i &lt; len(tokens):

    if (
        i + 1 &lt; len(tokens)
        and tokens[i] == left
        and tokens[i + 1] == right
    ):
        new_tokens.append(new_id)
        i += 2

    else:
        new_tokens.append(tokens[i])
        i += 1
```

Let's understand the conditions.

**Condition 1:**

```
i + 1 &lt; len(tokens)
```

Checks whether a next token exists.

**Condition 2:**

```
tokens[i] == left
and tokens[i + 1] == right
```

Checks whether the current adjacent tokens match our merge rule.

If both conditions are true:

```
new_tokens.append(new_id)
i += 2
```

We replace the two tokens with the new token ID and skip both original tokens.

Otherwise:

```
new_tokens.append(tokens[i])
i += 1
```

We preserve the current token and move to the next position.

Once the entire sequence has been scanned:

```
tokens = new_tokens
```

This is important!

The updated sequence becomes the input for the next merge rule.
### **Complete encode function**

```

def encode(text: str, merges: list[list[int]]) -&gt; list[int]:
    """
    Returns token IDs after applying the ordered merge rules.
    """

    # Step 1: Convert text into UTF-8 byte IDs
    tokens = list(text.encode("utf-8"))

    # Step 2: Apply each merge rule in the supplied order
    for left, right, new_id in merges:

        new_tokens = []
        i = 0

        # Step 3: Scan tokens from left to right
        while i &lt; len(tokens):

            # Check whether the current pair matches
            if (
                i + 1 &lt; len(tokens)
                and tokens[i] == left
                and tokens[i + 1] == right
            ):

                # Replace both tokens with the new token
                new_tokens.append(new_id)

                # Skip both original tokens
                i += 2

            else:
                # Preserve the current token
                new_tokens.append(tokens[i])
                i += 1

        # Step 4: Update tokens for the next rule
        tokens = new_tokens

    return tokens

```
## **10. Implementing **,`decode()`

Decoding is simpler than encoding.

We receive:

```
ids = [256, 257]
```

And:

```
vocab = {
    256: [97, 98],
    257: [99, 100]
}
```

We need to retrieve the bytes for each ID.

First, create an empty byte collection:

```
result = bytearray()
```

Why `bytearray`?

Because it is a mutable sequence of bytes.

We can efficiently append or extend it.

Now iterate through the IDs:

```
for token_id in ids:
    result.extend(vocab[token_id])
```

Let's see what happens.

Initially:

```
result = bytearray()
```

After token 256:

```
result = bytearray([97, 98])
```

After token 257:

```
result = bytearray([97, 98, 99, 100])
```

Now convert it into normal bytes:

```
bytes(result)
```

Finally, decode:

```
bytes(result).decode("utf-8")
```

Output:

```
abcd
```
### **Why use **,`extend()`,** instead of **,`append()`,**?**

This is a common Python interview question.

Suppose:

```
result = bytearray()
```

And:

```
result.extend([97, 98])
```

Output:

```
bytearray(b'ab')
```

But:

```
result.append(97)
```

Adds only one byte.

We need to add an entire list of byte values for each token, so `extend()` is appropriate.
### **Complete decode function**

```

def decode(ids: list[int], vocab: dict[int, list[int]]) -&gt; str:
    """
    Returns the text reconstructed from the token bytes.
    """

    # Step 1: Create an empty byte sequence
    result = bytearray()

    # Step 2: Retrieve bytes for every token ID
    for token_id in ids:
        result.extend(vocab[token_id])

    # Step 3: Convert the complete byte sequence into UTF-8 text
    return bytes(result).decode("utf-8")

```
# **Part 6 — Complete dry run**
## **11. Encoding example: **,`"low"`

Input:

```
text = "low"

merges = [
    [108, 111, 256],
    [256, 119, 257]
]
```

INITIAL CONVERSION

```
tokens = [108, 111, 119]
```

RULE 1

```
left = 108
right = 111
new_id = 256
```

Scan:

Index

Current token

Action

0

108, 111

Merge into 256

2

119

Preserve

Result:

```
tokens = [256, 119]
```

RULE 2

```
left = 256
right = 119
new_id = 257
```

Scan:

Index

Current token

Action

0

256, 119

Merge into 257

Result:

```
tokens = [257]
```

Final encoded result

```
[257]
```
## **12. Encoding example: **,`"aaa"`

Input:

```
text = "aaa"

merges = [
    [97, 97, 256]
]
```

Initial conversion:

```
[97, 97, 97]
```

We have one merge rule:

```
97 + 97 → 256
```

Scan:

Index

Tokens

Action

0

97, 97

Merge into 256

2

97

Preserve

Final result:

```
[256, 97]
```

Notice that we didn't merge the last two `97` tokens because the first merge already consumed the middle token.
## **13. Decoding example**

Input:

```
ids = [257]

vocab = {
    256: [108, 111],
    257: [108, 111, 119]
}
```

Step 1:

```
result = bytearray()
```

Step 2:

```
result.extend(vocab[257])
```

Result:

```
bytearray([108, 111, 119])
```

Step 3:

```
bytes(result).decode("utf-8")
```

Final output:

```
low
```
# **Part 7 — Important edge cases**

Before considering the implementation complete, let's understand the edge cases mentioned in the constraints.
## **14. Empty text**

Input:

```
text = ""
merges = [[97, 97, 256]]
```

UTF-8 conversion:

```
[]
```

There are no tokens to merge.

Output:

```
[]
```

Our implementation handles this automatically.
## **15. Empty merge rules**

Input:

```
text = "hello"
merges = []
```

There are no merge operations.

Output:

```
[104, 101, 108, 108, 111]
```

The original byte IDs are returned.
## **16. Empty IDs during decoding**

Input:

```
ids = []
vocab = {}
```

Our bytearray remains empty.

Output:

```
""
```

No special handling is required.
## **17. Empty byte lists in vocabulary**

Consider:

```
ids = [256]

vocab = {
    256: []
}
```

The token represents an empty byte sequence.

After extending:

```
result = bytearray()
```

Decoding produces:

```
""
```

This is also handled automatically.
## **18. Unicode characters**

Consider:

```
text = "😊"
```

UTF-8 conversion produces:

```
[240, 159, 152, 138]
```

Encoding works on these bytes just like any other sequence.

During decoding, we reconstruct the complete byte sequence before interpreting it as UTF-8.

Therefore, our implementation also handles Unicode correctly.
# **Part 8 — Complexity analysis**

Let:

- \(N\) = number of UTF-8 bytes in the input text.
- \(M\) = number of supplied merge rules.
- \(T\) = number of token IDs being decoded.
- \(B\) = total number of bytes represented by those IDs.
### **Encoding**

For each merge rule, we scan the current token sequence.

Each scan takes at most O(N)

For \(M\) rules:

O(M * N)

Space complexity:

O(N)

We create a new token list during each rule application.
### **Decoding**

We visit every supplied token ID and append its byte sequence.

Time complexity:

O(T+B)
Space complexity:

O(B)

The output string also requires memory proportional to the decoded text size.
# **Part 9 — Common mistakes to avoid**



Sorting merge rules. -Their supplied order determines the result.


Applying the same rule repeatedly-Each rule must be applied exactly once.


Using overlapping replacement-Tokens cannot participate in two merges in the same pass.


Forgetting `tokens = new_tokens`-Later rules won't see previously created tokens.


Decoding each token separately-UTF-8 characters can span multiple tokens.


Using `append()` for byte lists -It adds one element instead of extending with all bytes.


Modifying `merges` or `vocab-`The supplied inputs must remain unchanged.
# **Part 10 — Interview knowledge check**

Let's test whether you understand the logic rather than just the code.

**Ranked BPE quiz**

6/6 answered

**1. Given tokens [97, 97, 97, 97] and rule [97, 97, 256], what is the result?**

[256, 256]

[256, 97, 97]

[256, 97]

Incorrect — [256, 256]

The first two and last two tokens are separate non-overlapping matches.

**2. Why do we update tokens = new_tokens after every rule?**

To sort token IDs

So the next rule can use tokens created by earlier rules

To remove duplicate tokens

Incorrect — So the next rule can use tokens created by earlier rules

Later rules can depend on token IDs produced by earlier rules.

**3. If we reverse the merge rules, will the output always remain the same?**

Yes

No

Correct

Merge rules are order-dependent. A later rule might require a token created by an earlier rule.

**4. Why do we use bytearray.extend() during decoding?**

To concatenate all bytes represented by a token

To sort the vocabulary

To convert token IDs into integers

Correct

extend() adds all byte values from the token's byte list.

**5. Why do we decode the complete byte sequence only once?**

It is faster in every situation

A UTF-8 character can span multiple tokens

Token IDs cannot be decoded individually

Correct

Individual token byte sequences may not form valid UTF-8 on their own.

**6. What should encode('', merges) return?**

None

[0]

[]

Correct

An empty string produces an empty UTF-8 byte sequence.

**Your score: 4/6**

Retry quiz
# **Part 11 — Final revision notes**

These are the things I want you to remember for an interview.



Encoding

Text → UTF-8 bytes → token IDs


Decoding

Token IDs → bytes → UTF-8 text


Merge order

Always follow supplied list order


Replacement

Left to right, without overlap


Rule application

Each rule exactly once


Intermediate tokens

Later rules can use them


Decoding

Concatenate all bytes before decoding


`extend()`

Add all elements of a byte list


`bytearray()`

Mutable collection of bytes
## **Connection between the two BPE problems**

You have now covered two important parts of BPE:

Problem 1

**Train a Deterministic BPE Vocabulary**

You learned how to discover merge rules from a corpus using pair frequencies and deterministic tie-breaking.

Output: Vocabulary + Merge history

Problem 2

**Apply Ranked BPE Merges**

You learned how to apply existing merge rules to encode text and reconstruct text from token IDs.

Output: Encoded token IDs / Decoded text



PYTHON CODE:


def encode(text: str, merges: list[list[int]]) -&gt; list[int]:

    """

    Convert text into token IDs by applying ranked BPE merge rules.

    """

    # Step 1: Convert text into UTF-8 byte IDs

    tokens = list(text.encode("utf-8"))

    # Step 2: Apply merge rules in their supplied order

    for left, right, new_id in merges:

        new_tokens = []

        i = 0

        # Step 3: Scan the current tokens from left to right

        while i &lt; len(tokens):

            # Check whether two adjacent tokens match the rule

            if (

                i + 1 &lt; len(tokens)

                and tokens[i] == left

                and tokens[i + 1] == right

            ):

                # Replace the matching pair with the new token

                new_tokens.append(new_id)

                # Skip both original tokens (no overlapping merges)

                i += 2

            else:

                # Preserve the current token

                new_tokens.append(tokens[i])

                i += 1

        # Step 4: Update tokens for the next merge rule

        tokens = new_tokens

    return tokens

def decode(ids: list[int], vocab: dict[int, list[int]]) -&gt; str:

    """

    Convert token IDs back into text using the supplied byte vocabulary.

    """

    # Step 1: Create an empty byte sequence

    result = bytearray()

    # Step 2: Retrieve and concatenate bytes for each token ID

    for token_id in ids:

        result.extend(vocab[token_id])

    # Step 3: Decode the complete byte sequence as UTF-8

    return bytes(result).decode("utf-8")

# --------------------------------------------------

# TEST CASE 1: Basic encoding

# --------------------------------------------------

text = "low"

merges = [

    [108, 111, 256],

    [256, 119, 257]

]

print("Encoding:", encode(text, merges))

# --------------------------------------------------

# TEST CASE 2: Basic decoding

# --------------------------------------------------

ids = [257]

vocab = {

    256: [108, 111],

    257: [108, 111, 119]

}

print("Decoding:", decode(ids, vocab))

# --------------------------------------------------

# TEST CASE 3: Overlapping pairs

# --------------------------------------------------

text = "aaa"

merges = [

    [97, 97, 256]

]

print("Overlapping:", encode(text, merges))

# --------------------------------------------------

# TEST CASE 4: Empty text

# --------------------------------------------------

print("Empty encoding:", encode("", [[97, 97, 256]]))

# --------------------------------------------------

# TEST CASE 5: No merge rules

# --------------------------------------------------

print("No merges:", encode("hello", []))

# --------------------------------------------------

# TEST CASE 6: Unicode encoding and decoding

# --------------------------------------------------

text = "😊"

encoded = encode(text, [])

unicode_vocab = {

    240: [240],

    159: [159],

    152: [152],

    138: [138]

}

print("Unicode encoding:", encoded)

print("Unicode decoding:", decode(encoded, unicode_vocab))