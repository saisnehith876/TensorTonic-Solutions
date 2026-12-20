
def train_bpe(corpus: list[str], vocab_size: int) -> dict:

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
    while 256 + len(vocab) < vocab_size:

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

            while i < len(sequence):

                if (
                    i + 1 < len(sequence)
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
