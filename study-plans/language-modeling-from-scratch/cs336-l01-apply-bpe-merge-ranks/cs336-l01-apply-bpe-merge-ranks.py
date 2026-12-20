
def encode(text: str, merges: list[list[int]]) -> list[int]:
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
        while i < len(tokens):

            # Check whether two adjacent tokens match the rule
            if (
                i + 1 < len(tokens)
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


def decode(ids: list[int], vocab: dict[int, list[int]]) -> str:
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


