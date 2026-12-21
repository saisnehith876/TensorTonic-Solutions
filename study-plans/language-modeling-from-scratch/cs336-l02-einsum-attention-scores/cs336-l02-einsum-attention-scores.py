import torch

def attention_scores(q: torch.Tensor, k: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns scores of shape (batch, heads, query_length, key_length).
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
    scores = torch.einsum("bhid,bhjd->bhij", q, k)

    # Step 6: Scale the scores
    scores = scores / (d_h ** 0.5)

    return scores

