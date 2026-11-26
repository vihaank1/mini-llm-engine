def greedy(scores):
    """Choose a token from [batch, vocabulary] and return [batch, 1]."""
    if scores.ndim != 2:
        raise ValueError("Expected [batch, vocabulary] scores")
    return scores.argmax(dim=-1, keepdim=True)
