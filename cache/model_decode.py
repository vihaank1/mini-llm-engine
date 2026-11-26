from .verify_block import verify_block


def prefill(model, ids):
    if ids.ndim != 2 or ids.size(0) == 0 or not 1 <= ids.size(1) <= model.block_size:
        raise ValueError("Expected nonempty prompts within the context window")
    scores, layers = verify_block(model, ids, None)
    return scores[:, -1:], layers


def decode(model, token, layers):
    key = layers[0][0][0]
    if token.shape != (key.size(0), 1) or key.size(1) >= model.block_size:
        raise ValueError("Expected one new token per row within the context window")
    return verify_block(model, token, layers)
