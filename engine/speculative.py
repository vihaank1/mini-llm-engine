import torch

def validate(model, ids, n):
    if (
        model.training
        or ids.ndim != 2
        or ids.size(0) != 1
        or type(n) is not int
        or n < 0
        or not 1 <= ids.size(1) <= model.block_size - n
    ):
        raise ValueError(
            'Use eval mode, one int64 prompt, and a fitting token budget'
        )
    
@torch.inference_mode()
def greedy(model, ids, n, cached=False):
    validate(model, ids, n)
    past, pending = None, ids

    for _ in range(n):
        if cached:
            from cache.verify_block import verify_block
            scores, past = verify_block(model, pending, past)
        else:
            scores=model(ids)

        pending=scores[:, -1].argmax(-1, keepdim=True)
        ids=torch.cat((ids, pending), dim=1)

    return ids


@torch.inference_mode()
def speculate(target, draft, ids, n, width=3, cached=False):
    validate(target, ids, n)
    validate(draft, ids, n)
    if type(width) is not int or width < 1:
        raise ValueError('width should be positive')
    if cached:
        from cache.verify_block import verify_block

    pending, past=ids, None
    rounds=[]

    while n:
        count=min(width, n)

        # Draft proposes up to count tokens, one by one
        trial=ids
        for _ in range(count):
            guess=draft(trial)[:, -1].argmax(-1, keepdim=True)
            trial = torch.cat((trial, guess), dim=1)

        proposals = trial[:, -count:]
        # Target verifies the entire proposal block in one call
        if cached:
            block=torch.cat((pending, proposals), dim=1)
            scores, extended=verify_block(target, block, past)
        else:
            scores=target(trial)

        predictions=scores[:, -(count+1):].argmax(-1)
        misses = (predictions[:, :count] != proposals).nonzero()
        accepted = int(misses[0,1]) if misses.numel() else count
        rounds.append((count, accepted))

        # Commit the matching prefix
        ids=torch.cat((ids, proposals[:, :accepted]), dim=1)
        n -= accepted
        keep=ids.size(1)

        # At a mismatch this is the correction. After full acceptance, this is the bonus token. Both come from target
        if n:
            pending=predictions[:, accepted:accepted+1]
            ids=torch.cat((ids, pending), dim=1)
            n -= 1

        if cached and n:
            past = [
                [(k[:, :keep], v[:, :keep]) for k, v in layer]
                for layer in extended
            ]
            
    return ids, rounds 

