"""Pure index contract for one steady-state attention candidate (no Torch)."""


def packed_token_indices(mask, block_size):
    """Stable physical-order packing, matching upstream full-block argsort."""
    if block_size <= 0 or len(mask) % block_size:
        raise ValueError('Unaligned KV mask')
    blocks = []
    for first in range(0, len(mask), block_size):
        values = mask[first:first + block_size]
        if any(values) != all(values):
            raise ValueError('Partial blocks are outside this candidate')
        if all(values):
            blocks.append(first // block_size)
    return [b * block_size + i for b in blocks for i in range(block_size)]


def steady_token_count(capacity, tokens_per_frame, global_write_step):
    """Only the pinned local16/global128,dilation8 cache is supported."""
    if type(global_write_step) is not bool:
        raise TypeError('Host phase must be a concrete bool')
    if tokens_per_frame <= 0:
        raise ValueError('Invalid frame size')
    if capacity == 17 * tokens_per_frame:
        return 16 * tokens_per_frame
    if capacity == 129 * tokens_per_frame:
        return (16 if global_write_step else 17) * tokens_per_frame
    raise ValueError('Unqualified cache layout')


def validate_selected(mask, selected, expected_count=None):
    """Independently require exactly the allowed physical tokens in order."""
    allowed = [i for i, flag in enumerate(mask) if flag]
    if selected != allowed:
        raise ValueError('Packing changed the visible KV set/order')
    if expected_count is not None and len(selected) != expected_count:
        raise ValueError('Steady-state activation before cache population')
    return True
