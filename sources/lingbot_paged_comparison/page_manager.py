"""Run the installed vLLM CPU page manager in its own dependency environment."""
import pickle
import sys

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import FullAttentionSpec
import torch
import vllm

TOKENS = 1560
WINDOW = 12
PAGE_SIZE = 16
PAGES = 1 + (WINDOW + 2) * ((TOKENS + PAGE_SIZE - 1) // PAGE_SIZE)
# Restrict the pool to the active local window. The read-only sink stays shared.
class VideoWindow:
    def __init__(self):
        self.pool = BlockPool(PAGES, True, PAGE_SIZE)
        spec = FullAttentionSpec(block_size=PAGE_SIZE, num_kv_heads=12,
                                 head_size=128, dtype=torch.bfloat16)
        self.manager = FullAttentionManager(kv_cache_spec=spec, block_pool=self.pool,
            enable_caching=True, kv_cache_group_id=0, scheduler_block_size=PAGE_SIZE)
        self.parent, self.child = 'parent', 'candidate'
        self.end = WINDOW * TOKENS
        self.manager.allocate_new_blocks(self.parent, self.end, self.end)
        self.pending = False

    def table(self, name, start, end):
        entries = self.manager.req_to_blocks[name][start // PAGE_SIZE:(end + PAGE_SIZE - 1) // PAGE_SIZE]
        assert entries and all(not b.is_null and b.ref_cnt >= 1 for b in entries)
        return start % PAGE_SIZE, [b.block_id for b in entries]

    def begin(self):
        assert not self.pending
        m = self.manager
        m.add_local_computed_blocks(self.child, m.req_to_blocks[self.parent], self.end, 0)
        stop = self.end + TOKENS
        m.allocate_new_blocks(self.child, stop, stop)
        pairs = m.take_pending_cow_copies()
        assert len(pairs) == int(bool(self.end % PAGE_SIZE))
        self.copied = pairs
        self.pending = True
        start = stop - WINDOW * TOKENS
        return self.table(self.child, start, stop), [(a.block_id,b.block_id) for a,b in pairs]

    def finish(self, keep):
        assert self.pending
        # Worker uses one CUDA stream for all copies, reads and subsequent writes.
        for a,b in self.copied:
            self.pool.free_blocks([a,b])
        if keep:
            self.manager.free(self.parent)
            self.parent, self.child = self.child, self.parent
            self.end += TOKENS
            blocks = self.manager.req_to_blocks[self.parent]
            for i in range((self.end - WINDOW * TOKENS) // PAGE_SIZE):
                if not blocks[i].is_null:
                    self.pool.free_blocks([blocks[i]])
                    blocks[i] = self.pool.null_block
        else:
            self.manager.free(self.child)
        self.pending = False
        return None

def main():
    # vLLM can emit informational lines on stdout; reserve a separate pipe for replies.
    import os
    out = os.fdopen(int(sys.argv[1]), 'wb')
    inp = sys.stdin.buffer
    window = None
    while True:
        try:
            op, arg = pickle.load(inp)
        except EOFError:
            return
        if op == 'reset':
            window = VideoWindow()
            reply = (vllm.__version__, PAGES, window.table(window.parent,0,window.end))
        elif op == 'start':
            reply = window.begin()
        elif op == 'finish':
            reply = window.finish(arg)
        elif op == 'ping':
            reply = None
        elif op == 'end':
            return
        else:
            raise ValueError(op)
        pickle.dump(reply,out,protocol=5)
        out.flush()

if __name__ == '__main__':
    main()
