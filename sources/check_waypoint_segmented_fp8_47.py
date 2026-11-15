"""CPU lifecycle under compact32 global /16 local storage, plus full P8 routing."""
import contextlib
import io
import json

import torch
import check_waypoint_progressive_pool_20 as lifecycle
import check_waypoint_complete_p8_32 as schedule


class CompactLayer:
    def __init__(self, j):
        self.pinned_dilation = 8 if j % 4 == 3 else 1
        self.num_buckets = 32 if self.pinned_dilation == 8 else 16
        self.tpf = 2
        self.L = self.num_buckets * self.tpf
        self.kv = torch.arange(2 * (self.L + self.tpf), dtype=torch.float32).reshape(2, 1, 1, -1, 1) + j * 1000
        self.written = torch.ones(self.L, dtype=torch.bool)
        self._mask_written = torch.zeros(self.L + self.tpf, dtype=torch.bool)


def main():
    assert not torch.cuda.is_initialized()
    original = lifecycle.Layer
    lifecycle.Layer = CompactLayer
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            lifecycle.main()
        life = json.loads(out.getvalue())
    finally:
        lifecycle.Layer = original
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        schedule.main()
    route = json.loads(out.getvalue())
    assert life['status'] == 'passed_CPU_progressive_lifecycle20'
    assert route['status'] == 'passed_complete_P8_schedule32'
    print(json.dumps(dict(status='passed_segmented47_CPU_contract',
        global_buckets=32, local_buckets=16, lifecycle=life, schedule=route,
        CUDA_initialized=False, scope='Actual lifecycle/routing methods with small CPU tensors; no FP8 numerical or GPU performance claim.'), indent=2))


if __name__ == '__main__':
    main()
