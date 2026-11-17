"""Remote-host parent snapshot for diagnostic same-state model comparisons.

This deliberately copies full cache storages to CPU. It is a qualification
oracle, never an application optimization, timing baseline, or TideKV cost.
Original GPU tensor objects, addresses, views and aliases are preserved.
"""
from types import SimpleNamespace
import torch
from lingbot_candidate_checkpoint_01 import MutableTreeSnapshot


class HostTreeSnapshot(MutableTreeSnapshot):
    def capture(self, value):
        if isinstance(value, SimpleNamespace):
            if id(value) in self.seen:
                return
            self.seen.add(id(value))
            contents = dict(vars(value))
            self.containers.append(('object', value, contents))
            for item in contents.values():
                self.capture(item)
            return
        if not isinstance(value, torch.Tensor):
            return super().capture(value)
        if id(value) in self.seen:
            return
        self.seen.add(id(value))
        assert value.layout == torch.strided
        storage = value.untyped_storage()
        key = (value.device, storage._cdata)
        if key not in self.storages:
            raw = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
                storage, 0, (storage.nbytes(),), (1,))
            saved = raw.to(device='cpu', copy=True)
            assert saved.device.type == 'cpu'
            self.storages[key] = (raw, saved)
            self.bytes += saved.numel()
        self.tensors.append((value, self.tensor_identity(value)))


class HostParentReference:
    @torch.no_grad()
    def __init__(self, pipeline, cache, method):
        assert method.active is None and not method.audit_teacher
        self.method = method
        self.rng = pipeline.diffusion_model.rng
        self.rng_state = self.rng.get_state().clone()
        self.fields = {name: getattr(method, name) for name in
                       ['history', 'reference', 'last_clean', 'last_cache', 'rows']}
        self.tree = HostTreeSnapshot([cache, self.fields])
        self.host_bytes = self.tree.bytes + self.rng_state.numel()*self.rng_state.element_size()
        self.live = True

    @torch.no_grad()
    def restore(self):
        assert self.live and self.method.active is None
        self.tree.restore()
        for name, value in self.fields.items():
            setattr(self.method, name, value)
        self.rng.set_state(self.rng_state)

    def release(self):
        assert self.live
        self.tree.release()
        self.fields.clear()
        self.rng_state = None
        self.live = False


def cpu_checks():
    import chunk_retry_harness_95 as h
    from lingbot_candidate_checkpoint_01 import cache_digest
    torch.set_num_threads(1)
    result = []
    for frames in [1, 4]:
        h.FRAMES = frames
        h.TOKENS = frames*4
        h.BOOTSTRAP = (18+frames-1)//frames
        torch.manual_seed(95)
        h.DECODER = h.MemBlock(8, 8, torch.nn.ReLU()).eval()
        p, c, m = h.bootstrap()
        parent = HostParentReference(p, c, m)
        before = cache_digest(c)
        rng = p.diffusion_model.rng.get_state().clone()
        for repeat in range(3):
            h.generate(p, c, m, h.BOOTSTRAP, angle=.1+.05*repeat)
            h.finalize(c, h.BOOTSTRAP)
            parent.restore()
            assert before == cache_digest(c)
            assert torch.equal(rng, p.diffusion_model.rng.get_state())
            output = h.generate(p, c, m, h.BOOTSTRAP, angle=0.)
            h.finalize(c, h.BOOTSTRAP)
            digest = cache_digest(c)
            if repeat == 0:
                reference, expected_digest = output, digest
            else:
                assert h.equal_pair(reference, output) and digest == expected_digest
            parent.restore()
        result.append(dict(frames=frames, restores=6, host_bytes=parent.host_bytes))
        parent.release()
    # Distinct overlapping views must be backed up once and restored in place.
    storage = torch.arange(16, dtype=torch.float32)
    left, right = storage[:12], storage[4:]
    snapshot = HostTreeSnapshot([left, right])
    assert snapshot.bytes == storage.numel()*storage.element_size()
    storage.fill_(float('nan'))
    snapshot.restore()
    assert torch.equal(storage, torch.arange(16, dtype=torch.float32))
    snapshot.release()
    assert not torch.cuda.is_initialized()
    return dict(status='passed_host_parent_CPU', GPU_used=False, cases=result,
                overlapping_views_backed_once=True, application_optimization=False)


if __name__ == '__main__':
    import json
    with torch.no_grad():
        print(json.dumps(cpu_checks()))
