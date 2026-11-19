"""Same-position recovery controls. All arms use the original P4 commit methods."""
from contextlib import contextmanager
from unittest.mock import patch

from lingbot_grid97_recovery import GridCheckpoint, GridRecovery
from lingbot_candidate_checkpoint_01 import MutableTreeSnapshot, FinalizableRowJournal
import lingbot_cancellable_control_01 as control
from lingbot_kv_restore_kernel_01 import optimized_restoration


class CopyOnRetry(GridCheckpoint):
    """A shifted window with an independently owned retry backup payload."""

    def __init__(self, owner, *args):
        super().__init__(owner, *args)
        if self.abortable:
            return
        for journal in self.journals:
            old = journal.saved
            journal.saved = [row.clone() for row in old]
            assert all(a.data_ptr() != b.data_ptr() for a, b in zip(old, journal.saved, strict=True))
        owner.snapshots[-1]['new_KV_copy_bytes'] = sum(j.saved_bytes for j in self.journals)


class ShareWithPhysicalRollback(GridCheckpoint):
    """Carry the eviction row even when the controller physically undoes and redoes the roll."""

    def __init__(self, owner, *args):
        # The original row arm prepares rollback. On a retry only, use the
        # original journals if they are needed by the eventual clean commit.
        owner.kind = 'row' if owner.retry is None else 'tide'
        super().__init__(owner, *args)

    def abort(self):
        if self.refresh:
            return super().abort()
        # Preserve the payload while the original abort resolves its token.
        held = [(j, list(j.saved)) for j in self.journals]
        super().abort()
        for j, saved in held:
            entry = j.registry.entry(j.cache)
            assert entry['token'] is None and entry['serial'] == j.expected_serial
            assert j.status == 'aborted' and j.storage_restored
            entry['token'] = j.token
            j.saved, j.status, j.storage_restored = saved, 'pending', False
            j.expected_serial += 1  # normal retry invokes native before_update
        self.owner.retry = (self.index, self.journals)


class OrdinaryDirect(GridCheckpoint):
    """Local fixed-schedule rules; use existing journals and native commit primitives."""

    def __init__(self, owner, pipeline, cache, registry, index):
        self.owner, self.pipeline, self.cache, self.index = owner, pipeline, cache, index
        self.tc = cache.transformer_cache
        self.kvs = [b.self_attn for b in self.tc.network_cache.block_caches]
        assert index >= 18 and cache.autoregressive_index == self.tc.autoregressive_index == index - 1
        assert self.tc.network_cache_uncond is None and cache.event_profiler is None
        assert all(k._prev_chunk_idx == index - 1 and k._curr_chunk_idx is None
                   and k.size == k._k.shape[k.seq_dim] for k in self.kvs)
        self.refresh = (index - 18) % 4 == 0
        self.abortable = owner.retry is None
        if self.abortable:
            self.journals = [] if self.refresh else [FinalizableRowJournal(registry, k, index) for k in self.kvs]
        else:
            retry_index, self.journals = owner.retry
            assert index == retry_index
            owner.retry = None
        self.aux = MutableTreeSnapshot(cache.encoder_cache) if self.abortable else None
        self.rng = pipeline.diffusion_model.rng
        self.rng_state = self.rng.get_state().clone() if self.abortable else None
        self.final, self.rope = cache.final_state, self.tc.rope_freqs
        size = sum(j.saved_bytes for j in self.journals)
        self.saved_bytes = size + (self.aux.bytes + self.rng_state.numel() * self.rng_state.element_size() if self.abortable else 0)
        owner.snapshots.append(dict(index=index, retry=not self.abortable, refresh=self.refresh,
                                    owned_KV_bytes=size, new_KV_copy_bytes=size if self.abortable else 0,
                                    total_private_bytes=self.saved_bytes))

    def abort(self):
        assert self.abortable and self.owner.retry is None
        assert self.tc.autoregressive_index == self.cache.autoregressive_index == self.index
        assert all(k._curr_chunk_idx == self.index for k in self.kvs)
        for journal in self.journals:
            journal.validate()
        self.tc.finalize(self.index)
        for cache in self.kvs:
            self.owner.roll.retain(cache, self.index)
        self.aux.restore()
        self.cache.autoregressive_index = self.tc.autoregressive_index = self.index - 1
        self.cache.final_state, self.tc.rope_freqs = self.final, self.rope
        self.tc.camera_cache_chunk_idx = -1
        self.rng.set_state(self.rng_state)
        self.owner.retry = (self.index, self.journals)
        self.release()


class Variant(GridRecovery):
    def __init__(self, arm, gate):
        super().__init__('tide', gate)
        self.checkpoint = {'roll_copy': CopyOnRetry, 'row_share': ShareWithPhysicalRollback,
                           'ordinary_direct': OrdinaryDirect}[arm]

    @contextmanager
    def install(self, pipeline):
        def make(*args):
            return self.checkpoint(self, *args)
        with optimized_restoration(), patch.object(control, 'RetainableCheckpoint', make), self.control.install(pipeline), self.roll:
            yield self
            assert self.retry is None
