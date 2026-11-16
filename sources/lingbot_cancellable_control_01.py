"""Single-candidate cancellation control, not evidence of ROB parallelism.

The caller may inspect already-arrived inputs at a predecode safe point and
raise CancelCandidate. Recovery includes self KV, other caches and private RNG.
No input source or future input schedule is accessible to this controller.
"""
import contextlib
import torch
from flashdreams.infra.diffusion.model import DiffusionModel
from flashdreams.infra.diffusion.scheduler.fm import FlowMatchScheduler
from lingbot_candidate_checkpoint_01 import CandidateCheckpoint
from lingbot_closed_loop_control_01 import POLICIES
from lingbot_early_exit_01 import prefix_sample
from lingbot_kv_journal_01 import JournalRegistry


class CancelCandidate(Exception):
    """Caller requests recovery before decoding or publication."""


class RetainableCheckpoint(CandidateCheckpoint):
    @torch.no_grad()
    def commit_retained_history(self):
        self.validate_owner()
        assert self.cache.autoregressive_index == self.transformer_cache.autoregressive_index == self.index
        for journal in self.journals:
            journal.validate()
        for journal in self.journals:
            journal.retain_clean_history()
        self.release('committed_retained_history')


class CancellableControl:
    def __init__(self, policy, *, snapshots=True, hook=None):
        assert policy in ['one_clean', 'one_retain_p4', 'one_retain_p8']
        self.policy = policy
        self.config = POLICIES[policy]
        self.snapshots = snapshots
        self.hook = hook
        assert snapshots or hook is None, 'Cancellation requires a recoverable candidate'
        self.rows = []
        self.aborts = []
        self.positions = []
        self.pending = None
        self.bootstrap = 18

    @contextlib.contextmanager
    def install(self, pipeline):
        assert 'generate' not in vars(pipeline)
        assert '_generate' not in vars(pipeline)
        native_generate = pipeline.generate
        native_internal_generate = pipeline._generate
        native_finalize = DiffusionModel.finalize
        native_sample = FlowMatchScheduler.sample
        controller = self
        failed = True
        with JournalRegistry() as registry:
            @torch.no_grad()
            def generate(index, cache, input=None):
                assert controller.pending is None and index == len(controller.rows)
                model = pipeline.diffusion_model
                tc = cache.transformer_cache
                assert model.config.context_noise == 0
                assert model.transformer.config.network.apply_rope_before_kvcache
                assert tc.network_cache_uncond is None
                kvs = [b.self_attn for b in tc.network_cache.block_caches]
                assert len(kvs) == 30
                assert all(c.chunk_size == 1560 and c.size == len(controller.positions)*1560 for c in kvs)
                refresh = index < 18 or (index-18) % controller.config['period'] == 0
                checkpoint = RetainableCheckpoint(pipeline, cache, registry, index) if controller.snapshots and index >= 18 else None
                journals = checkpoint.journals if checkpoint else ([registry.capture(c, index) for c in kvs] if not refresh else [])
                controller.pending = dict(index=index, steps=4 if index < 18 else 1,
                    refresh=refresh, kvs=kvs, journals=journals, checkpoint=checkpoint,
                    saved_bytes=checkpoint.saved_bytes if checkpoint else sum(j.saved_bytes for j in journals))
                try:
                    # Preserve the concrete pipeline's input preprocessing.
                    # Lingbot wraps CamCtrlInput with its prepared I2V chunk
                    # before the shared _generate stage receives the payload.
                    return native_generate(index, cache, input=input)
                except CancelCandidate:
                    assert checkpoint is not None
                    checkpoint.abort()
                    controller.aborts.append(dict(index=index, steps=controller.pending['steps'],
                        would_refresh=refresh, saved_bytes=checkpoint.saved_bytes,
                        decoder_skipped=True, finalized=False, private_rng_restored=True))
                    controller.pending = None
                    raise

            def internal_generate(autoregressive_index, cache, input=None, *, on_diffusion_complete=None):
                assert on_diffusion_complete is None, 'An existing completion hook needs an explicit composition contract'
                def completed():
                    assert controller.pending is not None
                    if controller.hook is not None and controller.pending['checkpoint'] is not None:
                        controller.hook(autoregressive_index, cache)
                return native_internal_generate(autoregressive_index, cache, input=input,
                    on_diffusion_complete=completed if controller.hook is not None else None)

            def sample(scheduler, initial_noise, predict_flow, rng=None):
                assert controller.pending is not None
                return prefix_sample(scheduler, lambda **kw: native_sample(scheduler, **kw),
                                     initial_noise, predict_flow, rng, controller.pending['steps'])

            def finalize(model, final_state):
                p = controller.pending
                assert p is not None and p['index'] == final_state.autoregressive_index
                checkpoint = p['checkpoint']
                if p['refresh']:
                    native_finalize(model, final_state)
                    if checkpoint:
                        checkpoint.commit()
                    if len(controller.positions) == 18:
                        controller.positions.pop(6)
                    controller.positions.append(p['index'])
                    kind = 'clean'
                else:
                    if checkpoint:
                        checkpoint.commit_retained_history()
                    else:
                        for j in p['journals']:
                            j.validate()
                        for j in p['journals']:
                            j.retain_clean_history()
                    kind = 'retain_prior_clean_history'
                assert all(c.size == len(controller.positions)*1560 and
                           c._prev_chunk_idx == p['index'] and c._curr_chunk_idx is None for c in p['kvs'])
                controller.rows.append(dict(index=p['index'], steps=p['steps'],
                    kv_transition=kind, committed_key_positions=list(controller.positions),
                    snapshot_bytes=p['saved_bytes']))
                controller.pending = None

            pipeline.generate = generate
            pipeline._generate = internal_generate
            DiffusionModel.finalize = finalize
            FlowMatchScheduler.sample = sample
            try:
                yield self
                failed = False
            finally:
                del pipeline.generate
                del pipeline._generate
                DiffusionModel.finalize = native_finalize
                FlowMatchScheduler.sample = native_sample
                if not failed:
                    assert controller.pending is None
