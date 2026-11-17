"""Real CPU cache/auxiliary recovery at each grouping's first mature position."""
import hashlib
import json
from pathlib import Path
import torch
import chunk_retry_harness_95 as harness
from lingbot_chunk_retry_95 import FreshRowCheckpoint, NativePositionRetryCheckpoint, RetainedRollRegistry
from lingbot_kv_journal_01 import JournalRegistry


def main():
    torch.set_num_threads(1)
    results = []
    for frames in [1, 4]:
        harness.FRAMES = frames
        harness.TOKENS = frames * 4
        harness.BOOTSTRAP = (18 + frames - 1) // frames
        torch.manual_seed(95)
        harness.DECODER = harness.MemBlock(8, 8, torch.nn.ReLU()).eval()
        native, ordinary, elided = [harness.bootstrap() for _ in range(3)]
        with JournalRegistry() as registry, RetainedRollRegistry():
            for index in range(harness.BOOTSTRAP, harness.BOOTSTRAP+8):
                k = ordinary[1].transformer_cache.network_cache.block_caches[0].self_attn
                parent = (k._k.clone(), k._v.clone())
                for attempt in range(2):
                    for name, run in [('row_undo', ordinary), ('readset_elision', elided)]:
                        cp = (FreshRowCheckpoint(*run, index, registry) if name == 'row_undo'
                              else NativePositionRetryCheckpoint(*run, index))
                        harness.generate(*run, index, angle=.5+.1*attempt)
                        cp.abort(poison_dead_tail=True)
                        if name == 'row_undo':
                            assert torch.equal(k._k, parent[0]) and torch.equal(k._v, parent[1])
                        results.append(dict(frames_per_chunk=frames, index=index, arm=name,
                            rejected=True, private_KV_copy_bytes=cp.private_KV_copy_bytes,
                            recovery_KV_copy_payload_bytes=getattr(cp, 'recovery_KV_copy_bytes', 0)))
                reference = harness.generate(*native, index, angle=.02*index)
                harness.finalize(native[1], index)
                for name, run in [('row_undo', ordinary), ('readset_elision', elided)]:
                    cp = (FreshRowCheckpoint(*run, index, registry) if name == 'row_undo'
                          else NativePositionRetryCheckpoint(*run, index))
                    output = harness.generate(*run, index, angle=.02*index)
                    assert harness.equal_pair(reference, output)
                    harness.finalize(run[1], index)
                    cp.commit()
                    left = native[1].transformer_cache.network_cache.block_caches[0]
                    right = run[1].transformer_cache.network_cache.block_caches[0]
                    assert torch.equal(left.self_attn._k, right.self_attn._k)
                    assert torch.equal(left.self_attn._v, right.self_attn._v)
                    assert torch.equal(left.key_history_sum, right.key_history_sum)
                    assert torch.equal(native[0].diffusion_model.rng.get_state(), run[0].diffusion_model.rng.get_state())
                    assert native[2].rows == run[2].rows
                    assert len(native[2].history) == len(run[2].history)
                    assert all(torch.equal(a, b) for a, b in zip(native[2].history, run[2].history))
                    for field in ['position', 'next_index']:
                        assert getattr(native[1].encoder_cache.i2v, field) == getattr(run[1].encoder_cache.i2v, field)
                    assert torch.equal(native[1].encoder_cache.camera_last_pose, run[1].encoder_cache.camera_last_pose)
                    assert all(torch.equal(v, run[1].decoder_cache.dec_state[k])
                               for k, v in native[1].decoder_cache.dec_state.items())
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed_chunk_recovery_CPU', grouping=[1,4], positions_per_group=8,
        rejected_attempts=64, accepted_comparisons=32, GPU_used=False, rows=results,
        scope='Actual cache, frame-aware TF sampler, row journal, native-position retry, prepared image/camera and TAEHV memory block. Tiny surrogate flow, not trained model or performance/quality result.',
        source_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                       for n in ['lingbot_chunk_retry_95.py','chunk_retry_harness_95.py','check_chunk_retry_95.py']})))


if __name__ == '__main__':
    with torch.no_grad():
        main()
