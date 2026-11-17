"""CPU semantic comparison of optimized row undo and read-set elision."""
import hashlib
import json
from pathlib import Path
import torch
import check_lingbot_fresh_state_95 as harness
from lingbot_fresh_retry_95 import FreshRetryCheckpoint
from lingbot_fresh_row_control_95 import FreshRowCheckpoint
from lingbot_kv_journal_01 import JournalRegistry


def main():
    torch.set_num_threads(1);torch.manual_seed(95)
    harness.DECODER=harness.MemBlock(8,8,torch.nn.ReLU()).eval()
    rows=[]
    with JournalRegistry() as registry:
        native=harness.bootstrap();ordinary=harness.bootstrap();elided=harness.bootstrap()
        for index in range(18,26):
            k=ordinary[1].transformer_cache.network_cache.block_caches[0].self_attn
            parent=(k._k.clone(),k._v.clone())
            for rejected in range(2):
                for name,run in [('row_undo',ordinary),('readset_elision',elided)]:
                    cp=(FreshRowCheckpoint(*run,index,registry) if name=='row_undo'
                        else FreshRetryCheckpoint(*run,index))
                    harness.generate(*run,index,angle=.5+.1*rejected)
                    cp.abort(poison_dead_tail=True)
                    if name=='row_undo':
                        assert torch.equal(k._k,parent[0]) and torch.equal(k._v,parent[1])
                    rows.append(dict(index=index,arm=name,rejected=True,
                        private_KV_copy_bytes=cp.private_KV_copy_bytes,
                        recovery_KV_copy_payload_bytes=getattr(cp,'recovery_KV_copy_bytes',0)))
            reference=harness.generate(*native,index,angle=.02*index)
            harness.finalize(native[1],index)
            for name,run in [('row_undo',ordinary),('readset_elision',elided)]:
                cp=(FreshRowCheckpoint(*run,index,registry) if name=='row_undo'
                    else FreshRetryCheckpoint(*run,index))
                output=harness.generate(*run,index,angle=.02*index)
                assert harness.equal_pair(reference,output)
                harness.finalize(run[1],index);cp.commit()
                a=native[1].transformer_cache.network_cache.block_caches[0].self_attn
                b=run[1].transformer_cache.network_cache.block_caches[0].self_attn
                assert torch.equal(a._k,b._k) and torch.equal(a._v,b._v)
                assert torch.equal(native[0].diffusion_model.rng.get_state(),run[0].diffusion_model.rng.get_state())
                assert native[2].rows==run[2].rows
                assert all(torch.equal(a,b) for a,b in zip(native[2].history,run[2].history))
                assert all(torch.equal(v,run[1].decoder_cache.dec_state[k])
                           for k,v in native[1].decoder_cache.dec_state.items())
    assert not torch.cuda.is_initialized()
    print(json.dumps(dict(status='passed_CPU_row_and_elision_controls',positions=8,
        rejected_attempts_per_protected_arm=16,accepted_outputs_and_final_states_exact=True,
        row_undo_restores_full_parent_KV=True,rows=rows,
        source_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
            for n in ['check_lingbot_fresh_controls_95.py','lingbot_fresh_row_control_95.py']},
        scope='Actual row-journal/cache/sampler/auxiliary code, tiny surrogate flow, no trained GPU or performance claim.',
        fairness='Both arms support identical accepted outputs and same-position retry. Row undo additionally restores dead physical slots. Information-equivalent ordinary minimum-copy control is the read-set arm itself, not a separate independent invention.')))


if __name__=='__main__':
    with torch.no_grad():main()
