"""Summarize structural qualification and gate portability, never eager FPS."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def summarize(paths):
    out=dict(schema='external95_xcache_qualification_summary/v1',runs={},comparisons={},
        human_quality_accepted=False,performance_eligible=False,author_implementation=False)
    states={}
    for path in paths:
        state=json.loads(path.read_text())
        assert state['status']=='completed_xcache_qualification'
        row=state['runs'][0]
        assert row['status']=='completed'
        mode=row['mode'];assert mode not in states
        states[mode]=state
        chunks=[c for c in row['chunks'] if c['index']>=18]
        eligible=[c for c in chunks if not c['policy']['protected']]
        passes=[p for c in chunks for p in c['policy']['passes']]
        allowed=[p for c in eligible for p in c['policy']['passes']]
        gates=[g for p in allowed for g in p['gate_diagnostics']]
        result=dict(source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            sources=state['sources'],mode=mode,compiled=state['compiled'],
            qualification_passed=row['qualification_passed'],
            protected_chunks_never_skipped=row['protected_chunks_never_skipped'],
            logical_history_checks=row['logical_committed_history_checks'],
            steady_chunks=len(chunks),unprotected_chunks=len(eligible),
            skipped_blocks=sum(p['skipped'] for p in passes),
            total_blocks=sum(p['skipped']+p['computed'] for p in passes),
            unprotected_skip_fraction=sum(p['skipped'] for p in allowed)/sum(p['skipped']+p['computed'] for p in allowed),
            residual_and_fingerprint_MiB=row['external_residual_and_fingerprint_owned_bytes']/2**20,
            peak_allocated_GiB=row['peak_allocated_bytes']/2**30,
            shadow_checks=len(row.get('same_parent_all_compute_checks',[])),
            max_direct_relative_rms=row.get('max_direct_relative_rms'),
            runtime_scope='Includes eager/shadow/full committed-state audits; not a timing result.')
        if gates:
            result['gate_diagnostics']=dict(evaluated=len(gates),
                cosine_rejections=sum(g['metrics'][0]<g['metrics'][3] for g in gates),
                deviation_rejections=sum(g['metrics'][1]>=2 for g in gates),
                minimum_cosine=min(g['metrics'][0] for g in gates),
                median_cosine=statistics.median(g['metrics'][0] for g in gates),
                maximum_cosine=max(g['metrics'][0] for g in gates),
                maximum_deviation=max(g['metrics'][1] for g in gates))
        result['steps']={str(step):dict(
            skipped=sum(p['skipped'] for p in passes if p['step']==step),
            computed=sum(p['computed'] for p in passes if p['step']==step),
            eligible_skipped=sum(p['skipped'] for p in allowed if p['step']==step)) for step in range(4)}
        out['runs'][mode]=result
    if 'all_compute' in states:
        reference=states['all_compute']['runs'][0]
        for mode,state in states.items():
            if mode=='all_compute':continue
            row=state['runs'][0]
            assert len(row['chunks'])==len(reference['chunks'])
            parents=[(a,b) for a,b in zip(reference['chunks'],row['chunks'],strict=True)
                     if a['policy']['protected']]
            out['comparisons'][mode]=dict(
                initial_rng_equal=row['rng_before']==reference['rng_before'],
                final_rng_equal=row['rng_after']==reference['rng_after'],
                protected_latent_checks=len(parents),
                protected_clean_latents_exact=all(a['clean_latent_sha256']==b['clean_latent_sha256'] for a,b in parents),
                protected_latent_mismatches=[a['index'] for a,b in parents if a['clean_latent_sha256']!=b['clean_latent_sha256']],
                output_note='VAE decoder state carries previous approximate frames; protected RGB is not required to equal another rollout.')
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('inputs',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=summarize(args.inputs)
    args.output.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
