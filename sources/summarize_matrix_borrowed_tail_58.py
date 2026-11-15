"""Recompute paired attribution from the immutable 58 audit, without GPU work."""
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

P = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def describe(values):
    return dict(values=values, median=statistics.median(values), min=min(values), max=max(values))


def main():
    source = P / 'Matrix_Borrowed_Tail_58_analysis.json'
    x = json.loads(source.read_text())
    assert sha(source) == '66d91ad42acaf49923b3ffd3f1f7571f4744a47084628265c5bf599964294e9b'
    assert x['status'] == 'passed_exactness_and_cost_audit'
    scenes = []
    for scene in x['scenes']:
        measured = {(r['repeat'], r['method'], r['arm']): r
                    for r in scene['runs'] if r['timing_eligible']}
        pairs = []
        for i in range(3):
            ordinary = measured[i, 'whole_stack_parallel_prepare', 'plain']
            wave = measured[i, 'wavefront', 'plain']
            old = measured[i, 'wavefront', 'journal_accept']
            new = measured[i, 'wavefront', 'borrowed_accept']
            for r in (ordinary, wave, old, new):
                assert abs(r['fps'] - 260 / r['wall_seconds']) < 1e-9
            speedup = new['fps'] / ordinary['fps']
            factors = (wave['fps'] / ordinary['fps'], old['fps'] / wave['fps'],
                       new['fps'] / old['fps'])
            assert abs(speedup - factors[0] * factors[1] * factors[2]) < 1e-12
            old_overhead = old['wall_seconds'] - wave['wall_seconds']
            new_overhead = new['wall_seconds'] - wave['wall_seconds']
            saved = old['wall_seconds'] - new['wall_seconds']
            assert old_overhead > new_overhead > 0 and saved > 0
            pairs.append(dict(
                repeat=i,
                ordinary_fps=ordinary['fps'], private_ROB_fps=old['fps'], borrowed_ROB_fps=new['fps'],
                wavefront_gain_percent=100*(factors[0]-1),
                private_checkpoint_fps_change_percent=100*(factors[1]-1),
                borrowing_gain_percent=100*(factors[2]-1),
                net_gain_percent=100*(speedup-1),
                old_checkpoint_ms_per_block=1000*old_overhead/65,
                borrowed_checkpoint_ms_per_block=1000*new_overhead/65,
                saved_ms_per_block=1000*saved/65,
                checkpoint_wall_overhead_removed_percent=100*saved/old_overhead,
                hypothetical_zero_checkpoint_extra_fps_percent=100*(wave['fps']/new['fps']-1),
                allocated_saved_bytes=old['peak_allocated']-new['peak_allocated'],
                allocated_extra_vs_ordinary_bytes=new['peak_allocated']-ordinary['peak_allocated'],
                decomposition_exact=True))
        keys = [k for k in pairs[0] if k not in ('repeat', 'decomposition_exact')]
        scenes.append(dict(scene=scene['scene'], pairs=pairs,
                           statistics={k: describe([p[k] for p in pairs]) for k in keys}))
    result = dict(
        schema='tidekv_borrowed_tail_attribution/v1', status='paired_arithmetic_verified',
        created_utc=datetime.now(timezone.utc).isoformat(),
        source=source.name, source_sha256=sha(source), scenes=scenes,
        all_six_accept_pairs_positive=True,
        journal_owned_peak_bytes=x['owned_journal_peak'],
        resource=dict(new_GPU_runs=0, new_media_or_model_transfer_bytes=0),
        limits=[
            'Three technical repeats in each of two fixed episodes; no population confidence interval.',
            'Wall differences are paired end-to-end attribution, not isolated CUDA copy timers.',
            'Multiplicative decomposition is exact within each pair, not between aggregate medians.',
            'Zero-checkpoint comparison holds measured wavefront work and scheduling fixed; it is not a global method bound.',
            'Allocator peaks share resident graph pools and are not isolated-process deployment minima.',
            'Forced rejects are correctness/recovery controls, not measured natural prediction error.',
            'No new absolute quality scores, native-time live arrival test or display-deadline claim.'
        ])
    out = P / 'Matrix_Borrowed_Tail_58_attribution.json'
    assert not out.exists()
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    for s in scenes:
        print(s['scene'], {k: s['statistics'][k]['median'] for k in
              ['net_gain_percent', 'borrowing_gain_percent', 'saved_ms_per_block',
               'checkpoint_wall_overhead_removed_percent', 'hypothetical_zero_checkpoint_extra_fps_percent']})


if __name__ == '__main__':
    main()
