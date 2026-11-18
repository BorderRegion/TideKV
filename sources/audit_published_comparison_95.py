"""Audit what was actually generated, discarded and timed in each matched comparison."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def summaries(raw):
    protocol = raw['protocol']
    assert (protocol['sink_frames'], protocol['window_frames']) in [(6, 12), (6, 18)]
    by_arm = {(row['arm'], row['round']): row for row in raw['runs']}
    measured = []
    for cancelled in [False, True]:
        suffix = 'cancel_tf_merged' if cancelled else 'tf_merged'
        for repeat in [1, 2, 3]:
            ordinary, tide = (by_arm[f'{kind}_{suffix}', repeat] for kind in ['row', 'tide'])
            for row in [ordinary, tide]:
                actual = [(a['index'], a['current_yaw'], a['accepted']) for a in row['attempts']]
                expected = []
                for i, yaw in enumerate(protocol['yaw_by_chunk']):
                    if cancelled and i == protocol['cancel_index']:
                        expected.append((i, protocol['rejected_yaw'], False))
                    expected.append((i, yaw, True))
                assert actual == expected
                assert all(a['admitted_ns'] <= a['CPU_ready_ns'] <= a['resolved_ns'] for a in row['attempts'])
                assert row['steady_end_ns'] <= row['full_end_ns']
                if 'prefix_peak_allocated_bytes' in row:
                    assert row['full_peak_allocated_bytes'] == max(row['prefix_peak_allocated_bytes'], row['steady_through_drain_peak_allocated_bytes'])
                    assert row['steady_peak_allocated_bytes'] <= row['steady_through_drain_peak_allocated_bytes']
            def signature(row):
                return [(a['RGB_sha256'], a['policy']) for a in row['attempts']]
            match = (signature(ordinary)==signature(tide) and ordinary['rng_after']==tide['rng_after'])
            valid = match and all(r['steady_timing_eligible'] for r in [ordinary,tide])
            item = dict(cancelled=cancelled, repeat=repeat, matching_all_attempts_including_discard=match,
                        steady_cost_eligible=valid, matched_attempt_count=len(ordinary['attempts']))
            if cancelled and valid:
                index=protocol['cancel_index']
                def timings(row):
                    rejected,retry=[a for a in row['attempts'] if a['index']==index]
                    return dict(reject_and_retry_ms=(retry['resolved_ns']-rejected['admitted_ns'])/1e6,
                                ready_rejected_to_retry_publication_ms=(retry['resolved_ns']-rejected['CPU_ready_ns'])/1e6,
                                publish_gap_ms=(row['chunks'][index]['published_ns']-row['chunks'][index-1]['published_ns'])/1e6,
                                recovery_stream_ms=rejected['CUDA_intervals_ms']['resolution'])
                item['ordinary']=timings(ordinary)
                item['tide']=timings(tide)
                item['paired_saved_ms']={k:item['ordinary'][k]-item['tide'][k] for k in item['ordinary']}
            measured.append(item)
    paired=[r['paired_saved_ms'] for r in measured if 'paired_saved_ms' in r]
    return dict(matched=measured, cancel_pairs=len(paired),cancel_median_saved_ms={k:statistics.median(row[k] for row in paired) for k in paired[0]} if paired else {},
                scope='reject_and_retry starts at admission of the first, ultimately rejected candidate. ready_rejected_to_retry_publication starts when that candidate is available on CPU, just before abort. Both end at accepted retry publication. recovery_stream uses GPU events around resolution. Policy equality uses recorded per-step token counts. Arrival deadlines and display are separate endpoints.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);args=p.parse_args()
    payload=args.input.read_bytes();audit=summaries(json.loads(payload));audit['raw_sha256']=hashlib.sha256(payload).hexdigest()
    args.output.write_text(json.dumps(audit,indent=2)+'\n')
