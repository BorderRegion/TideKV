"""Recompute transfer lower bounds and paired statistics independently of the GPU implementation."""
import argparse
import json
import statistics as st
from pathlib import Path


def selected(total):
    return sorted(total-1-i-round((total-18)*(i/17)**2) for i in range(18))


def tokens(history):
    frames=selected(history)
    # Typed, segment-versioned objects; text is addressable separately from image.
    return {**{('frame',i):880 for i in frames},
            **{('text',s):(19,37,61,23)[s%4] for s in {i//4 for i in frames}}}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    folder=parser.parse_args().folder
    formal=json.loads((folder/"formal.json").read_text())
    follow=json.loads((folder/"followup.json").read_text())
    assert formal['shared_schedules_equal'] and follow['exact'] and len(follow['undo_returns'])==3
    rows=formal["rows"]
    assert len(rows)==144 and all(r['exact'] for r in rows)
    args=formal['args']
    assert args['layers']==54 and args['tpf']==880 and args['repeats']==8
    factor=54*16*(2*128+8)
    arms=('official','fast_full','incremental','tide')
    cells=[]
    for parent in (24,32,48,64):
        src,dst=tokens(parent+4),tokens(parent)
        full=sum(dst.values())*factor
        miss=sum(v for k,v in dst.items() if k not in src)*factor
        observed={}
        for arm in arms:
            group=sorted((r for r in rows if r['parent']==parent and r['arm']==arm),key=lambda r:r['rep'])
            assert [r['rep'] for r in group]==list(range(-1,8))
            expected=full if arm in ('official','fast_full') else miss
            assert all(r['kv_h2d']==expected and r['valid']==sum(dst.values()) and
                       r['mask_h2d']==sum(dst.values())*54 for r in group)
            observed[arm]=[r['elapsed_ms'] for r in group if r['rep']>=0]
        mean={k:st.fmean(v) for k,v in observed.items()}
        paired=[observed['incremental'][i]-observed['tide'][i] for i in range(8)]
        cells.append(dict(child=parent+4,parent=parent,resident_images=len(set(selected(parent))&set(selected(parent+4))),
            kv_scale_full_bytes=full,kv_scale_minimum_h2d_bytes=miss,mask_bytes=sum(dst.values())*54,
            saved_payload_pct=100*(1-miss/full),mean_ms=mean,median_ms={k:st.median(v) for k,v in observed.items()},
            tide_time_saved_pct={k:100*(1-mean['tide']/mean[k]) for k in arms[:-1]},
            incremental_minus_tide_paired_ms=paired))
    (folder/'summary.json').write_text(json.dumps(dict(formal_n=128,warmup_n=16,technical_repeats=8,
        weight_free=True,all_equal=True,verified_missing_rows_bound=True,cells=cells),indent=2)+'\n')
    for c in cells:print(c['child'],c['saved_payload_pct'],c['tide_time_saved_pct'])


if __name__=='__main__':
    main()
