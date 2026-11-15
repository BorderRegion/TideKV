"""Check export cadence and exact duplicated source frames after review feedback.

These checks do not measure perceived motion or assign quality scores.
"""
import hashlib
import json
from pathlib import Path
import subprocess

import torch


def main():
    assert not torch.cuda.is_initialized()
    root=Path('/home/ws/work/kv_video_exp')
    package=root/'review_packages/Waypoint_Complete_P8_Review_32'
    mapping=json.loads(package.with_name(package.name+'_private_mapping.json').read_text())
    public=json.loads((package/'review_manifest.json').read_text())
    rows=[]
    for case in mapping['cases']:
        manifest=next(c for c in public['cases'] if c['id']==case['id'])
        for proof in case['proofs']:
            side=proof['side'];video=package/manifest[side]
            with video.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==proof['video_sha256']
            frames=json.loads(subprocess.check_output([str(root/'native/bin/ffprobe'),'-v','error',
                '-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp_time',
                '-of','json',str(video)],text=True))['frames']
            times=[float(f['best_effort_timestamp_time']) for f in frames]
            assert len(times)==876 and times[0]==0
            gaps=[b-a for a,b in zip(times,times[1:])]
            bad=[i+1 for i,g in enumerate(gaps) if abs(g-1/60)>1.1e-6]
            data=torch.load(proof['raw']['path'],map_location='cpu',weights_only=False)
            hashes=[hashlib.sha256(memoryview(frame.contiguous().numpy()).cast('B')).hexdigest() for frame in data['rgb']]
            duplicates=[i+1 for i,(a,b) in enumerate(zip(hashes,hashes[1:])) if a==b]
            rows.append(dict(case=case['id'],side=side,video_sha256=proof['video_sha256'],
                frame_count=876,PTS_gap_min_seconds=min(gaps),PTS_gap_max_seconds=max(gaps),
                irregular_PTS_frame_indices=bad,adjacent_exact_source_duplicate_indices=duplicates))
            del data
    report=root/'reports/Waypoint_Review_Media_32';report.mkdir(exist_ok=False)
    summary=dict(status='completed_review32_media_cadence_audit',package_id=mapping['package_id'],rows=rows,
        CUDA_initialized=False,new_media_transfers=0,
        interpretation='Presentation timestamps and exact source duplicates only. Uniform timestamps do not exclude perceived near-static/staccato model motion or browser playback stalls; this is not generation-latency evidence.')
    (report/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary))


if __name__=='__main__':main()
