"""Finite semantic and offline quality checks, never a performance sweep."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    a = p.parse_args()
    assert a.output.is_relative_to('/home/ws/work/kv_video_exp/runs')
    a.output.mkdir(exist_ok=False)
    protocol = json.loads(a.protocol.read_text())
    state = dict(status='running_fourframe_baselines', pid=os.getpid(), jobs=[], protocol=protocol,
                 protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
                 performance_eligible=False, human_quality_accepted=False)

    def save():
        state['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        tmp = a.output / 'status.tmp'
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(a.output / 'status.json')

    save()
    try:
        for kind, arm in [('generate', 'all_active'), ('generate', 'forced_shadow'),
                          ('generate', 'paper'), ('generate', 'prefix1'),
                          ('decode', 'paper'), ('decode', 'prefix1')]:
            assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            label = f'{kind}_{arm}'
            command = [sys.executable, str(Path(__file__).with_name('probe_chunk_baselines_v2_95.py')),
                       '--kind', kind, '--length', '4', '--arm', arm, '--output', str(a.output / label)]
            if kind == 'decode':
                command += ['--input', str(a.output / f'generate_{arm}')]
            with (a.output / f'{label}.log').open('xb') as log:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                job = dict(kind=kind, arm=arm, pid=child.pid, command=command)
                state['jobs'].append(job)
                state['active'] = label
                save()
                job['returncode'] = child.wait()
            path = a.output / label / 'status.json'
            result = json.loads(path.read_text()) if path.exists() else {}
            job['result_status'] = result.get('status', 'missing')
            save()
            expected = 'completed_chunk_latents' if kind == 'generate' else 'completed_chunk_decode'
            assert job['returncode'] == 0 and job['result_status'] == expected, job
            if kind == 'generate':
                row = result['runs'][0]
                for key, value in protocol['matched_input'].items():
                    assert row[key] == value, (arm, key)
                    job[key] = row[key]
                job['mean_token_steps'] = sum(sum(c['policy']['active_tokens']) for c in row['chunks']) / (8*6240)
                job['step_patterns'] = [c['policy']['active_tokens'] for c in row['chunks']]
                if arm == 'all_active':
                    assert all(c['policy'][k] for c in row['chunks'] for k in [
                        'same_parent_native_output_equal', 'same_parent_native_rng_equal',
                        'same_parent_native_kv_equal'])
                    state['same_parent_native_proof'] = True
                if arm == 'forced_shadow':
                    errors = [v for c in row['chunks'] for v in c['sparse_dense_same_parent_errors']]
                    assert len(errors) == 24 and all(math.isfinite(x['relative_rms']) for x in errors)
                    state['sparse_same_parent_comparisons'] = len(errors)
                    state['max_sparse_relative_rms'] = max(x['relative_rms'] for x in errors)
                    state['numerical_review_required'] = state['max_sparse_relative_rms'] > .01
            else:
                job.update(samples=result['samples'], video=result['video'], frames=result['frames'])
            save()
        state.update(status='completed_fourframe_baselines', active=None)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
