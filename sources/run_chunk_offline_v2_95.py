"""Four finite sequential subprocesses; failed runs are never restarted here."""
import argparse
import datetime
import hashlib
import json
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
    state = dict(status='running_chunk_offline_pair', pid=os.getpid(), jobs=[], protocol=protocol,
                 protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
                 performance_eligible=False, human_quality_accepted=False)

    def save():
        state['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        tmp = a.output / 'status.tmp'
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(a.output / 'status.json')

    save()
    try:
        for kind, length in [('generate', 4), ('generate', 1), ('decode', 4), ('decode', 1)]:
            assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
            out = a.output / f'{kind}{length}'
            command = [sys.executable, str(Path(__file__).with_name('probe_chunk_offline_v2_95.py')),
                       '--kind', kind, '--length', str(length), '--output', str(out)]
            if kind == 'decode':
                command += ['--input', str(a.output / f'generate{length}')]
            with (a.output / f'{kind}{length}.log').open('xb') as log:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                job = dict(kind=kind, length=length, pid=child.pid, command=command)
                state['jobs'].append(job)
                state['active'] = f'{kind}{length}'
                save()
                job['returncode'] = child.wait()
            result_path = out / 'status.json'
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            job['result_status'] = result.get('status', 'missing')
            save()
            expected = 'completed_chunk_latents' if kind == 'generate' else 'completed_chunk_decode'
            assert job['returncode'] == 0 and job['result_status'] == expected, job
            if kind == 'generate':
                row = result['runs'][0]
                for key in ['initial_noise_shape', 'initial_noise_sha256', 'image_sha256', 'frames']:
                    job[key] = row[key]
            else:
                job.update(samples=result['samples'], video=result['video'], frames=result['frames'])
            save()
        for key in ['initial_noise_shape', 'initial_noise_sha256', 'image_sha256', 'frames']:
            assert state['jobs'][0][key] == state['jobs'][1][key], key
        state.update(status='completed_chunk_offline_pair', active=None, initial_noise_bank_equal=True)
    except BaseException:
        state.update(status='failed', error=traceback.format_exc())
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
