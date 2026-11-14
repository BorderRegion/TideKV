"""Run only on the authorized5080; exact-once receipt, no hidden restart."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
ROOT = R / 'runs/waypoint_attention_operator_16'
RECEIPT = R / 'runs/waypoint_attention_operator_16.launch.json'
LOG = R / 'runs/waypoint_attention_operator_16.launch.log'


def main():
    assert Path.cwd().resolve() == D.resolve(), 'Run from remote research directory'
    assert not ROOT.exists() and not LOG.exists(), 'Existing attempt must be inspected, never overwritten'
    processes = subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True).stdout.strip()
    assert not processes, 'Another GPU process exists; do not launch or kill it'
    py = R / 'envs/world-engine-waypoint-01/bin/python'
    assert py.is_file()
    protocol = D / 'Waypoint_Attention_16_Operator_protocol.json'
    receipt = dict(status='reserved', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(), remote_root=str(ROOT), log=str(LOG),
        launch_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        probe_source_sha256=hashlib.sha256((D / 'probe_waypoint_attention_operator_16.py').read_bytes()).hexdigest())
    # Exclusive receipt prevents two launchers racing before the probe createsROOT.
    with RECEIPT.open('x') as output:
        json.dump(receipt, output, indent=2); output.write('\n')
    try:
        overrides = dict(HF_HUB_OFFLINE='1', LOCAL_FILES_ONLY='1', PYTHONUNBUFFERED='1',
            PYTHONDONTWRITEBYTECODE='1', TORCHINDUCTOR_COMPILE_THREADS='4', TORCH_LOGS='recompiles',
            PYTORCH_ALLOC_CONF='expandable_segments:True',
            TORCHINDUCTOR_CACHE_DIR=str(R / 'cache/torchinductor-waypoint-official-01'),
            TRITON_CACHE_DIR=str(R / 'cache/triton-waypoint-official-01'),
            CUDA_CACHE_PATH=str(R / 'cache/cuda-waypoint-official-01'),
            PYTHONPATH=str(D / 'Waypoint_Official_Source_01') + ':' + str(D))
        with LOG.open('xb') as log:
            child = subprocess.Popen([str(py), str(D / 'probe_waypoint_attention_operator_16.py')],
                cwd=D, env={**os.environ, **overrides}, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        stat = Path(f'/proc/{child.pid}/stat')
        receipt.update(status='launched', pid=child.pid,
            proc_start_ticks=stat.read_text().split(') ', 1)[1].split()[19] if stat.exists() else None,
            selected_environment=overrides)
    except BaseException:
        receipt.update(status='launch_failed', error=traceback.format_exc())
        raise
    finally:
        RECEIPT.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__': main()
