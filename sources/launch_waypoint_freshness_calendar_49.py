"""Exact-once fixed-workpoint launch on the authorized5080, never automatic retry."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import traceback

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
ROOT = R / 'runs/waypoint_freshness_calendar_49'
RECEIPT = R / 'runs/waypoint_freshness_calendar_49.launch.json'
LOG = R / 'runs/waypoint_freshness_calendar_49.launch.log'
PROTOCOL_SHA = '7bf2a6e2cf9849f73f23ab1ba982e2abd1083099f37b57f6d689851eacd2bf41'


def main():
    assert Path.cwd().resolve() == D.resolve()
    assert shutil.disk_usage(R).free >= 20*2**30, 'Less than20GiB free'
    assert not ROOT.exists() and not LOG.exists() and not (R/'reports/Waypoint_Freshness_Calendar_49').exists(), 'Inspect existing attempt; never overwrite'
    assert not subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
        check=True, text=True, capture_output=True).stdout.strip(), 'GPU occupied'
    assert hashlib.sha256((D / 'Waypoint_Freshness_Calendar_49_protocol.json').read_bytes()).hexdigest() == PROTOCOL_SHA
    preflight = json.loads((D / 'Waypoint_Freshness_Calendar_49_preflight.json').read_text())
    assert preflight['status'] == 'passed_freshness49_remote_CPU_import' and not preflight['CUDA_initialized']
    assert preflight['protocol_sha256'] == PROTOCOL_SHA
    for name, expected in preflight['source_sha256'].items():
        assert hashlib.sha256((D / name).read_bytes()).hexdigest() == expected, name
    receipt = dict(status='reserved', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=PROTOCOL_SHA, remote_root=str(ROOT), log=str(LOG),
        launch_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        probe_source_sha256=hashlib.sha256((D / 'probe_waypoint_freshness_calendar_49.py').read_bytes()).hexdigest())
    with RECEIPT.open('x') as f:
        json.dump(receipt, f, indent=2)
    try:
        assert not os.environ.get('CUDA_LAUNCH_BLOCKING'), 'No synchronous diagnostic timing'
        overrides = dict(HF_HUB_OFFLINE='1', LOCAL_FILES_ONLY='1', PYTHONUNBUFFERED='1',
            PYTHONDONTWRITEBYTECODE='1', TORCHINDUCTOR_COMPILE_THREADS='4', TORCH_LOGS='recompiles',
            PYTORCH_ALLOC_CONF='expandable_segments:True',
            TORCHINDUCTOR_CACHE_DIR=str(R / 'cache/torchinductor-compact-history-43'),
            TRITON_CACHE_DIR=str(R / 'cache/triton-compact-history-43'),
            CUDA_CACHE_PATH=str(R / 'cache/cuda-waypoint-official-01'),
            PYTHONPATH=str(D / 'Waypoint_Official_Source_01') + ':' + str(D))
        with LOG.open('xb') as log:
            child = subprocess.Popen([str(R / 'envs/world-engine-waypoint-01/bin/python'), str(D / 'probe_waypoint_freshness_calendar_49.py')],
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


if __name__ == '__main__':
    main()
