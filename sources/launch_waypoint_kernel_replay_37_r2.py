"""Exact-once qualification launch on the authorized5080, never automatic retry."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
PROTOCOL_SHA = '152a6db1794c8ddf835382b869aee67e097b6c614d69c142affe0805c6526013'


def main(replica):
    ROOT = R / ('runs/waypoint_kernel_replay_37_r2_'+replica)
    RECEIPT = Path(str(ROOT)+'.launch.json')
    LOG = Path(str(ROOT)+'.launch.log')
    if replica=='b':
        prior=json.loads((R/'runs/waypoint_kernel_replay_37_r2_a/status.json').read_text())
        assert prior['status']=='completed_kernel37' and prior['sampler_pid'] is None
        assert not Path('/proc',str(prior['pid'])).exists()
    assert Path.cwd().resolve() == D.resolve()
    assert not ROOT.exists() and not LOG.exists(), 'Inspect existing attempt; never overwrite'
    assert not subprocess.run(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
        check=True, text=True, capture_output=True).stdout.strip(), 'GPU occupied'
    assert hashlib.sha256((D / 'Waypoint_Kernel_Replay_37_r2_protocol.json').read_bytes()).hexdigest() == PROTOCOL_SHA
    receipt = dict(status='reserved', created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=PROTOCOL_SHA, remote_root=str(ROOT), log=str(LOG),
        launch_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        probe_source_sha256=hashlib.sha256((D / 'probe_waypoint_kernel_replay_37_r2.py').read_bytes()).hexdigest())
    with RECEIPT.open('x') as f:
        json.dump(receipt, f, indent=2)
    try:
        overrides = dict(HF_HUB_OFFLINE='1', LOCAL_FILES_ONLY='1', PYTHONUNBUFFERED='1',
            PYTHONDONTWRITEBYTECODE='1', TORCHINDUCTOR_COMPILE_THREADS='4', TORCH_LOGS='recompiles',
            PYTORCH_ALLOC_CONF='expandable_segments:True',
            TORCHINDUCTOR_CACHE_DIR=str(R / 'cache/torchinductor-waypoint-official-01'),
            TRITON_CACHE_DIR=str(R / 'cache/triton-waypoint-official-01'),
            CUDA_CACHE_PATH=str(R / 'cache/cuda-waypoint-official-01'),
            PYTHONPATH=str(D / 'Waypoint_Official_Source_01') + ':' + str(D))
        with LOG.open('xb') as log:
            child = subprocess.Popen([str(R / 'envs/world-engine-waypoint-01/bin/python'), str(D / 'probe_waypoint_kernel_replay_37_r2.py'), '--protocol-sha', PROTOCOL_SHA, '--replica', replica],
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
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--replica',choices=['a','b'],required=True)
    main(parser.parse_args().replica)
