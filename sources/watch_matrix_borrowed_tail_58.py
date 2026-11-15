"""Wait for the verified coordinator handle, then audit once; never restart it."""
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
from datetime import datetime, timezone

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
B = R / 'runs/matrix_borrowed_tail_58'
OUT = R / 'reports/TideKV_Matrix_Borrowed_Tail_58'
PID = 1935010
TICKS = '201748040'


def main():
    state = {'status': 'waiting_verified_coordinator', 'pid': os.getpid(),
             'coordinator_pid': PID, 'coordinator_start_ticks': TICKS}
    def save(**kw):
        state.update(kw, updated_utc=datetime.now(timezone.utc).isoformat())
        tmp = OUT / 'watch.tmp'
        tmp.write_text(json.dumps(state, indent=2) + '\n')
        tmp.replace(OUT / 'watch.json')
    try:
        proc = Path('/proc') / str(PID) / 'stat'
        if proc.exists():
            assert proc.read_text().rsplit(')', 1)[1].split()[19] == TICKS
            fd = os.pidfd_open(PID)
            try:
                save(handle='pidfd', handle_verified=True)
                select.select([fd], [], [])
            finally:
                os.close(fd)
        batch = json.loads((B / 'status.json').read_text())
        assert batch['status'] == 'completed_borrowed_tail58_batch', batch['status']
        save(status='running_independent_CPU_audit')
        result = subprocess.run(['python3', str(D / 'analyze_matrix_borrowed_tail_58.py')],
                                cwd=D, capture_output=True, text=True, timeout=180)
        (OUT / 'audit_stdout.txt').write_text(result.stdout)
        (OUT / 'audit_stderr.txt').write_text(result.stderr)
        assert result.returncode == 0, result.stderr
        summary = OUT / 'summary.json'
        assert json.loads(summary.read_text())['status'] == 'passed_exactness_and_cost_audit'
        save(status='completed_and_audited', summary_sha256=hashlib.sha256(summary.read_bytes()).hexdigest())
    except BaseException as exc:
        save(status='failed_or_unqualified', error=repr(exc))
        raise


if __name__ == '__main__':
    main()
