"""Re-run frozen CPU auditors, redirecting only their reports to a new folder."""

import contextlib
import hashlib
import io
import json
import runpy
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path('/home/ws/work/kv_video_exp')
RESEARCH = ROOT / 'research'
OUT = ROOT / 'reports/TideKV_Matrix_History_57'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    protocol = json.loads((RESEARCH / 'TideKV_Matrix_History_57_protocol.json').read_text())
    OUT.mkdir(exist_ok=False)
    receipts = []
    original_write = Path.write_text
    try:
        for item in protocol['audits']:
            script = RESEARCH / item['auditor']
            assert sha(script) == item['auditor_sha256'], str(script)
            original_root = ROOT / 'runs' / item['run']
            original_report = original_root / 'analysis_01.json'
            assert sha(original_report) == item['analysis_sha256'], str(original_report)
            destination = OUT / (item['run'] + '.json')

            class AuditRoot(type(Path())):
                def __truediv__(self, name):
                    if str(self) == str(original_root) and name == 'analysis_01.json':
                        return destination
                    return Path(str(self)) / name

            def safe_write(path, *args, **kwargs):
                assert path == destination, ('Unexpected audit write', str(path))
                assert not path.exists(), str(path)
                return original_write(path, *args, **kwargs)

            Path.write_text = safe_write
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                namespace = runpy.run_path(str(script), run_name='tidekv_history_auditor')
                main_fn = namespace['main']
                main_fn.__globals__['B'] = AuditRoot(original_root)
                main_fn()
            Path.write_text = original_write
            old = json.loads(original_report.read_text())
            new = json.loads(destination.read_text())
            # Timestamps are the only expected difference. Do not mask metric differences.
            old_without_time = {k: v for k, v in old.items() if k != 'utc'}
            new_without_time = {k: v for k, v in new.items() if k != 'utc'}
            assert new_without_time == old_without_time, item['run']
            assert sha(original_report) == item['analysis_sha256'], 'Original report changed'
            receipts.append({'run': item['run'], 'status': new['status'],
                             'original_analysis_sha256': sha(original_report),
                             'new_analysis_sha256': sha(destination),
                             'all_fields_except_utc_equal': True,
                             'source_auditor_sha256': sha(script),
                             'captured_stdout_bytes': len(stdout.getvalue().encode())})
        result = {'schema': 'tidekv_matrix_history_reaudit/v1',
                  'created_utc': datetime.now(timezone.utc).isoformat(),
                  'status': 'passed_three_original_CPU_auditors', 'audits': receipts,
                  'new_GPU_runs': 0, 'historical_reports_unchanged': True,
                  'scope': 'Recheck frozen metadata, hashes, ordered output/state records, pairing and deadlines. No new model execution or independent human quality labels.'}
        original_write(OUT / 'summary.json', json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(result, ensure_ascii=False))
    finally:
        Path.write_text = original_write


if __name__ == '__main__':
    main()
