"""Read-only evidence/endpoint/deliverable audit. No CUDA or raw media transfer."""
import collections
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
O = R / 'reports/TideKV_Requirements_66'


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def info(p):
    return dict(path=str(p), resolved=str(p.resolve()), bytes=p.stat().st_size,
                sha256=sha(p))


def main():
    p = json.loads((D / 'TideKV_Requirements_66_protocol.json').read_text())
    checked = {}
    for name, expected in p['source_sha256'].items():
        actual = info(R / name)
        assert actual['sha256'] == expected, name
        checked[name] = actual
    assert not O.exists(), 'Preserve historical audits; do not overwrite'
    O.mkdir()
    root_files = {}
    for name in p['root_deliverables']:
        f = R / name
        root_files[name] = info(f) if f.is_file() else dict(path=str(f), exists=False)
    # Existing response records are preserved as recorded, with no synthetic rows.
    responses = collections.Counter()
    methods = collections.Counter()
    labels = collections.Counter()
    rf = R / 'responses.jsonl'
    if rf.is_file():
        for line in rf.open():
            if not line.strip():
                continue
            row = json.loads(line)
            responses[str(row.get('status'))] += 1
            methods[str(row.get('method'))] += 1
            labels[str(row.get('image_label_source'))] += 1
    # Latest native fixtures available without any new model download.
    protocol = json.loads((D / 'kv_policy_v3_protocol.json').read_text())
    inputs = []
    for ep in protocol['episodes']:
        f = R / 'datasets/kv_policy_v3' / ep['id'] / 'COMPLETE.json'
        item = dict(episode=ep, manifest=info(f))
        manifest = json.loads(f.read_text())
        item.update(frames=manifest['frames'], chunks=len(manifest['array_sha256']),
                    existing_manifest_only=True, raw_arrays_rehashed_this_audit=False)
        inputs.append(item)
    figures = [info(f) for f in sorted((R / 'figures').rglob('*'))
               if f.is_file() and f.suffix in {'.pdf', '.svg', '.png'}]
    code_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                    cwd=R / 'src/Matrix-Game-4', text=True).strip()
    code_dirty = subprocess.check_output(['git', 'status', '--porcelain'],
                    cwd=R / 'src/Matrix-Game-4', text=True).strip()
    assert code_commit == p['upstream_commit'] and not code_dirty
    # A read-only, present-time endpoint check; absence is not a photon requirement.
    sessions = subprocess.run(['loginctl', 'list-sessions', '--no-legend'],
                    capture_output=True, text=True)
    session_rows = []
    if sessions.returncode == 0:
        for line in sessions.stdout.splitlines():
            sid = line.split()[0]
            result = subprocess.run(['loginctl', 'show-session', sid,
                '-p', 'Name', '-p', 'Type', '-p', 'Class', '-p', 'Remote', '-p', 'Active'],
                capture_output=True, text=True)
            session_rows.append(dict(id=sid, properties=dict(x.split('=', 1)
                for x in result.stdout.splitlines() if '=' in x)))
    out = dict(schema='tidekv_requirements66/v1', status='completed_read_only_audit',
        checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=sha(D / 'TideKV_Requirements_66_protocol.json'),
        evidence_files=checked, root_deliverables=root_files,
        existing_response_records=dict(status_counts=dict(responses),
            method_counts=dict(methods), image_label_sources=dict(labels),
            scope='Historical original export; existence does not certify later TideKV arms.'),
        original_figure_inventory=figures, existing_native_inputs=inputs,
        upstream_commit=code_commit, upstream_clean=True,
        current_sessions=session_rows,
        GPU_compute_processes=subprocess.check_output(['nvidia-smi',
            '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
            text=True).strip(),
        disk_free_bytes=shutil.disk_usage(R).free,
        requirements=p['requirements'],
        current_design=dict(next='Independent input confirmation of frozen Matrix58 implementation, then assembled scoped result package.',
            reason='58 has two fixed episodes and only technical timing repeats. Test transfer, not another load or predictor search.',
            planned_new_episode_indices=[10, 11, 12], scenes=['ancient-egypt', 'racing'],
            old_e09_excluded_from_fresh_holdout='Already inspected in prior signal development.',
            endpoint_scope='L1 exact execution/cost generalization; not new native live QoS or absolute human Q.'),
        full_goal_complete=False, new_GPU_runs=0, new_human_labels=0,
        model_download_bytes=0, raw_media_network_bytes=0)
    (O / 'summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(summary=str(O / 'summary.json'), sha256=sha(O / 'summary.json'),
                         evidence_files=len(checked), figures=len(figures))))


if __name__ == '__main__':
    main()
