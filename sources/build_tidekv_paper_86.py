"""Build paper tables and readable draft from frozen local evidence; no network/GPU.

Run from any directory with Python 3. Only paper/TideKV_*86 outputs are written.
This recomputes statistics from archived report rows, not from raw GPU traces.
The independent raw-record audits remain separately identified in the sources.
"""
import hashlib
import html
import json
import math
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper'
INPUTS = {}


def read(name):
    p = ROOT / name
    INPUTS[name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return json.loads(p.read_text())


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def gm(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


def close(a, b):
    assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-10), (a, b)


def main():
    OUT.mkdir(exist_ok=True)
    arms, contrasts, batches = [], [], {}
    for batch, filename in [(78, 'TideKV_Default_Comparison_78_summary.json'),
                            (81, 'TideKV_Transfer_81_summary.json')]:
        data = read('evidence/' + filename)
        batches[batch] = data
        rows = [r for r in data['rows'] if r['timing_eligible']]
        for r in data['rows']:
            assert r['exact_outputs'] and r['exact_complete_state_after_retry']
            assert r['ended_ns'] - r['started_ns'] == r['elapsed_ns']
            close(r['fps'], r['output_frames'] * 1e9 / r['elapsed_ns'])
        for arm in sorted({r['arm'] for r in rows}):
            group = [r for r in rows if r['arm'] == arm]
            arms.append(dict(batch=batch, arm=arm, runs=len(group),
                             episodes=len({r['scene'] for r in group}),
                             fps=gm(r['output_frames'] * 1e9 / r['elapsed_ns'] for r in group),
                             journal_MiB=max(r['peak_journal_bytes'] for r in group) / 2**20,
                             allocated_GiB_range=[min(r['peak_allocated'] for r in group) / 2**30,
                                                  max(r['peak_allocated'] for r in group) / 2**30]))
        for key, original in data['contrasts'].items():
            candidate, baseline = key.split('_vs_')
            pairs = []
            for r in rows:
                if r['arm'] != candidate:
                    continue
                matches = [b for b in rows if (b['scene'], b['repeat'], b['arm']) ==
                           (r['scene'], r['repeat'], baseline)]
                assert len(matches) == 1
                b = matches[0]
                assert b['output_frames'] == r['output_frames']
                pairs.append(dict(episode=r['scene'], repeat=r['repeat'],
                                  ratio=b['elapsed_ns'] / r['elapsed_ns']))
            if not pairs:
                continue
            gain = 100 * (gm(p['ratio'] for p in pairs) - 1)
            close(gain, original['geometric_mean_fps_percent'])
            contrasts.append(dict(batch=batch, candidate=candidate, baseline=baseline,
                                  gain_percent=gain, pairs=pairs,
                                  pair_range_percent=[100 * (min(p['ratio'] for p in pairs) - 1),
                                                      100 * (max(p['ratio'] for p in pairs) - 1)]))

    rows81 = [r for r in batches[81]['rows'] if r['timing_eligible']]
    means = {a: statistics.mean(r['elapsed_ns'] for r in rows81 if r['arm'] == a)
             for a in ['ordinary', 'wavefront', 'borrowed_eager', 'live_eager']}
    wave, old, new = (means[a] for a in ['wavefront', 'borrowed_eager', 'live_eager'])
    tax = dict(mean_elapsed_ns=means, old_ms_per_block=(old-wave)/57e6,
               new_ms_per_block=(new-wave)/57e6, removed_percent=100*(old-new)/(old-wave))
    block = 30 * 405 * 24 * 128 * 2
    codec = 30481920
    geometry = dict(block_bytes=block, codec_bytes=codec, old_log_bytes=3*block+codec,
                    new_log_bytes=codec, reduction_percent=100*(1-codec/(3*block+codec)),
                    eliminated_KV_checkpoint_payload_bytes=57*3*block)
    assert geometry['old_log_bytes'] == batches[81]['strong_same_release_journal_bytes']
    assert geometry['new_log_bytes'] == batches[81]['new_journal_bytes']

    browser = read('evidence/TideKV_Browser_82_summary.json')
    browser_rows = []
    for r in browser['runs']:
        assert r['clock']['common_offset_intersection_valid'] and r['clock']['width_ms'] <= 1
        assert r['audit']['rejected'] == 0 and not r['audit']['failed']
        browser_rows.append(dict(visit=r['visit'], arm=r['arm'], host_fps=r['host_chunk_rate_fps'],
                                 rtc_fps=r['rtc_counters'][0]['received_fps'],
                                 callback_rate=r['callback_rate'], callback_p95_ms=r['callback_gap_p95_ms'],
                                 native_progress=r['native_simulation_progress_per_wall_second']))

    continuation = read('evidence/Waypoint_Continuation_21_summary.json')
    p4_audit = read('evidence/TideKV_P4_Same_Visibility_86_audit.json')
    quality = read('evidence/Waypoint_Review_21_Verbal_01_summary.json')
    assert all(r['clips'] == r['accepted'] == 2 and
               all(r[k] == 5 for k in ['visual', 'temporal', 'response'])
               for r in quality['per_arm'].values())
    memory = []
    for arm in ['native_P4', 'atomic_P4', 'private_progressive_P4', 'progressive_P4']:
        group = [r for r in continuation['memory'] if r['arm'] == arm]
        assert len(group) == 2
        fields = ['sampled_owned_highwater_bytes', 'sampled_scratch_highwater_bytes', 'max_correction_payload_bytes']
        assert all(group[0][f] == group[1][f] for f in fields)
        memory.append(dict(arm=arm, **{f: group[0][f] for f in fields}))
    assert p4_audit['exact_same_visibility_blocks'] == 486
    own = {r['arm']: r['sampled_owned_highwater_bytes'] for r in memory}
    p4_reduction = 100*(1-own['progressive_P4']/own['private_progressive_P4'])
    close(p4_reduction, p4_audit['reduction_percent'])
    cost = read('evidence/Waypoint_Cost_22_summary.json')
    timing = []
    for reference in ['native_P4', 'atomic_P4', 'private_progressive_P4']:
        paired = []
        for r in [x for x in cost['metrics'] if x['arm'] == 'progressive_P4']:
            b = next(x for x in cost['metrics'] if (x['episode'], x['repeat'], x['arm']) ==
                     (r['episode'], r['repeat'], reference))
            close(r['offline_service_fps'], 256000/r['window_ms'])
            fps = 100*(b['window_ms']/r['window_ms']-1)
            p95 = 100*(1-r['host_batch_gap_ms']['p95']/b['host_batch_gap_ms']['p95'])
            maximum = 100*(1-r['host_batch_gap_ms']['maximum']/b['host_batch_gap_ms']['maximum'])
            original = next(x for x in cost['comparisons'] if (x['episode'], x['repeat'], x['reference']) ==
                            (r['episode'], r['repeat'], reference))
            close(fps, original['offline_fps_gain_percent'])
            close(p95, original['host_gap_p95_reduction_percent'])
            close(maximum, original['host_gap_max_reduction_percent'])
            paired.append(dict(episode=r['episode'], repeat=r['repeat'], fps_percent=fps,
                               p95_reduction_percent=p95, max_reduction_percent=maximum))
        timing.append(dict(reference=reference, pairs=paired,
                           fps_range=[min(p['fps_percent'] for p in paired), max(p['fps_percent'] for p in paired)],
                           p95_reduction_range=[min(p['p95_reduction_percent'] for p in paired),
                                                max(p['p95_reduction_percent'] for p in paired)]))
    supplement = read('evidence/TideKV_Supplement_83_summary.json')
    close(tax['removed_percent'], supplement['attribution81']['net_protection_tax_removed_percent'])
    for r in arms:
        oldrow = next(x for x in supplement['service_arms'] if (x['batch'], x['arm']) == (r['batch'], r['arm']))
        close(r['fps'], oldrow['fps_geomean'])
    tables = dict(schema='tidekv_paper_tables86/v1', service=arms, contrasts=contrasts,
                  attribution81=tax, geometry=geometry, browser82=browser_rows,
                  waypoint21_memory=memory, waypoint22_timing=timing,
                  waypoint_P4_same_visibility_reduction_percent=p4_reduction,
                  evidence_sha256=INPUTS.copy(), new_GPU_runs=0, new_human_labels=0)
    write('TideKV_Paper_Tables_86.json', tables)

    def table(headers, data):
        return (headers, [[str(v) for v in row] for row in data])

    labels = {'native': 'Native default', 'ordinary': 'Strong ordinary', 'wavefront': 'Pure wavefront',
              'borrowed_eager': 'Protected reference', 'live_eager': 'TideKV'}
    rendered = {}
    rendered['SERVICE'] = table(['Batch', 'Arm', 'Runs', 'FPS', 'Recovery log MiB', 'Allocated GiB range'],
        [[r['batch'], labels[r['arm']], r['runs'], f"{r['fps']:.3f}", f"{r['journal_MiB']:.3f}",
          '–'.join(f'{v:.3f}' for v in r['allocated_GiB_range'])] for r in arms])
    rendered['CONTRASTS'] = table(['Batch', 'TideKV versus', 'Paired FPS change', 'Pair range'],
        [[r['batch'], labels[r['baseline']], f"{r['gain_percent']:+.3f}%",
          ' to '.join(f'{v:+.3f}%' for v in r['pair_range_percent'])]
         for r in contrasts if r['candidate'] == 'live_eager'])
    rendered['WAYPOINT'] = table(['P4 arm', 'Owned high-water MiB', 'Scratch high-water MiB', 'Correction payload MiB'],
        [[r['arm'], *[f'{r[f]/2**20:.3f}' for f in ['sampled_owned_highwater_bytes',
            'sampled_scratch_highwater_bytes', 'max_correction_payload_bytes']]] for r in memory])
    rendered['WAYPOINT_TIMING'] = table(['Progressive P4 versus', 'FPS change range', 'P95 gap reduction range'],
        [[r['reference'], ' to '.join(f'{v:+.3f}%' for v in r['fps_range']),
          ' to '.join(f'{v:+.3f}%' for v in r['p95_reduction_range'])] for r in timing])
    rendered['BROWSER'] = table(['Visit', 'Arm', 'Host FPS', 'Received FPS', 'Callback /s', 'Callback P95 ms', 'Native progress'],
        [[r['visit'], labels[r['arm']], *[f'{r[f]:.3f}' for f in ['host_fps', 'rtc_fps', 'callback_rate',
             'callback_p95_ms', 'native_progress']]] for r in sorted(browser_rows, key=lambda r:(r['visit'],r['arm']))])
    source = (OUT / 'TideKV_Draft_86_source.txt').read_text()
    parts = re.split(r'(\[\[TABLE:[A-Z_]+\]\])', source)
    text_parts, html_parts = [], []
    for part in parts:
        if part.startswith('[[TABLE:'):
            key = part[8:-2]
            headers, data = rendered[key]
            text_parts.append('\n'.join(' | '.join(row) for row in [headers, *data]))
            html_parts.append('<div class="scroll"><table><thead><tr>' + ''.join('<th>'+html.escape(x)+'</th>' for x in headers) +
                              '</tr></thead><tbody>' + ''.join('<tr>'+''.join('<td>'+html.escape(x)+'</td>' for x in row)+'</tr>' for row in data) +
                              '</tbody></table></div>')
        else:
            text_parts.append(part)
            for paragraph in part.strip().split('\n\n'):
                p = html.escape(paragraph)
                # Link source references without loading remote resources.
                p = re.sub(r'(https://[^\s]+)', lambda m: '<a href="'+m[1]+'">'+m[1]+'</a>', p)
                p = re.sub(r'((?:evidence|sources)/[\w.-]+\.(?:json|txt|py))',
                           lambda m: '<a href="../'+m[1]+'">'+m[1]+'</a>', p)
                if paragraph.startswith('TideKV:'):
                    tag = 'h1'
                elif re.match(r'^(Abstract|References|Evidence index|\d+\. [^\n]+)$', paragraph):
                    tag = 'h2'
                elif paragraph.startswith('Algorithm 1') or paragraph.startswith('Need_t('):
                    tag = 'pre'
                else:
                    tag = 'p'
                html_parts.append(f'<{tag}>{p}</{tag}>')
    expanded = ''.join(text_parts)
    assert '[[TABLE:' not in expanded
    (OUT / 'TideKV_Draft_86.txt').write_text(expanded)
    page = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TideKV — mechanism and evidence draft</title><style>
body{font:17px/1.65 system-ui,sans-serif;max-width:1050px;margin:40px auto;padding:0 24px;color:#182530;background:#fcfcfa}
h1{font-size:2rem;line-height:1.2}h2{margin-top:2.2rem;color:#125f69}p{white-space:pre-line}pre{white-space:pre-wrap;background:#edf3f4;padding:20px;font-size:14px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}td,th{padding:9px;border-bottom:1px solid #ccd8dc;text-align:left}th{background:#edf3f4}a{color:#12677a;overflow-wrap:anywhere}
@media print{body{font-size:11pt;margin:0;max-width:none}table{font-size:9pt}h2{break-after:avoid}tr{break-inside:avoid}}</style><body>'''
    (OUT / 'TideKV_Draft_86.html').write_text(page + '\n'.join(html_parts) + '</body></html>\n')
    print(json.dumps(dict(status='verified', service_rows=len(arms), paired_contrasts=len(contrasts),
                         waypoint_timing_pairs=sum(len(x['pairs']) for x in timing), browser_trials=len(browser_rows),
                         source_files=len(INPUTS), draft_words=len(expanded.split()),
                         p4_reduction_percent=p4_reduction, new_GPU_runs=0)))


if __name__ == '__main__':
    main()
