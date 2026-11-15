"""Assemble existing, hash-verified experiment evidence after67 is terminal.

No model or raw media copying; no CUDA initialization or fabricated response rows.
Figures describe their actual endpoints, independently of the number requested
for the original end-to-end protocol.
"""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess

R = Path('/home/ws/work/kv_video_exp')
D = R/'research'
B = R/'runs/matrix_transfer_67'
O = R/'deliverables/TideKV_Evidence_68'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for data in iter(lambda: f.read(1024*1024), b''):
            h.update(data)
    return h.hexdigest()


def write(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n')


def csv_write(p, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
                        for k, v in row.items()})


def plots(a67, w21, w22):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    dest = O/'figures'; dest.mkdir()
    index = []

    def save(fig, name, caption, sources):
        fig.tight_layout()
        for suffix in ('pdf', 'svg', 'png'):
            fig.savefig(dest/(name+'.'+suffix), dpi=150, bbox_inches='tight')
        plt.close(fig)
        index.append(dict(id=name, caption=caption, sources=sources))

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.7))
    m = a67['journal_peak']
    vals = [m['old_bytes']/2**20, m['borrowed_bytes']/2**20]
    axes[0].bar(['Private journal', 'Borrowed history'], vals, color=['#83939d', '#007f86'])
    axes[0].set_ylabel('Peak owned journal (MiB)')
    axes[0].set_title('Matrix: exact rollback')
    for i, value in enumerate(vals):
        axes[0].text(i, value+8, f'{value:.2f}', ha='center')
    axes[0].set_ylim(0, max(vals)*1.16)
    rows = [x for x in w21['memory'] if x['episode'] == 466 and x['arm'] in ('atomic_P4', 'progressive_P4')]
    vals = [x['sampled_owned_highwater_bytes']/2**20 for x in rows]
    axes[1].bar(['Atomic', 'Progressive'], vals, color=['#83939d', '#007f86'])
    axes[1].set_ylabel('Peak private owned data (MiB)')
    axes[1].set_title('Waypoint: progressive retirement')
    for i, value in enumerate(vals):
        axes[1].text(i, value+0.7, f'{value:.2f}', ha='center')
    axes[1].set_ylim(0, max(vals)*1.16)
    save(fig, '01_version_memory',
         'Different owned-memory metrics in two backends, not whole-card savings. Matrix67 fresh inputs; Waypoint21 accepted batch, episode467 has identical owned peaks.',
         ['Matrix_Transfer_67_analysis.json', 'Waypoint_Continuation_21_summary.json', 'Waypoint_Review_21_Verbal_01_summary.json'])

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, contrast, title in zip(axes,
            ['borrowed_net_vs_ordinary', 'borrowed_vs_old_journal'],
            ['Net vs strong ordinary', 'Borrowing vs old journal']):
        for i, ep in enumerate(a67['episodes']):
            value = ep['contrasts'][contrast]
            ax.scatter([i-.11, i, i+.11], value['technical_paired_percent'], color='#aeb6bd', s=15)
            ax.scatter(i, value['episode_median_gain_percent'],
                       color='#007f86' if ep['episode']['scene']=='racing' else '#bd642f', s=43)
        ax.axhline(0, color='#444444', lw=.8)
        ax.set_xticks(range(6), [x['episode']['scene'].replace('ancient-egypt', 'Egypt')+'\n'+str(x['episode']['index']) for x in a67['episodes']])
        ax.set_ylabel('Service FPS change (%)')
        ax.set_title(title)
    save(fig, '02_fresh_episode_effects',
         'Six independent command/noise episodes; grey points are three technical pairs, colored dots are episode medians. Full L1 maintenance/drain charged, no presentation or new human-Q claim.',
         ['Matrix_Transfer_67_analysis.json', 'Matrix_Transfer_67_protocol.json'])

    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels = {'borrowed_net_vs_ordinary':'Borrowed ROB / strong ordinary',
              'borrowed_vs_old_journal':'Borrowed / private journal',
              'wavefront_vs_ordinary':'Plain wavefront / strong ordinary',
              'borrowed_checkpoint_vs_wavefront':'Borrowed ROB / plain wavefront'}
    for i, row in enumerate(a67['aggregate']):
        value = row['geometric_mean_gain_percent']
        lo, hi = row['four_contrast_Bonferroni95']
        # Use explicit line endpoints; finite bootstrap quantiles need not bracket the point.
        ax.plot([lo, hi], [i, i], color='#007f86', lw=2)
        ax.scatter(value, i, color='#007f86', s=35)
    ax.axvline(0, color='#444444', lw=.8)
    ax.set_yticks(range(len(a67['aggregate'])), [labels[x['comparison']] for x in a67['aggregate']])
    ax.invert_yaxis(); ax.set_xlabel('Geometric mean service FPS change (%)')
    ax.set_title('Separate concurrency, recovery cost, and borrowing')
    save(fig, '03_component_contrasts',
         'Point estimates aggregate per-episode median log ratios. Finite stratified episode bootstrap, four-contrast Bonferroni intervals; only three new episodes per scene. An exploratory small-sample estimate, not broad-population or latency-tail confidence.',
         ['Matrix_Transfer_67_analysis.json', 'Matrix_Transfer_67_protocol.json'])

    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {'native_P4':'#83939d', 'atomic_P4':'#9975a4',
              'private_progressive_P4':'#bd642f', 'progressive_P4':'#007f86'}
    for arm, color in colors.items():
        rows = [x for x in w22['metrics'] if x['arm']==arm]
        ax.scatter([x['offline_service_fps'] for x in rows],
                   [x['host_batch_gap_ms']['p95'] for x in rows], label=arm, color=color, s=35)
    ax.set_xlabel('Full-cycle service FPS'); ax.set_ylabel('P95 host batch gap (ms)')
    ax.set_title('Waypoint: tail regularity and throughput trade-off')
    ax.legend(fontsize=8, loc='best')
    save(fig, '04_waypoint_host_gap_tradeoff',
         'Cost22 two fixed trajectories, two technical visits each. Host-ready gap, not display gap or action response. Review21 supports the same policy in separate outputs; scores are not assigned to these timing frames.',
         ['Waypoint_Cost_22_summary.json', 'Waypoint_Review_21_Verbal_01_summary.json'])

    # Do not rename the four valid component figures to fill missing response plots.
    write(dest/'INDEX.json', dict(figures=index,
        original_six_figure_requirement_status={
            'critical_path':'Historical trace figures indexed in Requirements66; this package adds component plots.',
            'arrival_phase_correct_response':'Current-method semantic labels/presentation unavailable; not substituted.',
            'response_CDF_deadline':'Host proxy evidence only; no current correct-response CDF fabricated.',
            'stall_response_Pareto':'Host gap/service trade-off is shown with its actual endpoints, not a response Pareto.',
            'ablation_intervals':'Fresh-input service component contrasts provided.',
            'memory_waste_reuse':'Owned-memory measurements provided; forced recovery is not an online acceptance rate.'}))
    return index


def main():
    p = read(D/'TideKV_Evidence_68_protocol.json')
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(), 'Do not run packaging during timing'
    batch = read(B/'status.json')
    assert batch['status']=='completed_transfer67_batch'
    for relative, expected in p['source_sha256'].items():
        assert sha(R/relative)==expected, relative
    a67 = read(R/'reports/TideKV_Matrix_Transfer_67/analysis.json')
    assert a67['status']=='completed_independent_audit'
    assert sha(R/'reports/TideKV_Matrix_Transfer_67/summary.json')==batch['summary_sha256']
    O.mkdir(exist_ok=False)
    evidence = O/'evidence'; evidence.mkdir()
    copied = []
    for relative in p['source_sha256']:
        source = R/relative
        if source.suffix not in ('.json', '.py', '.txt', '.md', '.csv'):
            raise ValueError(('Unexpected evidence type', relative))
        name = p['archive_names'][relative]
        assert '/' not in name
        target = evidence/name
        assert not target.exists()
        shutil.copyfile(source,target)
        copied.append(dict(remote_source=str(source), package_path=str(target.relative_to(O)),
                           bytes=target.stat().st_size, sha256=sha(target)))
    write(O/'SOURCE_INDEX.json', copied)
    source = O/'code'; source.mkdir()
    rp = read(B/'protocol.json')
    for name, expected in rp['research_source_sha256'].items():
        f=B/'sources'/name;assert sha(f)==expected
        shutil.copyfile(f,source/name)
    for name in ['Matrix_Transfer_67_protocol.json','package_tidekv_evidence_68.py','verify_tidekv_evidence_68.py']:
        shutil.copyfile(D/name,source/name)
    write(source/'FROZEN_SOURCE_MANIFEST.json', rp['research_source_sha256'])
    csv_write(O/'runs_67.csv', a67['all_runs'])
    episode_rows=[]
    for ep in a67['episodes']:
        for name, row in ep['contrasts'].items():
            episode_rows.append(dict(episode=ep['episode']['id'],scene=ep['episode']['scene'],
                comparison=name,**row,input_manifest_sha256=ep['input_manifest_sha256']))
    csv_write(O/'paired_episodes_67.csv',episode_rows)
    current = read(D/p['current_results'])
    csv_write(O/'current_results.csv', current['rows'])
    audit = read(D/'TideKV_Requirements_66_summary.json')
    requirements = audit['requirements']
    for row in requirements:
        if row['id']=='E7/statistics':
            row['current_update']='67 completes six new L1 command/noise episodes, not joint online-Q/presentation or large action-event confirmation.'
        elif row['id']=='H1/E1':
            row['current_update']=a67['decision']+'; original response endpoint remains unverified.'
        elif row['id']=='Deliverables':
            row['current_update']='Current indexed component-evidence package68 created; unavailable current response artifacts explicitly listed.'
    csv_write(O/'requirements_status.csv',requirements)
    write(O/'HISTORICAL_RESPONSE_INDEX.json', dict(source=audit['root_deliverables']['responses.jsonl'],
        summary=audit['existing_response_records'], current_response_rows_created=0,
        meaning='unresolved means not judged, not a proven response failure. Separate completed human-quality cohorts remain valid.'))
    raw=[]; environments=[]
    for ep in rp['episodes']:
        folder=B/ep['id']; status=read(folder/'status.json')
        for name in ['launch.json','launch_environment.json','model_config.json']:
            f=folder/name
            environments.append(dict(episode=ep['id'],path=str(f),bytes=f.stat().st_size,sha256=sha(f)))
        for run in status['runs']:
            for name,h in run['files_sha256'].items():
                f=folder/run['label']/name;assert sha(f)==h
                raw.append(dict(run_id=str((folder/run['label']).relative_to(R/'runs')),
                                path=str(f),bytes=f.stat().st_size,sha256=h,
                                scope='L1 numerical/state/recovery record, not a semantic response label.'))
    write(O/'RAW_RECORD_INDEX.json',raw)
    write(O/'ENVIRONMENT_INDEX.json',dict(current_workers=environments,
        historical_root=dict(path=str(R/'ENVIRONMENT.json'),sha256=sha(R/'ENVIRONMENT.json')),
        no_backdated_metadata=True))
    figure_index=plots(a67,read(D/'Waypoint_Continuation_21_summary.json'),
        read(D/'Waypoint_Cost_22_summary.json'))
    for name in [p['reflection'],p['current_results_text']]:shutil.copyfile(D/name,O/name)
    (O/'SEMANTICS_CURRENT.txt').write_text('''Current exact-execution contract

Matrix upstream is pinned by Matrix_Transfer_67_protocol.json. The RTX5080 Sage
runtime, resolution, codec, full maintenance and actual two-step schedule are
shared by all arms. Original per-worker model_config/launch manifests are indexed
in ENVIRONMENT_INDEX.json; no historical launch metadata is backfilled.

The six trajectories are captured with native40 engine cadence and independent
command/model/noise seeds. During L1 timing every conditioning image is already
available. No future user action predictor is present; replay FPS does not measure
independent input arrival or intended local presentation latency.

Native encode, denoise, decode, owned host copies and required clean updates are
retained. Publication and clean-owner fences remain distinct. Two logical ROB
entries include their pending writers/leases; cancellation does not free a slot
before those owners finish. Formal historical dependencies are preserved.

The borrowed journal uses the canonical ring's existing relocated tail. Sink K
and the overwritten ring destination still have private protection. After owner
fences, restore youngest first, restore tail from the still-live borrowed source
before restoring its overwritten destination, restore metadata/codec/RNG and
invalidate derived attention state. Unsupported lifetime/geometry is rejected.

Fixed rejection at40/64/88 qualifies rollback of the two unpublished entries.
It is not an online quality/confidence decision. Each fresh97chunk stream,
discarded suffix and final complete recorded state matches its own native
reference. All timed preparation and final drain are charged; post-run hashing
is outside the timer. No new per-frame Q or semantic-action labels are inferred.
''')
    (O/'README.txt').write_text('''TideKV / 朝汐 — current scoped experiment evidence

This package indexes the accepted historical version-lifecycle evidence and the
fresh-input Matrix67 execution confirmation. The result may be positive or
negative: the source protocol and all predeclared comparisons are preserved.

Start with the included reflection, current results, requirements_status.csv,
paired_episodes_67.csv and figures/INDEX.json. Figure captions state the actual
measurement endpoint. Original requested semantic-response/presentation plots
remain incomplete where the necessary observations do not exist.

No model, raw input arrays, raw RGB, latent tensor, or review video is copied.
All original files remain on5080 at the exact paths in the indexes. Historical
unresolved responses are not filled in or converted into failures. Quality
review batches are separate; fresh67 outputs have exact native parity, not new
absolute human acceptance. Fixed rejection qualifies recovery, not a useful
online rejection rate or a quality confidence policy.

Private journal bytes, allocator peaks, and board memory are separate metrics.
Plain wavefront, shared ordinary preparation, recovery infrastructure, borrowed
history, and internal selection information have separate comparisons.

The complete research goal is not asserted achieved by this package. See the
requirements table for the intended local presentation and joint native-time
quality/application evidence still unverified.
''')
    (O/'REPRODUCE.txt').write_text('''CPU-only integrity/raw-record audit (no model execution):
cd /home/ws/work/kv_video_exp/research
/home/ws/work/kv_video_exp/.venv/bin/python verify_tidekv_evidence_68.py --package /home/ws/work/kv_video_exp/deliverables/TideKV_Evidence_68

One saved-episode technical reproduction; uses the frozen67 native input, creates
a unique new folder and runs all18 reference/qualification/timing paths. It is
not a new independent episode. Keep the GPU idle before starting; source hashes
are checked by the worker. Do not launch during another experiment.

cd /home/ws/work/kv_video_exp/research
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 /home/ws/work/kv_video_exp/.venv/bin/python - <<'PY'
from pathlib import Path
from datetime import datetime, timezone
import subprocess, sys
root=Path('/home/ws/work/kv_video_exp')
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
out=root/'reruns'/('matrix_transfer67_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f'))
out.parent.mkdir(exist_ok=True)
subprocess.run([sys.executable,str(root/'research/probe_matrix_transfer_67.py'),
 '--resources',str(root/'resources'),'--scene','racing','--episode-id','racing_tidekv67_e10',
 '--preset','rtx5080-sage','--steps','1000,500','--first-steps','1000,500','--out',str(out)],check=True)
print(out)
PY

Upstream model source is not copied or modified. Use the exact pinned checkout,
installed environment, existing resources and the run launch manifests. All60
research dependency files and the67 protocol are included in code/ for recovery.
The code snapshot itself is not an excuse to bypass source/resource hash checks.
''')
    manifest={str(f.relative_to(O)):dict(bytes=f.stat().st_size,sha256=sha(f))
              for f in O.rglob('*') if f.is_file()}
    write(O/'manifest.json',manifest)
    result=dict(status='assembled_current_scoped_evidence',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        root=str(O),protocol_sha256=sha(D/'TideKV_Evidence_68_protocol.json'),manifest_sha256=sha(O/'manifest.json'),
        files=len(manifest),payload_bytes=sum(x['bytes'] for x in manifest.values()),figures=len(figure_index),
        run_records=len(a67['all_runs']),paired_episode_contrasts=len(episode_rows),raw_index_records=len(raw),
        new_GPU_runs=0,model_or_raw_media_transfer_bytes=0,goal_complete=False)
    write(O/'receipt.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
