"""Build the advisor report's independent-method comparison from the timed GPU runs."""
import hashlib
import json
import sys
from pathlib import Path

report = Path(__file__).resolve().parents[1]
repo = report.parents[1]
sys.path.insert(0, str(repo / 'sources'))
from analyze_published_cost_95 import analyze

raw = repo / 'evidence/TideKV_External_95_r62_result.json'
source = json.loads(raw.read_bytes())
assert source['protocol']['window_frames'] == 18
result = analyze(source)
arms = result['arms']
assert result['formal_full_windows'] == result['formal_steady_windows'] == 18
pairs = {(c['method'], c['baseline']): c for c in result['comparisons']}
labels = {
    'native_merged': '原生四步', 'tf_merged': '外部论文算法（独立适配）',
    'row_tf_merged': '同算法＋普通保护（自建）', 'tide_tf_merged': '同算法＋TideKV',
    'row_cancel_tf_merged': '普通保护＋一次撤销', 'tide_cancel_tf_merged': 'TideKV＋一次撤销',
}
lines = [r'\begin{center}\small\begin{tabular}{@{}lrrrr@{}}\toprule',
         r'配置 & 全段 FPS & 稳态 FPS & 稳态显存 GiB & 私有保护 MiB \\\midrule']
for name, label in labels.items():
    arm = arms[name]
    lines.append(f"{label} & {arm['full_episode_FPS_median']:.2f} & {arm['steady_publication_FPS_median']:.2f} & {arm['steady_allocated_peak_MiB_median']/1024:.2f} & {arm['private_snapshot_MiB']:.1f} " + r'\\')
lines.extend([r'\bottomrule\end{tabular}\end{center}',
              r'\note{每组为同一轨迹三轮计时的中位数。全段从开始生成到排空末次维护，稳态统计最后八块的主机发布。撤销组在同一位置丢弃一次未发布候选并重试。}'])

def change(method, baseline):
    c = pairs[method, baseline]
    assert c['steady_eligible_pairs'] == c['full_eligible_pairs'] == 3
    assert all(all(p['output_policy_RNG_equal'].values()) for p in c['pairs'])
    return f"{c['steady_paired_median_FPS_change_percent']:+.3f}"

tide, row = arms['tide_tf_merged'], arms['row_tf_merged']
normal = change('tide_tf_merged', 'row_tf_merged')
cancel = change('tide_cancel_tf_merged', 'row_cancel_tf_merged')
external = change('tide_tf_merged', 'tf_merged')
latencies = [arms[n]['reject_resolution_stream_ms_median'] for n in ['row_cancel_tf_merged', 'tide_cancel_tf_merged']]
full_peaks = [x['full_allocated_peak_MiB_median']/1024 for x in [row, tide]]
retry_audit = json.loads((repo/'evidence/TideKV_External_95_r62_all_attempts.json').read_bytes())
assert retry_audit['raw_sha256'] == hashlib.sha256(raw.read_bytes()).hexdigest()
assert retry_audit['cancel_pairs'] == 3
saved = retry_audit['cancel_median_saved_ms']['ready_rejected_to_retry_publication_ms']
lines.extend(['',f'对同样支持撤销的普通实现，TideKV 的稳态吞吐在正常生成时变化 {normal}\\%，含一次撤销时变化 {cancel}\\%。相对无保护的外部算法，增加 TideKV 恢复功能后稳态吞吐变化 {external}\\%。撤销恢复本身从 {latencies[0]:.2f} ms 降至 {latencies[1]:.2f} ms。普通保护与 TideKV 的全段分配峰值分别为 {full_peaks[0]:.2f} 和 {full_peaks[1]:.2f} GiB。'])
lines.append(f'从被撤销候选已经到达主机，到替代画面发布，三轮配对的中位时间缩短 {saved:.2f} ms。两种实现均生成并丢弃了同一个候选，重试后的输出也相同。')
(report/'data/external_comparison.tex').write_text('\n'.join(lines)+'\n')
provenance = {
    'raw': str(raw.relative_to(repo)),
    'sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
    'protocol_sha256': source['protocol_sha256'],
    'valid_full': result['formal_full_windows'],
    'valid_steady': result['formal_steady_windows'],
    'arms': {name: {'label': label, 'full_fps': arms[name]['full_episode_FPS_median'],
                    'steady_fps': arms[name]['steady_publication_FPS_median'],
                    'steady_GiB': arms[name]['steady_allocated_peak_MiB_median'] / 1024,
                    'private_MiB': arms[name]['private_snapshot_MiB']}
             for name, label in labels.items()},
    'pairing': 'median of three within-round FPS ratios',
    'timing': 'CPU publication; first image/text preparation and cache initialization excluded',
    'quality_source': 'evidence/TideKV_External_95_r60_visual.json',
    'rollback_source': 'evidence/TideKV_External_95_r61_analysis.json',
}
(report/'data/external_provenance.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2)+'\n')
