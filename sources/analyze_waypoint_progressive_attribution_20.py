"""Existing-artifact attribution: publication versus split/monolithic numerics."""
import json
from pathlib import Path
import torch
from probe_waypoint_confirmation_08 import sha, write

R = Path('/home/ws/work/kv_video_exp')
B = R / 'runs/waypoint_progressive_20'
O = R / 'reports/Waypoint_Progressive_Attribution_20'


def main():
    assert not torch.cuda.is_initialized()
    source = []
    cases = []
    for parent in [164, 168]:
        data = {}
        for arm in ['interleaved_progressive', 'atomic_interleaved', 'native_P4']:
            record = json.loads((B / f'parent{parent}_{arm}.json').read_text())
            item = record['raw_artifact']
            assert sha(Path(item['path'])) == item['sha256']
            source.append(item)
            data[arm] = torch.load(item['path'], map_location='cpu', weights_only=False)['corrections']
        split, atomic, native = (data[k] for k in ['interleaved_progressive', 'atomic_interleaved', 'native_P4'])
        assert all(torch.equal(split[j], atomic[j]) for j in range(24))
        layers = []
        for j in range(24):
            x, y = split[j].float(), native[j].float()
            delta2 = float((x - y).square().sum(dtype=torch.float64))
            reference2 = float(y.square().sum(dtype=torch.float64))
            layers.append(dict(layer=j, written=parent % (8 if j % 4 == 3 else 1) == 0,
                exact=bool(torch.equal(x, y)), delta_squared_sum=delta2,
                reference_squared_sum=reference2, relative_L2=(delta2 / reference2) ** .5))
        eligible = [x for x in layers if x['written']]
        cases.append(dict(parent=parent, progressive_atomic_exact_correction_layers=24,
            split_native_exact_correction_layers=sum(x['exact'] for x in layers),
            eligible_written_layers=len(eligible),
            split_native_written_correction_relative_L2=(sum(x['delta_squared_sum'] for x in eligible) /
                                                        sum(x['reference_squared_sum'] for x in eligible)) ** .5,
            layers=layers))
    result = dict(status='completed_existing_artifact_attribution20', cases=cases,
        interpretation='Both split schedules produce identical complete parent corrections. Their output differences therefore isolate publication timing on these matched states. Original monolithic native corrections differ numerically; no metric is a human quality score.',
        new_GPU_runs=0, CUDA_initialized=torch.cuda.is_initialized(), verified_artifacts=source)
    assert not result['CUDA_initialized']
    O.mkdir(exist_ok=False)
    write(O / 'summary.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
