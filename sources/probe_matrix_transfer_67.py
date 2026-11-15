"""Fresh-input confirmation of frozen58 exact execution; no new online policy or Q labels."""
import argparse
from collections import deque
from contextlib import nullcontext
import gc
import json
import os
from pathlib import Path
import random
import subprocess
import time
import traceback
import torch
from matrix_game.scenes import add_model_arguments, resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from kv_stage_v2_suite import SeededModel, noise_for, push
import numpy as np
from PIL import Image
from matrix_game.inference.preprocessing import frames_to_tensor

def fresh_inputs(dataset, ep):
    rows = [json.loads(line) for line in (dataset/'chunks.jsonl').read_text().splitlines()]
    assert len(rows) == 97
    assert all(row['noise_seed'] == ep['noise_seed_base']+i for i,row in enumerate(rows))
    data = [frames_to_tensor([Image.fromarray(x) for x in np.load(dataset/f'chunk_{i:03}.npy')]) for i in range(97)]
    return rows, data
from kv_spec_signal_suite import state as base_state
from long_state_stress import digest
from launch_facts import capture, digest_file
from matrix_wavefront_stream_01 import WavefrontStreamDispatcher
from matrix_wavefront_rob_journal_01 import PhasedJournalCapture, writer_fences
from rob_pool_publish_v3 import ROBPool
from matrix_borrowed_tail_journal_58 import borrowed_tail_journals

R = Path('/home/ws/work/kv_video_exp'); D = R/'research'


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    tmp.replace(path)


def text_state(stream, model):
    return digest([vars(model.gen._text[id(c['k'])]) for c in stream.xc])


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(); add_model_arguments(parser)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--episode-id', required=True)
    args = parser.parse_args(); resolve_model_arguments(args)
    args.out.mkdir(exist_ok=False)
    status = dict(status='running_transfer67', pid=os.getpid(),
                  runs=[], goal_complete=False)
    def progress(phase, **kw):
        status.update(phase=phase, **kw); write(args.out/'status.json', status)
        print(phase, kw, flush=True)
    stream = None; managers = {}
    try:
        protocol_path = D/'Matrix_Transfer_67_protocol.json'
        p = json.loads(protocol_path.read_text())
        assert args.scene in p['scenes'] and args.dit_runtime == 'rtx5080-sage'
        assert tuple(args.steps) == tuple(args.first_steps) == (1000, 500)
        src = R/'src/Matrix-Game-4'
        assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=src,
                                       text=True).strip() == p['matrix_commit']
        assert not subprocess.check_output(['git', 'status', '--porcelain'],
                                           cwd=src, text=True).strip()
        assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                    '--format=csv,noheader'], text=True).strip()
        for name, sha in p['research_source_sha256'].items():
            assert digest_file(D/name) == sha
        ep = next(e for e in p['episodes'] if e['id'] == args.episode_id)
        assert ep['scene'] == args.scene
        dataset = R/'datasets/matrix_transfer_67'/ep['id']
        ref_outputs = ref_state = None
        manifest = json.loads((dataset/'COMPLETE.json').read_text())
        for name, sha in manifest['array_sha256'].items():
            assert digest_file(dataset/name) == sha
        assert digest_file(dataset/'chunks.jsonl') == manifest['chunks_sha256']
        write(args.out/'protocol.json', p)
        facts = capture(R, args.scene, args.out.parent.name+'_'+args.out.name, dataset)
        write(args.out/'launch.json', facts)
        (args.out/'launch_environment.json').write_bytes((R/facts['environment_snapshot_path']).read_bytes())
        progress('loading')
        base = ModelComponents(args); base.load(); model = SeededModel(base, ep['model_seed'])
        write(args.out/'model_config.json', base.config()); rows, data = fresh_inputs(dataset, ep)
        cells = [tuple(cell) for cell in p['cells']]
        order = [(-2, 'native', 'plain')] + [(-1, method, arm) for method, arm in cells]
        order.append((-1, 'wavefront', 'borrowed_reject'))
        rng = random.Random(ep['order_seed'])
        for repeat in range(p['measured_repeats']):
            grid = list(cells); rng.shuffle(grid)
            order.extend((repeat, method, arm) for method, arm in grid)
        for repeat, method, arm in order:
            label = f'r{repeat}_{method}_{arm}'; folder = args.out/label; folder.mkdir()
            progress('running', active_label=label)
            stream = model.stream(profile=False); noises = noise_for(stream, rows)
            outputs = [push(stream, data, rows, noises, i) for i in range(32)]
            torch.cuda.synchronize()
            before_text = text_state(stream, model)
            if method != 'native' and method not in managers:
                managers[method] = WavefrontStreamDispatcher(base.gen, stream, method, p['group_size'])
            active_manager = managers.get(method)
            manager_cm = active_manager.install(stream) if active_manager else nullcontext()
            capture_journals = PhasedJournalCapture(stream, base.gen, active_manager)
            pool = ROBPool([{} for _ in range(p['capacity'])],
                           next_position=32, history='31') if arm != 'plain' else None
            queue = deque(); attempts = []; recoveries = []; rejected_outputs = []
            already_rejected = set(); peak_slots = 0; max_journal_bytes = 0; max_borrowed_alias_bytes = 0
            captures_before = [base.gen.graphs.captures, active_manager.captures() if active_manager else 0]
            torch.cuda.reset_peak_memory_stats(); started = time.monotonic_ns()
            with manager_cm, (borrowed_tail_journals() if arm.startswith('borrowed_') else nullcontext()), (capture_journals.install() if pool else nullcontext()):
                if pool is None:
                    for i in range(32, 97):
                        outputs.append(push(stream, data, rows, noises, i))
                else:
                    while stream.index < 97 or queue:
                        while stream.index < 97 and len(queue) < p['capacity']:
                            pool.reap()
                            if not any(e.state == 'free' for e in pool.entries):
                                # Retiring slots remain unavailable until ALL old
                                # model/restoration writers have completed.
                                for e in pool.entries:
                                    if e.state == 'retiring':
                                        for event in e.events:
                                            if not event.query(): event.synchronize()
                                pool.reap()
                            i = stream.index
                            ticket, payload = pool.admit(i, parent=str(i-1))
                            journal = capture_journals.begin()
                            chunk = push(stream, data, rows, noises, i)
                            capture_journals.end()
                            publication, clean = writer_fences(active_manager, chunk)
                            pool.seal(ticket, [publication, clean], publication_events=[publication])
                            lease, _, _ = pool.lease(ticket)
                            payload.update(chunk=chunk, journal=journal)
                            queue.append(dict(ticket=ticket, lease=lease, journal=journal,
                                              chunk=chunk, publication=publication, clean=clean))
                            attempts.append(dict(index=i, epoch=pool.epoch,
                                slot=ticket.slot, generation=ticket.generation,
                                journal_bytes=journal.bytes, groups=list(journal.groups)))
                            peak_slots = max(peak_slots, len(queue))
                            max_journal_bytes = max(max_journal_bytes, sum(t['journal'].bytes for t in queue))
                            max_borrowed_alias_bytes = max(max_borrowed_alias_bytes, sum(getattr(part, 'borrowed_bytes', 0) for t in queue for part in t['journal'].parts))
                        head = queue[0]['chunk'].index
                        reject = (arm in ('forced_reject', 'borrowed_reject') and head in p['rejection_points']
                                  and head not in already_rejected)
                        if reject:
                            discarded = list(queue)
                            assert len(discarded) == p['capacity']
                            prefix = pool.next_position
                            for task in reversed(discarded): task['journal'].restore()
                            restored = torch.cuda.Event(); restored.record()
                            for task in discarded:
                                pool.cancel(task['ticket'])
                                pool.release(task['ticket'], task['lease'], restored)
                                rejected_outputs.append(task['chunk'])
                                pool.entry(task['ticket']).payload.clear()
                            queue.clear(); pool.advance_epoch(); pool.reap()
                            assert stream.index == prefix == head
                            already_rejected.add(head)
                            recoveries.append(dict(head=head, discarded=[t['chunk'].index for t in discarded],
                                next_position=pool.next_position, history=pool.history, epoch=pool.epoch,
                                restored_before_reuse=True))
                            del discarded, task, chunk
                            journal = None
                        else:
                            task = queue.popleft(); chunk = task['chunk']
                            assert pool.commit(task['ticket'], accept=lambda _: True,
                                               new_history=str(chunk.index))
                            outputs.append(chunk)
                            pool.release(task['ticket'], task['lease'], task['publication'])
                            pool.entry(task['ticket']).payload.clear(); pool.reap()
                            del task, chunk
                            journal = None
            torch.cuda.synchronize(); ended = time.monotonic_ns()
            peak_allocated = torch.cuda.max_memory_allocated()
            peak_reserved = torch.cuda.max_memory_reserved()
            if pool:
                pool.reap(); assert all(e.state == 'free' for e in pool.entries)
            captures_after = [base.gen.graphs.captures, active_manager.captures() if active_manager else 0]
            records = [dict(index=c.index, latent=digest(c.latent), rgb=digest(c.rgb)) for c in outputs]
            rejected_records = [dict(index=c.index, latent=digest(c.latent), rgb=digest(c.rgb)) for c in rejected_outputs]
            final = dict(base_state(stream, model), text_derived=text_state(stream, model))
            assert [c.index for c in outputs] == list(range(97))
            if ref_outputs is None:
                assert repeat == -2 and method == 'native' and arm == 'plain'
                ref_outputs, ref_state = records, final
            assert records == ref_outputs and final == ref_state and before_text == final['text_derived']
            assert all(r == ref_outputs[r['index']] for r in rejected_records)
            assert sorted(already_rejected) == (p['rejection_points'] if arm in ('forced_reject', 'borrowed_reject') else [])
            if repeat >= 0: assert captures_before == captures_after, 'CUDA capture in measured recovery'
            write(folder/'outputs.json', records); write(folder/'rejected_outputs.json', rejected_records)
            write(folder/'final_state.json', final); write(folder/'attempts.json', attempts)
            write(folder/'recoveries.json', recoveries)
            dispatch = [] if active_manager is None else list(active_manager.records)
            write(folder/'dispatch.json', dispatch)
            result = dict(label=label, repeat=repeat, timing_eligible=repeat >= 0,
                episode_id=ep['id'], scene=ep['scene'], method=method, arm=arm, started_ns=started, ended_ns=ended, wall_seconds=(ended-started)/1e9,
                output_frames=260, fps=260e9/(ended-started), attempted_chunks=65+len(rejected_records),
                published_chunks=65, forced_recoveries=len(recoveries), peak_slots=peak_slots,
                max_live_journal_bytes=max_journal_bytes, max_borrowed_alias_bytes=max_borrowed_alias_bytes, peak_allocated=peak_allocated,
                peak_reserved=peak_reserved, exact_outputs=True, exact_complete_state=True,
                exact_discarded_outputs=True, captures_before=captures_before, captures_after=captures_after,
                files_sha256={name:digest_file(folder/name) for name in ['outputs.json',
                    'rejected_outputs.json', 'final_state.json', 'attempts.json', 'recoveries.json', 'dispatch.json']})
            status['runs'].append(result); write(args.out/'status.json', status)
            stream.close(); stream = None
            del outputs, records, rejected_outputs, rejected_records, final, queue, pool, attempts, capture_journals
            gc.collect()
        for manager in managers.values(): manager.clear()
        for name, sha in p['research_source_sha256'].items(): assert digest_file(D/name) == sha
        assert len(status['runs']) == p['runs_per_episode']
        progress('done', status='completed_transfer67', active_label=None)
    except BaseException:
        progress('failed', status='failed_transfer67', error=traceback.format_exc())
        raise
    finally:
        if stream is not None: stream.close()


if __name__ == '__main__': main()
