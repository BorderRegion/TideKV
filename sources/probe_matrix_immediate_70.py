"""Finite exact qualification of immediate callback publication; no FPS claim."""
import argparse, gc, json, os, subprocess, traceback
from pathlib import Path
import torch
from matrix_game.scenes import add_model_arguments, resolve_model_arguments
from matrix_game.inference.loader import ModelComponents
from kv_stage_v2_suite import SeededModel, noise_for
from probe_matrix_transfer_67 import fresh_inputs, text_state, write
from kv_spec_signal_suite import state
from long_state_stress import digest
from launch_facts import digest_file
from matrix_immediate_commit_70 import MatrixImmediateCommit70

R = Path('/home/ws/work/kv_video_exp'); D = R/'research'


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(); add_model_arguments(parser)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); resolve_model_arguments(args)
    args.out.mkdir(exist_ok=False)
    p = json.loads((D/'Matrix_Immediate_70_protocol.json').read_text())
    assert tuple(args.steps) == tuple(args.first_steps) == (1000, 500)
    assert args.dit_runtime == 'rtx5080-sage'
    for n, h in p['source_sha256'].items(): assert digest_file(D/n) == h, n
    ep = next(e for e in p['episodes'] if e['scene'] == args.scene)
    status = dict(status='running', pid=os.getpid(), runs=[])
    write(args.out/'status.json', status)
    stream = adapter = None
    try:
        dataset = R/'datasets/matrix_transfer_67'/ep['id']
        manifest = json.loads((dataset/'COMPLETE.json').read_text())
        for n,h in manifest['array_sha256'].items(): assert digest_file(dataset/n) == h
        assert digest_file(dataset/'chunks.jsonl') == manifest['chunks_sha256']
        rows, data = fresh_inputs(dataset, ep)
        base = ModelComponents(args); base.load(); model = SeededModel(base, ep['model_seed'])
        write(args.out/'model_config.json', base.config())
        reference = final_reference = None
        for label in p['cells']:
            out = args.out/label; out.mkdir()
            status['active'] = label; write(args.out/'status.json', status)
            stream = model.stream(profile=False)
            noise = noise_for(stream, rows)
            adapter = None if label == 'native' else MatrixImmediateCommit70(stream, base.gen,
                'borrowed' if label == 'borrowed_reject' else label,
                reject_once=p['rejection_points'] if label == 'borrowed_reject' else ())
            callback_rgb, callback_indices, chunks = [], [], []
            for i in range(97):
                count = len(callback_rgb)
                def callback(rgb):
                    assert stream.index == i and len(callback_rgb) == count
                    callback_indices.append(i); callback_rgb.append(rgb)
                chunk = (adapter.push if adapter else stream.push)(data[i],
                    frame_start=rows[i]['frame_start'], initial_noise=noise[i], on_rgb=callback)
                assert len(callback_rgb) == count + 1 and callback_rgb[-1] is chunk.rgb
                chunks.append(chunk)
            if adapter: adapter.close()
            torch.cuda.synchronize()
            outputs = [dict(index=c.index, rgb=digest(c.rgb), latent=digest(c.latent)) for c in chunks]
            final = dict(state(stream, model), text_derived=text_state(stream, model))
            assert callback_indices == list(range(97))
            assert [digest(x) for x in callback_rgb] == [x['rgb'] for x in outputs]
            if reference is None: reference, final_reference = outputs, final
            assert outputs == reference and final == final_reference
            attempts = [] if adapter is None else adapter.rows
            rejections = [] if adapter is None else adapter.rejections
            assert len(attempts) == (0 if adapter is None else 65 + len(rejections))
            assert [x['index'] for x in attempts if not x['rejected']] == ([] if adapter is None else list(range(32, 97)))
            assert all(x['started_ns'] <= x['callback_ns'] <= x['external_callback_end_ns'] <= x['returned_ns'] for x in attempts)
            assert [x['index'] for x in rejections] == (p['rejection_points'] if label == 'borrowed_reject' else [])
            write(out/'outputs.json', outputs); write(out/'final_state.json', final)
            write(out/'attempts.json', attempts); write(out/'rejections.json', rejections)
            result = dict(label=label, callback_count=97, exact_outputs=True, exact_recorded_state=True,
                callbacks_inside_original_push=True, rejected_before_publication=len(rejections),
                pending_clean_publications=sum(x['clean_ready_at_publication'] is False and not x['rejected'] for x in attempts),
                peak_journal_bytes=0 if adapter is None else adapter.peak_journal_bytes,
                peak_live_slots=0 if adapter is None else adapter.peak_live_slots,
                files_sha256={n:digest_file(out/n) for n in ['outputs.json','final_state.json','attempts.json','rejections.json']})
            status['runs'].append(result); write(args.out/'status.json', status)
            stream.close(); stream = adapter = None
            del chunks, callback_rgb, outputs, final
            gc.collect()
        status.update(status='completed', active=None); write(args.out/'status.json', status)
    except BaseException:
        status.update(status='failed', error=traceback.format_exc()); write(args.out/'status.json', status)
        raise
    finally:
        if stream is not None: stream.close()


if __name__ == '__main__': main()
