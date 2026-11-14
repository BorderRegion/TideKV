"""Frozen six-case operator qualification on5080; no model/FPS claims."""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

R = Path('/home/ws/work/kv_video_exp')
D = R / 'research'
B = R / 'runs/waypoint_attention_operator_16'
PROTOCOL_SHA = 'bbc4ae8124541801e1b60422207bd076f30f32556b9c403cb1ee4273e6cea74a'
SOURCE_SHA = 'dc071f2cb082a3c7ba8a0881d2150892eabc0e6fc02bc70a77ddd14201205a28'
FILES = ['Waypoint_Attention_16_Operator_protocol.json', 'waypoint_packed_attention_index_16.py',
         'check_waypoint_attention_index_16.py', 'waypoint_packed_attention_16.py',
         'probe_waypoint_attention_operator_16.py', 'launch_waypoint_attention_operator_16.py']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(path, data): path.write_text(json.dumps(data, indent=2) + '\n')


def main():
    assert sha(D / FILES[0]) == PROTOCOL_SHA
    pinned = D / 'Waypoint_Official_Source_01/src/model/kv_cache.py'
    assert sha(pinned) == SOURCE_SHA
    B.mkdir(exist_ok=False)
    (B / 'sources').mkdir()
    state = dict(status='preflight', pid=os.getpid(), created_utc=utc(), cases=[])
    def save(**kwargs):
        state.update(kwargs, updated_utc=utc()); write(B / 'status.json', state)
    save()
    try:
        manifest = []
        for name in FILES:
            src = D / name; dst = B / 'sources' / name; shutil.copyfile(src, dst)
            manifest.append(dict(path=str(src), frozen_path=str(dst), sha256=sha(dst), bytes=dst.stat().st_size))
        shutil.copyfile(pinned, B / 'sources/pinned_kv_cache.py')
        manifest.append(dict(path=str(pinned), frozen_path=str(B / 'sources/pinned_kv_cache.py'), sha256=SOURCE_SHA))
        write(B / 'source_manifest.json', dict(protocol_sha256=PROTOCOL_SHA, files=manifest))
        result = subprocess.run([sys.executable, str(D / 'check_waypoint_attention_index_16.py')],
            check=True, capture_output=True, text=True)
        cpu = json.loads(result.stdout); assert cpu['status'] == 'passed_CPU_source_index_contract'
        write(B / 'CPU_preflight.json', cpu)
        # Load the frozen adapter snapshots, not potentially edited live files.
        sys.path.insert(0, str(B / 'sources'))
        import torch
        from torch.nn.attention import sdpa_kernel, SDPBackend
        from torch.nn.attention.flex_attention import flex_attention
        from waypoint_packed_attention_16 import packed_flash_attention, audit_mask
        spec = importlib.util.spec_from_file_location('pinned_cache_operator16', B / 'sources/pinned_kv_cache.py')
        module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        assert torch.cuda.is_available()
        assert torch.backends.cuda.is_flash_attention_available(), 'Installed FLASH_ATTENTION unavailable; stop'
        torch.manual_seed(1601); torch.cuda.manual_seed_all(1601)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        protocol = json.loads((B / 'sources' / FILES[0]).read_text())
        assert torch.__version__ == protocol['environment']['torch']
        assert torch.version.cuda == protocol['environment']['cuda']
        assert 'RTX 5080' in torch.cuda.get_device_name()
        write(B / 'environment.json', dict(torch=torch.__version__, cuda=torch.version.cuda,
            device=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability(),
            reference_float32_matmul_precision=torch.get_float32_matmul_precision(),
            source_sha256=SOURCE_SHA, protocol_sha256=PROTOCOL_SHA))
        native = torch.compile(flex_attention, fullgraph=True, dynamic=False)
        candidate = torch.compile(packed_flash_attention, fullgraph=True, dynamic=False)

        def metrics(actual, reference):
            delta = actual.float() - reference
            return dict(relative_L2=(delta.norm() / reference.norm().clamp_min(1e-12)).item(),
                        max_abs=delta.abs().max().item(), rms=delta.square().mean().sqrt().item())

        with torch.inference_mode(), sdpa_kernel(backends=[SDPBackend.FLASH_ATTENTION]):
            flags = dict(flash=torch.backends.cuda.flash_sdp_enabled(),
                         math=torch.backends.cuda.math_sdp_enabled(),
                         efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                         cudnn=torch.backends.cuda.cudnn_sdp_enabled())
            assert flags == dict(flash=True, math=False, efficient=False, cudnn=False)
            save(status='running_operator_cases', backend_flags=flags)
            for ordinal, case in enumerate(protocol['budget']['cases']):
                save(current_case=case['name'], phase='allocation_and_mask')
                with torch.device('cuda'):
                    layer = module.LayerKVCache(1, 16, case['history'] * 512, 64,
                        torch.bfloat16, 512, case['dilation'])
                q = torch.randn((1, 32, 512, 64), device='cuda', dtype=torch.bfloat16)
                q = (q.float() * q.float().square().mean(-1, keepdim=True).rsqrt()).to(torch.bfloat16)
                payload = torch.randn((2, 1, 16, 512, 64), device='cuda', dtype=torch.bfloat16)
                payload[0] = (payload[0].float() * payload[0].float().square().mean(-1, keepdim=True).rsqrt()).to(torch.bfloat16)
                pos = {'f_pos': torch.full((1, 512), case['frame'], device='cuda', dtype=torch.long)}
                phase = case['frame'] % 8 == 0
                # Reset/cold state must not silently enter the steady candidate.
                layer.reset()
                k, v, cold = layer.upsert(payload, pos, True)
                try: audit_mask(cold, layer._mask_written, layer.capacity, phase)
                except RuntimeError: cold_rejected = True
                else: raise RuntimeError('Cold-state candidate activation unexpectedly accepted')
                layer.reset(); layer.kv.normal_()
                normalized = layer.kv[0].float()
                layer.kv[0] = (normalized * normalized.square().mean(-1, keepdim=True).rsqrt()).to(torch.bfloat16)
                del normalized
                # Poison unreachable physical history to expose accidental reads.
                layer.kv[:, :, :, 16 * 512:layer.L].fill_(25.)
                layer.written[:16 * 512] = True
                k, v, bm = layer.upsert(payload, pos, case['frozen'])
                selected = audit_mask(bm, layer._mask_written, layer.capacity, phase)
                snapshot = [layer.kv.clone(), layer.written.clone(), layer._mask_written.clone()]
                torch.cuda.reset_peak_memory_stats()
                save(phase='compile_and_compare')
                baseline = native(q, k, v, block_mask=bm, enable_gqa=True).clone()
                out1 = candidate(q, k, v, bm, phase, True).clone()
                out2 = candidate(q, k, v, bm, phase, True).clone()
                torch.cuda.synchronize()
                # The reference uses the source token mask, not candidate indices.
                ref_indices = layer._mask_written.nonzero().flatten()
                rk = k.index_select(2, ref_indices).float().repeat_interleave(2, dim=1)
                rv = v.index_select(2, ref_indices).float().repeat_interleave(2, dim=1)
                query_indices = torch.tensor([0, 1, 127, 128, 255, 256, 510, 511], device='cuda')
                rq = q.index_select(2, query_indices).float()
                reference = ((rq @ rk.transpose(-2, -1)) / 8.).softmax(-1) @ rv
                native_error = metrics(baseline.index_select(2, query_indices), reference)
                candidate_error = metrics(out1.index_select(2, query_indices), reference)
                row = dict(ordinal=ordinal, **case, selected_tokens=selected.numel(), cold_rejected=cold_rejected,
                    gather_output_payload_bytes=2 * 16 * selected.numel() * 64 * 2,
                    logical_gather_read_plus_write_bytes=4 * 16 * selected.numel() * 64 * 2,
                    native_to_reference=native_error, candidate_to_reference=candidate_error,
                    candidate_to_native=metrics(out1, baseline.float()), repeat_exact=torch.equal(out1, out2),
                    canonical_state_unchanged=all(torch.equal(a, b) for a, b in
                        zip(snapshot, [layer.kv, layer.written, layer._mask_written], strict=True)),
                    diagnostic_peak_allocated_bytes=torch.cuda.max_memory_allocated())
                state['cases'].append(row); save()
                limits = protocol['numerical_limits_per_case_for_both_native_and_candidate']
                for error in [native_error, candidate_error]:
                    assert error['relative_L2'] <= limits['relative_L2_to_FP32_reference_max'], row
                    assert error['max_abs'] <= limits['max_abs_to_FP32_reference_max'], row
                assert row['canonical_state_unchanged'] and row['repeat_exact'], row
                if ordinal == len(protocol['budget']['cases']) - 1:
                    save(phase='verify_actual_dispatch')
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA], record_shapes=False,
                            with_stack=False, profile_memory=False) as prof:
                        dispatched = candidate(q, k, v, bm, phase, True).clone()
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(str(B / 'operator_trace.json'))
                    trace = json.loads((B / 'operator_trace.json').read_text())
                    names = sorted(set(e['name'] for e in trace['traceEvents'] if e.get('cat') == 'kernel'))
                    flash = [n for n in names if 'flash' in n.lower() and 'fwd' in n.lower()]
                    write(B / 'dispatch.json', dict(kernel_names=names, flash_forward_names=flash,
                        trace_sha256=sha(B / 'operator_trace.json'), backend_flags=flags))
                    assert flash, 'Actual CUDA flash forward kernel not witnessed; stop'
                    assert torch.equal(dispatched, out1)
                    assert all(torch.equal(a, b) for a, b in zip(snapshot,
                        [layer.kv, layer.written, layer._mask_written], strict=True))
                    del dispatched
                del layer, q, payload, pos, k, v, cold, bm, selected, snapshot, baseline, out1, out2
                del ref_indices, rk, rv, query_indices, rq, reference
                torch.cuda.empty_cache()
        save(status='completed_operator16_qualification', qualified_for_actualmodel_preparation=True,
            actualmodel_runs=0, speedup_measured=False, human_quality_qualified=False)
        write(B / 'summary.json', state)
    except BaseException:
        save(status='failed_operator16', error=traceback.format_exc())
        raise


if __name__ == '__main__': main()
