"""CPU counterfactual using the pinned cache and pool implementation.

Real cache upsert/masking, publication, version restore, advance and retirement;
the neural segment is replaced by an observer. This checks read semantics, not
model outputs, quality, GPU memory or latency.
"""
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from tensordict import TensorDict
import waypoint_versioned_pool_03 as versioned
from waypoint_progressive_pool_20 import ProgressiveVersionedPool

R = Path('/home/ws/work/kv_video_exp')
D = R/'research'
OUT = R/'reports/TideKV_Dependency_02'
PROTOCOL = D/'TideKV_Dependency_02_protocol.json'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')


class RequiredOnlyPool(ProgressiveVersionedPool):
    """Exact parent read set, known at admission; no learned forecast."""
    protection = True

    def publish_provisional(self, frame):
        self.check()
        if frame != self.latest + 1:
            raise RuntimeError('Nonsequential publication')
        t = self.task
        if t is not None and frame > t.deadline:
            raise RuntimeError('Expired task')
        for j, layer in enumerate(self.cache.layers):
            if frame % layer.pinned_dilation:
                continue
            slot = versioned.slot_for(layer, frame)
            if t is not None and j >= 6*t.next_part and self.protection:
                excluded = t.frame % layer.pinned_dilation == 0 and slot == versioned.slot_for(layer, t.frame)
                read_old = bool(t.written[j][slot*layer.tpf:(slot+1)*layer.tpf].any()) and not excluded
                if read_old:
                    old = t.old.setdefault(j, {})
                    if slot not in old:
                        old[slot] = versioned.slot_view(layer, slot).clone()
            versioned.slot_view(layer, slot).copy_(layer.kv[:, :, :, layer.L:])
            layer.written[slot*layer.tpf:(slot+1)*layer.tpf].fill_(True)
            self.owners[j][slot] = frame
        self.latest = frame
        self.account()


class NoProtectionPool(RequiredOnlyPool):
    protection = False


def fixture(cache_module, parent, cls):
    # Exact address/mask geometry; tensor width reduced for a CPU-only read audit.
    cfg = SimpleNamespace(height=8, width=16, local_window=16, global_window=128,
        global_attn_period=4, global_attn_offset=-1, n_layers=24,
        n_kv_heads=1, d_model=1, n_heads=1, global_pinned_dilation=8)
    cache = cache_module.StaticKVCache(cfg, 1, torch.float32)
    engine = SimpleNamespace(kv_cache=cache, model=None)
    pool = cls(engine)
    # Materialize deterministic history for a consecutive pre-parent stream.
    # No model generation, future-input prediction or fake performance timing.
    for frame in range(parent):
        for j, layer in enumerate(cache.layers):
            if frame % layer.pinned_dilation == 0:
                s = versioned.slot_for(layer, frame)
                versioned.slot_view(layer, s).fill_(10000*j+frame+1)
                layer.written[s*layer.tpf:(s+1)*layer.tpf].fill_(True)
                pool.owners[j][s] = frame
    pool.latest = parent-1
    return pool


def pos(layer, frame):
    return TensorDict({'f_pos': torch.full((1,layer.tpf), frame, dtype=torch.long)}, batch_size=[1,layer.tpf])


def provisional_tails(pool, frame):
    for j, layer in enumerate(pool.cache.layers):
        value = torch.full_like(layer.kv[:,:,:,layer.L:], 10000*j+frame+1)
        layer.upsert(value, pos(layer,frame), True)


def execute(cache_module, parent, arm):
    cls = {'existing':ProgressiveVersionedPool, 'minimal':RequiredOnlyPool,
           'unprotected':NoProtectionPool, 'upfront':ProgressiveVersionedPool}[arm]
    pool = fixture(cache_module,parent,cls)
    provisional_tails(pool,parent)
    gold = [l.kv[:,:,:,:l.L].clone() for l in pool.cache.layers]
    masks = [l._mask_written.clone() for l in pool.cache.layers]
    calls=[]; timeline=[]; peak_old=0; required_peak=0; total_consumed=0
    lease=pool.begin(torch.ones(1),{'frame_idx':torch.tensor([[parent]])},parent)
    # Skip neural prepare only; execute the real advance/restore/retire methods.
    pool.task.x=torch.ones(1);pool.task.v=torch.ones(1)
    pool.task.cond=torch.ones(1);pool.task.ctx={};pool.task.rope=None
    pool.task.pos=pos(pool.cache.layers[0],parent)

    def observer(model,cache,start,x,v,position,cond,ctx,rope):
        cache.set_frozen(True)
        for j in range(start,start+6):
            layer=cache.layers[j]
            value=torch.full_like(layer.kv[:,:,:,layer.L:],-10000*j-parent-1)
            layer.upsert(value,position,True)
            expected_mask=masks[j]
            assert torch.equal(layer._mask_written,expected_mask),('mask mismatch',parent,arm,j)
            slots=[]
            for s in range(layer.num_buckets):
                if expected_mask[s*layer.tpf:(s+1)*layer.tpf].any():
                    expected=gold[j][:,:,:,s*layer.tpf:(s+1)*layer.tpf]
                    actual=versioned.slot_view(layer,s)
                    if not torch.equal(actual,expected):
                        slots.append(dict(slot=s,expected_marker=float(expected.flatten()[0]),actual_marker=float(actual.flatten()[0])))
            calls.append(dict(layer=j,parent=parent,at=pool.latest,group=start//6,
                              mismatched_slots=slots))
        return x+1,v+1

    def record(frame):
        nonlocal peak_old,required_peak,total_consumed
        task=pool.task
        actual=[];needed=[]
        if task is not None:
            actual=[(j,s) for j,old in task.old.items() for s in old]
            for j in range(6*task.next_part,24):
                layer=pool.cache.layers[j]
                for s in range(layer.num_buckets):
                    active=masks[j][s*layer.tpf:(s+1)*layer.tpf].any()
                    changed=not torch.equal(versioned.slot_view(layer,s),gold[j][:,:,:,s*layer.tpf:(s+1)*layer.tpf])
                    if active and changed: needed.append((j,s))
            if arm=='minimal':assert set(actual)==set(needed),(parent,frame,actual,needed)
            if arm=='existing':assert set(needed)<=set(actual),(parent,frame,actual,needed)
            group=task.next_part
            consumes=[s for j,s in needed if group*6<=j<group*6+6]
            total_consumed+=len(consumes)
        peak_old=max(peak_old,len(actual));required_peak=max(required_peak,len(needed))
        timeline.append(dict(frame=frame,next_group=None if task is None else task.next_part,
                             actual_old_slots=actual,required_old_slots=needed))

    with patch.object(versioned,'segment',observer):
        if arm=='upfront':
            for _ in range(4):pool.advance(lease)
        for part in range(4):
            frame=parent+part
            if part:provisional_tails(pool,frame)
            pool.publish_provisional(frame)
            record(frame)
            if arm!='upfront':pool.advance(lease)
            # The consumed layer group no longer needs a saved old history.
            assert not any(j in pool.task.old for j in range(6*part,6*(part+1)))
            pool.retire_group(lease,frame,part)
            assert pool.task is None or not any(j in pool.task.corrections for j in range(6*part,6*(part+1)))
    assert pool.task is None and len(calls)==24
    mismatch=[r for r in calls if r['mismatched_slots']]
    if arm!='unprotected':assert not mismatch,(parent,arm,mismatch)
    signature=[dict(KV=digest(l.kv[:,:,:,:l.L]),written=digest(l.written)) for l in pool.cache.layers]
    return dict(parent=parent,arm=arm,read_layers_checked=24,mismatched_layers=len(mismatch),
                mismatched_slots=sum(len(r['mismatched_slots']) for r in mismatch),
                first_counterexample=mismatch[0] if mismatch else None,
                peak_saved_old_slots=peak_old,peak_required_old_slots=required_peak,
                consumed_old_slot_reads=total_consumed,correction_payload_peak_slots=pool.max_correction_bytes//(2*128*4),
                final_proxy_persistent_signature=signature,timeline=timeline,read_calls=calls)


def main():
    protocol=json.loads(PROTOCOL.read_text())
    assert not OUT.exists(),'Never overwrite an existing audit attempt'
    OUT.mkdir()
    dump(OUT/'status.json',dict(status='running',pid=os.getpid(),protocol_sha256=sha(PROTOCOL)))
    try:
        for path,expected in protocol['source_sha256'].items():assert sha(Path(path))==expected,path
        assert not torch.cuda.is_initialized()
        torch.set_num_threads(1)
        source=D/'Waypoint_Official_Source_01/src/model/kv_cache.py'
        spec=importlib.util.spec_from_file_location('tidekv_pinned_cache',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        # Use the real upstream make_block_mask; the observer never runs attention.
        rows=[]
        with torch.inference_mode(),patch('torch.cuda.current_stream',return_value=SimpleNamespace(cuda_stream=202)):
            for parent in protocol['parents']:
                group={arm:execute(module,parent,arm) for arm in protocol['arms']}
                assert group['existing']['final_proxy_persistent_signature']==group['minimal']['final_proxy_persistent_signature']==group['upfront']['final_proxy_persistent_signature']
                rows.extend(group.values())
        aligned=[r for r in rows if r['parent']>=128 and r['parent']%4==0 and r['arm']=='minimal']
        assert aligned and all(r['peak_required_old_slots']==18 for r in aligned)
        assert all(r['consumed_old_slot_reads']==26 for r in aligned)
        counterexamples=[r for r in rows if r['arm']=='unprotected' and r['mismatched_layers']]
        assert counterexamples,'The no-protection counterfactual did not change any observed read'
        warm=[r for r in rows if r['parent']>=128]
        by_arm={arm:dict(cases=sum(r['arm']==arm for r in rows),
                         mismatched_cases=sum(r['arm']==arm and r['mismatched_layers']>0 for r in rows),
                         mismatched_layer_reads=sum(r['mismatched_layers'] for r in rows if r['arm']==arm),
                         peak_old_slots=max(r['peak_saved_old_slots'] for r in rows if r['arm']==arm)) for arm in protocol['arms']}
        assert not torch.cuda.is_initialized()
        dump(OUT/'detail.json',rows)
        summary=dict(status='completed_CPU_dependency_counterfactual',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            protocol_sha256=sha(PROTOCOL),source_sha256=protocol['source_sha256'],arms=by_arm,
            actual_upstream_cache_upserts=len(rows)*24*5,maintenance_layer_read_checks=len(rows)*24,
            native_slot_bytes=2*1*16*(16*32)*(2048//32)*2,
            aligned_full_history=dict(minimum_peak_old_slots=18,minimum_peak_old_payload_MiB=36,
                old_slot_consumptions_per_parent=26,old_payload_copied_over_parent_MiB=52,
                immediate_group_correction_payload_MiB=12,upfront_all_group_correction_payload_MiB=48),
            sample_counterexample=next(r['first_counterexample'] for r in counterexamples if r['parent']==160),
            current_pool_is_slot_minimal_for_tested_warm_schedule=all(
                next(a for a in rows if a['parent']==r['parent'] and a['arm']=='existing')['peak_saved_old_slots']==r['peak_required_old_slots'] for r in warm if r['arm']=='minimal'),
            CUDA_initialized=False,new_GPU_runs=0,new_model_outputs=0,new_quality_labels=0,
            scope=['True upstream cache/mask and existing pool control flow on reduced CPU tensors.',
                   'Neural segment replaced by read observer; persistent proxy equality is not full model equality.',
                   'Minimal old-slot set assumes fixed schedule, exact parent read view, no recomputation, and current uncompressed slot representation.',
                   'Native byte figures are shape-based projections, not new allocator or performance measurements.',
                   'A nonversioned alternative can finish reads before overwrite; it changes execution timing.',
                   'Different accepted publication/quality semantics may allow other tradeoffs; no universal necessity claim.'],
            detail=dict(path=str(OUT/'detail.json'),sha256=sha(OUT/'detail.json')))
        dump(OUT/'summary.json',summary)
        dump(OUT/'status.json',dict(status='completed',summary_sha256=sha(OUT/'summary.json')))
        print(json.dumps(summary,ensure_ascii=False))
    except BaseException:
        import traceback
        dump(OUT/'status.json',dict(status='failed',error=traceback.format_exc()))
        raise


if __name__=='__main__':main()
