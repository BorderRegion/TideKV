"""Exhaustive CPU backup-set audit with Matrix's pinned upstream ring writer.

This is an independent read-view oracle, not a model inference benchmark.
The real writer executes on reduced labelled CPU tensors. Search all subsets
of the three private row types in the existing borrowed-tail representation.
"""
import argparse, copy, datetime, hashlib, inspect, itertools, json, subprocess
from pathlib import Path
import torch
from matrix_game.inference.rtx5090.causal_model import plan_kv_write

LABELS=('K_sink','K_eviction','V_eviction')

def initial(slot):
    return dict(k=torch.arange(21,dtype=torch.float32).view(1,21,1,1),
                v=(torch.arange(21,dtype=torch.float32)+100).view(1,21,1,1),
                global_end_index=100,local_end_index=21,ring_slot=slot,ring_moved_to=None)

def forward(c,pos):
    plan=plan_kv_write(c,pos,1,1,21)
    c['k'][:,plan.start:plan.end]=pos+1000
    c['v'][:,plan.start:plan.end]=pos+2000
    c['k'][:,0]=pos+3000
    return {n:c[n].clone() for n in ('k','v')}

def checkpoint(c,mask):
    target=1+(c['ring_slot'] or 0)
    cells={'K_sink':('k',0),'K_eviction':('k',target),'V_eviction':('v',target)}
    return dict(target=target,meta={k:v for k,v in c.items() if not isinstance(v,torch.Tensor)},
        saved=[(n,s,c[n][:,s:s+1].clone()) for label,(n,s) in cells.items() if label in mask])

def restore(c,j,wrong_order=False):
    def own():
        for n,s,value in j['saved']:c[n][:,s:s+1].copy_(value)
    def borrow():
        for n in ('k','v'):c[n][:,-1:].copy_(c[n][:,j['target']:j['target']+1])
    if wrong_order:own();borrow()
    else:borrow();own()
    c.update(j['meta'])

def equal(a,b):return all(torch.equal(a[n],b[n]) for n in ('k','v'))

def case(slot,mode,parent_mask,child_mask=(),wrong_order=False):
    c=initial(slot);ref=copy.deepcopy(c)
    gold=[forward(ref,100+i) for i in range(3)]
    ja=checkpoint(c,parent_mask);forward(c,100)
    if mode=='single':
        restore(c,ja,wrong_order);return equal(forward(c,100),gold[0])
    jb=checkpoint(c,child_mask);forward(c,101)
    if mode=='youngest':
        restore(c,jb,wrong_order);return equal(forward(c,101),gold[1])
    if mode=='both':
        restore(c,jb,wrong_order);restore(c,ja,wrong_order)
        return equal(forward(c,100),gold[0]) and equal(forward(c,101),gold[1])
    raise ValueError(mode)

def subsets():
    return [tuple(x for x,bit in zip(LABELS,bits) if bit) for bits in itertools.product((0,1),repeat=3)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--protocol',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();p=json.loads(a.protocol.read_text());assert not a.output.exists()
    assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==p['auditor_sha256']
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=p['upstream_root'],text=True).strip()==p['native_source_commit']
    assert not torch.cuda.is_initialized();torch.set_num_threads(1)
    rows=[];masks=subsets();checks=0
    with torch.inference_mode():
        for slot in p['ring_slots']:
            valid_single=[];valid_joint=[];youngest_only=[]
            for x in masks:
                checks+=1
                if case(slot,'single',x):valid_single.append(list(x))
            for x,y in itertools.product(masks,repeat=2):
                youngest=case(slot,'youngest',x,y);both=case(slot,'both',x,y);checks+=2
                if youngest:youngest_only.append([list(x),list(y)])
                if youngest and both:valid_joint.append([list(x),list(y)])
            single_min=min(map(len,valid_single))
            joint_min=min(len(x)+len(y) for x,y in valid_joint)
            rows.append(dict(slot=slot,single_valid_sets=valid_single,single_minimum_rows=single_min,
                joint_valid_sets=valid_joint,joint_minimum_rows=joint_min,
                joint_minimizers=[v for v in valid_joint if len(v[0])+len(v[1])==joint_min],
                youngest_only_zero_copy_safe=case(slot,'youngest',(),()),
                same_zero_copy_under_parent_retry_safe=case(slot,'both',(),()),
                wrong_order_masked_by_full_rollback=case(slot,'both',(),('K_eviction','V_eviction'),True),
                wrong_borrow_restore_order_detected=not case(slot,'youngest',(),('K_eviction','V_eviction'),True)))
    assert all(r['single_minimum_rows']==0 for r in rows)
    assert all(r['joint_minimum_rows']==2 and r['joint_minimizers']==[[[],['K_eviction','V_eviction']]] for r in rows)
    assert all(r['youngest_only_zero_copy_safe'] and not r['same_zero_copy_under_parent_retry_safe'] and r['wrong_borrow_restore_order_detected'] and r['wrong_order_masked_by_full_rollback'] for r in rows)
    assert not torch.cuda.is_initialized()
    source=Path(inspect.getsourcefile(plan_kv_write))
    result=dict(schema='tidekv_preservation_contract_audit91/v1',status='passed',created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),auditor_sha256=p['auditor_sha256'],
        upstream_writer_file=str(source),upstream_writer_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        upstream_function_sha256=hashlib.sha256(inspect.getsource(plan_kv_write).encode()).hexdigest(),
        exhaustive_subset_checks=checks,ring_positions=len(rows),rows=rows,
        inference='The permitted rollback suffix changes the necessary saved set. A minimal backup algorithm given the identical semantics attains the same set; this is not a win over an equally informed liveness oracle.',
        boundary='All subsets of3 row types per entry, at19 full-ring positions, for the explicit1/2candidate contracts; borrowed-tail representation fixed. No arbitrary compression/recomputation lower bound.',
        limitations=['Actual upstream writer on reduced labelled CPU tensors; model/sink mathematics replaced by deterministic labels.',
          'Existing76/77 GPU evidence supplies full-output checks; this audit adds exhaustive backup-set sufficiency/minimality in its finite space.',
          'No FPS, GPU memory, online-Q, real-world fault frequency or new quality claim.'],
        new_GPU_runs=0,CUDA_initialized=False)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['status','exhaustive_subset_checks','ring_positions','new_GPU_runs']}))

if __name__=='__main__':main()
