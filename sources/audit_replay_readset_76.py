"""Independent labelled-value consumer oracle using the actual upstream ring writer."""
import copy,json,sys
from pathlib import Path
import torch
from matrix_game.inference.rtx5090.causal_model import plan_kv_write


def initial(slot):
    return dict(k=torch.arange(21).view(1,21,1,1).float(),
                v=torch.arange(21).view(1,21,1,1).float()+100,
                global_end_index=100,local_end_index=21,ring_slot=slot,ring_moved_to=None)


def forward(c,position):
    plan=plan_kv_write(c,position,1,1,21)
    c['k'][:,plan.start:plan.end]=position+1000
    c['v'][:,plan.start:plan.end]=position+2000
    c['k'][:,0]=position+3000 # deterministic fixed/future sink re-rotation
    return {n:c[n].clone() for n in ('k','v')} # complete actual attention read set


def checkpoint(c,parent):
    target=1+(c['ring_slot'] or 0)
    return dict(target=target,meta={n:v for n,v in c.items() if not isinstance(v,torch.Tensor)},
                saved={n:c[n][:,target:target+1].clone() for n in ('k','v')} if parent else {})


def restore(c,j,drop_live=False):
    target=j['target']
    for n in ('k','v'):c[n][:,-1:].copy_(c[n][:,target:target+1])
    for n,saved in j['saved'].items():
        if not drop_live:c[n][:,target:target+1].copy_(saved)
    if not j['saved']:
        for n in ('k','v'):c[n][:,target:target+1]=float('nan')
    c.update(j['meta'])


def check(slot,mode,wrong=False):
    c=initial(slot);ref=copy.deepcopy(c)
    expected=[forward(ref,100+i) for i in range(3)]
    ja=checkpoint(c,False);forward(c,100)
    if mode=='single':
        restore(c,ja);got=[forward(c,100)];want=expected[:1]
    else:
        jb=checkpoint(c,True);forward(c,101)
        if mode=='youngest':
            restore(c,jb,wrong);got=[forward(c,101)];want=expected[1:2]
        elif mode=='promotion':
            jb['saved'].clear() # A commits; B's own eviction is now dead
            jc=checkpoint(c,True);forward(c,102)
            restore(c,jc,wrong);restore(c,jb)
            got=[forward(c,101),forward(c,102)];want=expected[1:]
        else:
            restore(c,jb,wrong);restore(c,ja)
            got=[forward(c,100),forward(c,101)];want=expected[:2]
    return all(torch.equal(x[n],y[n]) for x,y in zip(got,want) for n in ('k','v'))


def main():
    positives=[dict(slot=s,mode=m,exact=check(s,m)) for s in range(19)
               for m in ('single','youngest','both','promotion')]
    negatives=[dict(slot=s,wrong_omit_live_child_detected=not check(s,'both',True)) for s in range(19)]
    assert all(x['exact'] for x in positives)
    assert all(x['wrong_omit_live_child_detected'] for x in negatives)
    result=dict(status='completed',positive_cases=positives,negative_controls=negatives,
                all_reads_exact=True,negative_mismatch_count=19)
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
    print('76 positive readset cases exact; 19 incorrect omissions detected')


if __name__=='__main__':main()
