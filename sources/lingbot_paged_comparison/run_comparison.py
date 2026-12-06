"""Paired fixed-cancellation replay, followed by the predeclared timed command grid."""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import probe_lingbot_retry_102 as fixed
import probe_lingbot_grid97 as grid
from lingbot_grid97_protocol import order
from paged_backend import ManagerClient, PagedControl
from triton import knobs

def run(folder, scene, stage):
    base=grid.base
    client=ManagerClient()
    client.request('ping')
    ipc=[]
    for _ in range(100):
        t=time.perf_counter_ns();client.request('ping');ipc.append((time.perf_counter_ns()-t)/1e6)
    grid.write(folder/'manager.json',dict(ping_p50_ms=statistics.median(ipc),ping_max_ms=max(ipc)))
    recent=[]
    def make(kind,gate,**kwargs):
        if kind=='paged':
            c=PagedControl(client,gate)
            recent.append(c)
            return c
        return original_control(kind,gate,**kwargs)
    original_control=grid.GridRecovery
    jit={'count':0}
    prev=knobs.runtime.jit_post_compile_hook
    def hook(*args,**kwargs):
        jit['count']+=1
        if prev:prev(*args,**kwargs)
    knobs.runtime.jit_post_compile_hook=hook
    grid.jit=jit
    grid.args=argparse.Namespace(scene=scene,out=folder)
    grid.base.ARGS=argparse.Namespace(length=1,decoder='compiled',scene=scene,blocks=48,warmup=24,compare_native=False)
    cfg=base.config
    def config(a):
        return dataclasses.replace(cfg(a),decoder=grid.TaehvVAEDecoderConfig(
            checkpoint_path=str(base.A/'taehv/lighttaew2_1.pth'),use_compile=True,use_cuda_graph=False))
    base.config=config
    def attach(row):
        if recent:
            assert len(recent)==1
            row['paging']=dict(recent.pop().stats)
        return row
    app=grid.Probe()
    try:
        with grid.dynamo_config.patch(**grid.OPTIONS),base.continued_image_encoding(),patch.object(fixed,'Variant',make),patch.object(grid,'GridRecovery',make):
            app.init(['--total-blocks','48','--warmup-blocks','24','--no-ui','--seed','20261108'])
            if stage=='fixed':
                source=base.R/'runs/tidekv_grid97_v2/scene00/formal_1_smooth_uniform_row.json'
                assert hashlib.sha256(source.read_bytes()).hexdigest()=='17e75e87f5404c5d20d1b01a831b55ce2e34ac7be663039d058039a9ffe118b1'
                log=json.loads(source.read_text())
                trace=[[a for a in log['attempts'] if a['index']==i] for i in range(48)]
                for arm in ['reference','tide','paged']:
                    print('qualification',arm,flush=True)
                    r=attach(fixed.rollout(app,arm,trace,[26,29,47],jit))
                    grid.write(folder/f'qualification_{arm}.json',r)
                    if arm=='reference': ref=r
                    for k in ('rgb','cache','initial_rng','rng','frames','pose'):
                        assert r[k]==ref[k],(arm,k)
                for pair in range(6):
                    for arm in (['tide','paged'] if pair%2==0 else ['paged','tide']):
                        print('formal',pair,arm,flush=True)
                        r=attach(fixed.rollout(app,arm,trace,[],jit))
                        grid.write(folder/f'paired_{pair}_{arm}.json',r)
                        assert r['new_graphs']==r['new_kernels']==0,(arm,r['new_graphs'],r['new_kernels'])
                        assert [e['index'] for e in r['events']]==[26,29,32,35]
                        for k in ('rgb','rng','initial_rng','frames','pose'):assert r[k]==ref[k],(pair,arm,k)
            else:
                for arm in ['native','tide','paged']:
                    print('qualification',scene,arm,flush=True)
                    r=attach(app.measure(arm,'stop_turn','uniform',True))
                    grid.write(folder/f'qualification_{arm}.json',r)
                    if arm=='native':
                        ref=grid.equality(r)
                        initial_rng=r['initial_rng']
                    assert grid.equality(r)==ref,arm
                for arm in ['tide','paged']:
                    print('warmup',scene,arm,flush=True)
                    warm=attach(app.measure(arm,'stop_turn','clustered',False))
                    grid.write(folder/f'warmup_{arm}.json',warm)
                for rep in range(1,4):
                    for motion,timing,original in order(scene,rep):
                        if original not in ('row','tide'):continue
                        arm='paged' if original=='row' else 'tide'
                        print('timed',scene,rep,motion,timing,arm,flush=True)
                        r=attach(app.measure(arm,motion,timing,False))
                        r['repeat']=rep
                        assert r['initial_rng']==initial_rng
                        assert [c['sha256'] for c in r['chunks'][:18]]==ref['rgb'][:18]
                        grid.write(folder/f'formal_{rep}_{motion}_{timing}_{arm}.json',r)
                        assert r['new_graphs']==r['new_triton_kernels']==0,(arm,r['new_graphs'],r['new_triton_kernels'])
            grid.write(folder/'complete.json',dict(stage=stage,scene=scene,passed=True))
    finally:
        app.close()
        client.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('stage',choices=['fixed','grid']);p.add_argument('scene')
    a=p.parse_args();a.folder.mkdir(exist_ok=False);run(a.folder,a.scene,a.stage)
