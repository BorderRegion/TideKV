"""Fresh native40 logical-control fixtures for frozen TideKV67 transfer confirmation."""
import datetime,hashlib,json,random,threading,time,traceback
from pathlib import Path
import numpy as np
from matrix_game.server.game import CastleGame
from matrix_game.server.racing import RacingGame
from matrix_game.server.reference_input import ReferencePreprocessor
R=Path('/home/ws/work/kv_video_exp');D=R/'research';B=R/'runs/matrix_transfer_67_capture';B.mkdir(exist_ok=False)
P=D/'Matrix_Transfer_67_protocol.json';protocol=json.loads(P.read_text())
for name,expected in protocol['research_source_sha256'].items():
    assert hashlib.sha256((D/name).read_bytes()).hexdigest()==expected,name
if (B/'protocol.json').exists():assert (B/'protocol.json').read_bytes()==P.read_bytes()
else:(B/'protocol.json').write_bytes(P.read_bytes())
if (B/'status.json').exists():
    (B/f'previous_status_{time.time_ns()}.json').write_bytes((B/'status.json').read_bytes())
(B/'source_sha256.json').write_text(json.dumps({n:hashlib.sha256((D/n).read_bytes()).hexdigest() for n in ['capture_matrix_transfer_67.py','Matrix_Transfer_67_protocol.json']},indent=2))
status=dict(status='running',episodes=[],started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
def write():(B/'status.json').write_text(json.dumps(status,indent=2))
write()
def finalize(ep,out):
    assert json.loads((out/'episode.json').read_text())==ep
    rows=[json.loads(x) for x in (out/'chunks.jsonl').read_text().splitlines()]
    commands=json.loads((out/'commands.json').read_text());assert len(rows)==len(commands)==97
    observed=[];hashes={};mixed=0
    for i,row in enumerate(rows):
        p=out/f'chunk_{i:03}.npy';array=np.load(p,mmap_mode='r');start=0 if i==0 else 1+4*(i-1)
        assert array.shape==((1 if i==0 else 4),480,864,3) and array.dtype==np.uint8
        assert row['chunk']==i and row['frame_start']==start and row['command']==commands[i]
        assert row['noise_seed']==ep['noise_seed_base']+i
        assert [s['frame'] for s in row['states']]==list(range(start,start+len(array)))
        seq=[s['input_sequence'] for s in row['states']];assert all(isinstance(x,int) and 0<=x<=i+1 for x in seq)
        observed.extend(seq);mixed+=int(len(set(seq))>1);hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(observed)==385 and all(x>0 for x in observed[125:])
    record=dict(ep,path=str(out),frames=385,mixed_input_chunks=mixed,
        applied_sequences=len(set(observed)),initial_unknown_frames=sum(x==0 for x in observed),
        commands_sha256=hashlib.sha256((out/'commands.json').read_bytes()).hexdigest(),
        chunks_sha256=hashlib.sha256((out/'chunks.jsonl').read_bytes()).hexdigest(),array_sha256=hashes)
    if (out/'COMPLETE.json').exists():assert json.loads((out/'COMPLETE.json').read_text())==record
    else:(out/'COMPLETE.json').write_text(json.dumps(record,indent=2))
    status['episodes'].append(record);write()
try:
    for ep in protocol['episodes']:
        out=R/'datasets/matrix_transfer_67'/ep['id']
        if out.exists():
            finalize(ep,out);continue
        out.mkdir(parents=True,exist_ok=False)
        status['active']=ep['id'];write();rng=random.Random(ep['command_seed']);commands=[];left=0
        for i in range(97):
            if left==0:
                left=rng.randint(2,4) if rng.random()<.25 else rng.randint(6,14)
                turn=rng.uniform(-.45,.45);forward=rng.choice([0.,.25,.5,.7])
                side=rng.choice([-.25,0.,.25])
            left-=1
            # Reserve sequence0 for uncommanded initial engine state.
            cmd=dict(type='controls',sequence=i+1,drive=[forward,turn,0,0],keyboard=False) if ep['scene']=='racing' else dict(type='controls',sequence=i+1,forward=forward,right=side,look_x=turn*12,look_y=0)
            commands.append(cmd)
        (out/'episode.json').write_text(json.dumps(ep,indent=2));(out/'commands.json').write_text(json.dumps(commands,indent=2))
        kwargs=dict(fps=40,log_path=out/'engine.log',asset_root=R/'resources'/('racing' if ep['scene']=='racing' else 'game'),prepare=ReferencePreprocessor(model=False))
        game=RacingGame(R/'src/Matrix-Game-4/game',**kwargs) if ep['scene']=='racing' else CastleGame(R/'src/Matrix-Game-4/game',scene=ep['scene'],seed=ep['engine_seed'],**kwargs)
        hashes={};observed=[];mixed=0
        try:
            (out/'hello.json').write_text(json.dumps(game.hello,indent=2))
            with (out/'chunks.jsonl').open('w',buffering=1) as log:
                for i,command in enumerate(commands):
                    sent=time.perf_counter_ns();game.send(command);value=game.next(threading.Event())
                    if value is None:raise RuntimeError(f'Native episode ended:{ep["id"]},chunk{i}')
                    prepared,states=value;array=np.stack([np.asarray(x) for x in prepared.images])
                    assert array.shape==((1 if i==0 else 4),480,864,3) and array.dtype==np.uint8
                    start=0 if i==0 else 1+4*(i-1)
                    assert [x['frame'] for x in states]==list(range(start,start+len(array)))
                    seq=[x['input_sequence'] for x in states];assert all(isinstance(x,int) and 0<=x<=i+1 for x in seq)
                    mixed+=int(len(set(seq))>1);observed.extend(seq)
                    p=out/f'chunk_{i:03}.npy';np.save(p,array);hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
                    log.write(json.dumps(dict(chunk=i,frame_start=start,states=states,noise_seed=ep['noise_seed_base']+i,
                        command=command,command_send_ns=sent,scope='Logical-control frozen capture. Native prefetch can delay applied controls; use input_sequence telemetry, not send time. Sequence0 is unknown initial control.'))+'\n')
            assert len(observed)==385 and all(x>0 for x in observed[125:])
            finalize(ep,out)
        finally:game.close()
    assert len(status['episodes'])==6 and len({x['commands_sha256'] for x in status['episodes']})==6
    assert len({tuple(x['array_sha256'].values()) for x in status['episodes']})==6
    status.update(status='completed',active=None,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());write()
except BaseException:status.update(status='failed',error=traceback.format_exc());write();raise
