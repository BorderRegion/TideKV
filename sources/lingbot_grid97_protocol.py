"""Prospective matched motion x timing grid for the original Lingbot cancellation setting."""
import itertools
import math
import random

SCENES = ('00', '01', '02')
# Per accepted video frame: forward distance in the current camera basis and yaw increment (radians).
MOTIONS = {
    'smooth': ((0.,0.),(.020,0.),(.022,0.),(.021,.003),(.019,0.),(.020,0.)),
    'stop_turn': ((0.,0.),(.035,.025),(0.,0.),(.035,-.030),(0.,0.),(.035,.025)),
}
TIMES = {'uniform': (0.,.5,1.,1.5,2.,2.5), 'clustered': (0.,.5,.68,1.5,1.68,2.5)}
SEED = 20261118
POLICY = 'one_retain_p4'


def order(scene, repeat):
    canonical=list(itertools.product(MOTIONS, TIMES))
    groups=canonical.copy()
    rnd=random.Random(SEED+100*int(scene)+(repeat+1)//2)
    rnd.shuffle(groups)
    if repeat==2: groups.reverse()
    rows=[]
    for motion,timing in groups:
        arms=['row','tide']
        if (canonical.index((motion,timing))+int(scene)+repeat)%2: arms.reverse()
        others=['ordinary','observe']
        if (canonical.index((motion,timing))+repeat)%2: others.reverse()
        sequence=arms+others if (canonical.index((motion,timing))+int(scene)+repeat)%2 else others+arms
        rows.extend((motion,timing,arm) for arm in sequence)
    return rows


def advance(parent, command, count):
    x,z,yaw=parent
    velocity, turn=command
    poses=[]
    for _ in range(count):
        yaw+=turn
        cs,sn=math.cos(yaw),math.sin(yaw)
        x+=velocity*sn
        z+=velocity*cs
        poses.append([[cs,0.,sn,x],[0.,1.,0.,0.],[-sn,0.,cs,z],[0.,0.,0.,1.]])
    return (x,z,yaw),poses


def check():
    for times in TIMES.values():
        assert len(times)==6 and times[0]==0 and times[-1]==2.5 and sorted(set(times))==list(times)
    for motion,commands in MOTIONS.items():
        assert all(a!=b for a,b in zip(commands,commands[1:]))
        start=(0.,0.,0.)
        for speed,yaw in commands:
            end,matrices=advance(start,(speed,yaw),4)
            assert len(matrices)==4 and abs(end[2]-start[2]-4*yaw)<1e-10
            if speed==yaw==0: assert end==start
            start=end
    for scene in SCENES:
        for r in (1,2,3):
            d=order(scene,r)
            assert len(d)==len(set(d))==16
            assert all(d[i][:2]==d[i+1][:2] for i in range(0,len(d),2))
            assert all(len({x[:2] for x in d[i:i+4]})==1 for i in range(0,16,4))
    return dict(scenes=SCENES,commands=MOTIONS,arrival_seconds=TIMES,policy=POLICY,bootstrap_blocks=18,blocks=48,formal_repeats=3,
      matrix_cells=12,formal_rollouts=144,orders={s:{str(i):order(s,i) for i in [1,2,3]} for s in SCENES},
      configuration='Original last-page 832x480 Lingbot len1; four warm denoise steps and one interactive step, retain prior clean history except every fourth block; fixed seed; no new human-Q claim.',
      movement='C2W absolute matrices integrated from last accepted camera pose; distance and yaw per frame; abandoned attempts do not advance published position. A control update always changes speed or turn.',
      timing='Five actual delivered command changes per rollout plus initial stationary state. Both schedules finish at 2.5s; output counting window 3s. Only delivered commands visible to inference.',
      comparison='Both rollback implementations share the identical predecode GPU fence and latest-observed-input rule; maximum one cancellation per output position. Both use native model and optimized row restore kernel.',
      contrasts=['ordinary: sample on admission and always finish', 'observe: prepare row rollback, fence and sample but always finish', 'row: same preparation, cancel when stale', 'tide: same cancellation, held physical position on retry'],
      amendment='Two additional last-page controls for distinguishing input priority from recovery cost, before the first timed result; preflight v1 excluded.',
      qualification='For each scene a no-cancel reference and two fault-injected actual-model rollouts at fresh and retain positions must agree on accepted RGB, physical final cache and RNG. Aborted trials change camera and Tide poisons the dead tail. Exclude qualification/compilation from timed comparisons.',
      metrics='200ms actual arrival to CPU RGB for each exact input ID; missing counts as miss. Released frames within three seconds, maximum gap, cancellations, memory, cancelled checkpoint and replacement timing. Separately inspect prefix-matched events and complete live-policy results.',
      stopping='Run all predeclared cells. If live outcomes regress, inspect admission, cancellation frequency, checkpoint lifecycle and whether both arms did the same work before assigning cause. No trajectory, seed or timing selection after measurement.')


if __name__=='__main__':
    import json
    print(json.dumps(check(),indent=2))
