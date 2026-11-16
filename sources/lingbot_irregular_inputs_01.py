"""Frozen nonperiodic source schedules; never exposed to the inference policy."""
import random

SEEDS=(202611160,202611161,202611162,202611163)
YAWS=(0.0,.12,.24,.12,-.12,0.0)


def timeline(trace_id):
    rng=random.Random(SEEDS[trace_id])
    intervals=[rng.uniform(.25,.75) for _ in range(5)]
    scale=2.5/sum(intervals)
    times=[0.0]
    for dt in intervals:times.append(times[-1]+dt*scale)
    times[-1]=2.5
    assert all(.15 < b-a < 1.0 for a,b in zip(times,times[1:]))
    return tuple(zip(times,YAWS,strict=True))
