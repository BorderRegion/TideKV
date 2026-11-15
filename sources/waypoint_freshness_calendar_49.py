"""Frozen shared causal calendar: ordinary46 versus qualified liveness ROB48."""
from waypoint_ordinary_calendar_45 import GENERATION_NS, BOOK_NS, PROVISIONAL_NS, deadline_ns, release_ns, OneBatchPublisher
from waypoint_ordinary_calendar_45 import cost_ns as ordinary_cost_ns, target_ns as ordinary_target_ns

PART_GUARDS_MS = [5.9132825, 5.7488975, 5.4568805000000005, 5.8919115]


def cost_ns(j, policy):
    if policy == 'ordinary':
        return ordinary_cost_ns(j)
    if policy != 'rob':
        raise ValueError(policy)
    part = (137 + j) % 8
    return round((63 + .1 + (PART_GUARDS_MS[part] if part < 4 else .3)) * 1e6)


def target_ns(origin, j, policy):
    if policy == 'ordinary':
        return ordinary_target_ns(origin, j, 'calendar')
    if policy != 'rob' or j < 0:
        raise ValueError((policy, j))
    charged = 0; latest = None
    for ahead in range(8):
        candidate = deadline_ns(origin, j + ahead) - GENERATION_NS - charged
        latest = candidate if latest is None else min(latest, candidate)
        charged += cost_ns(j + ahead, policy)
    return latest


def expected_parts(index, policy):
    if policy == 'ordinary':
        return 4 if index % 8 == 0 else 0
    if policy == 'rob':
        return 1 if index >= 144 and index % 8 < 4 else 0
    raise ValueError(policy)
