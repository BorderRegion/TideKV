"""Bounded, single-host-thread ROB ownership primitive. No quality predictor.

Payloads are caller-owned GPU workspaces. Seal only after recording ALL writer
events; readers must return an event covering their last access. This module
does not implement branch KV isolation or model scheduling.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ticket:
    slot: int
    generation: int


@dataclass
class Entry:
    generation: int = 0
    state: str = 'free'
    position: int = -1
    epoch: int = -1
    parent: str = ''
    events: list = field(default_factory=list)
    publication_events: list = field(default_factory=list)
    readers: set = field(default_factory=set)
    payload: object = None
    quality: object = None


class ROBPool:
    def __init__(self, payloads, *, next_position=0, epoch=0, history='initial'):
        if not payloads:
            raise ValueError('empty pool')
        self.entries = [Entry(payload=p) for p in payloads]
        self.next_position, self.epoch, self.history = next_position, epoch, history
        self.reader_sequence = 0

    def entry(self, ticket):
        e = self.entries[ticket.slot]
        if e.generation != ticket.generation or e.state == 'free':
            raise ValueError('stale ticket')
        return e

    def reap(self):
        for e in self.entries:
            if e.state == 'retiring' and not e.readers and all(x.query() for x in e.events):
                e.state = 'free'
                e.events.clear()
                e.publication_events.clear()
                e.quality = None

    def admit(self, position, *, parent, epoch=None):
        self.reap()
        epoch = self.epoch if epoch is None else epoch
        if position < self.next_position or epoch != self.epoch:
            raise ValueError('obsolete position or epoch')
        for i, e in enumerate(self.entries):
            if e.state == 'free':
                e.generation += 1
                e.state, e.position, e.epoch, e.parent = 'writing', position, epoch, parent
                return Ticket(i, e.generation), e.payload
        raise BufferError('ROB full; apply backpressure')

    def seal(self, ticket, writer_events, *, quality=None, publication_events=None):
        e = self.entry(ticket)
        if e.state != 'writing' or not writer_events:
            raise ValueError('seal needs writing state and completion events')
        e.events = list(writer_events)
        e.publication_events = list(writer_events if publication_events is None else publication_events)
        if not e.publication_events or any(x not in e.events for x in e.publication_events):
            raise ValueError('publication events must be a nonempty subset of writer events')
        e.quality = quality
        e.state = 'submitted'

    def lease(self, ticket):
        e = self.entry(ticket)
        if e.state != 'submitted':
            raise ValueError('cannot acquire retired or unsealed workspace')
        self.reader_sequence += 1
        e.readers.add(self.reader_sequence)
        return self.reader_sequence, e.payload, tuple(e.events)

    def release(self, ticket, lease, completion_event):
        e = self.entry(ticket)
        if lease not in e.readers:
            raise ValueError('unknown reader lease')
        e.events.append(completion_event)
        e.readers.remove(lease)

    def cancel(self, ticket):
        e = self.entry(ticket)
        if e.state != 'submitted':
            raise ValueError('seal all GPU writes before cancellation')
        e.state = 'retiring'

    def advance_epoch(self):
        if any(e.state == 'writing' for e in self.entries):
            raise ValueError('seal all GPU writes before epoch change')
        self.epoch += 1
        for e in self.entries:
            if e.state == 'submitted':
                e.state = 'retiring'
        # Published history and next_position are deliberately preserved.

    def commit(self, ticket, *, accept, new_history):
        e = self.entry(ticket)
        if e.state != 'submitted' or e.position != self.next_position:
            return False
        if e.epoch != self.epoch or e.parent != self.history:
            return False
        if not all(x.query() for x in e.publication_events) or not accept(e.quality):
            return False
        self.history = new_history
        self.next_position += 1
        e.state = 'retiring'
        # Caller must hold a lease if any consumer still needs the payload.
        return True
