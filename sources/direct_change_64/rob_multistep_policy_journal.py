"""Candidate model/codec checkpoint plus causal refresh-policy state.

No quality estimator state is present in these numerical-risk policies.
Policy RNG/state must be extended explicitly if new policy types are introduced.
"""
import torch
from rob_multistep_journal import StreamJournal

class CandidateJournal:
    @torch.no_grad()
    def __init__(self,stream,gen,decode_stream,hook):
        self.model=StreamJournal(stream,gen,decode_stream)
        self.hook=hook;self.bytes=self.model.bytes
        self.records_length=0 if hook is None else len(hook.records)
        self.has_last_clean=hook is not None and hasattr(hook,'last_clean')
        self.last_clean=hook.last_clean if self.has_last_clean else None
        self.has_previous=hook is not None and hasattr(hook,'previous')
        self.previous=None
        if self.has_previous and hook.previous is not None:
            self.previous=[v.clone() for v in hook.previous]
            self.bytes+=sum(v.numel()*v.element_size() for v in self.previous)
    @torch.no_grad()
    def restore(self):
        self.model.restore()
        if self.hook is not None:
            del self.hook.records[self.records_length:]
            if self.has_last_clean:self.hook.last_clean=self.last_clean
            if self.has_previous:self.hook.previous=self.previous
