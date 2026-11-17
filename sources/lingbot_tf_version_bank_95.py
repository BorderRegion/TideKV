"""Expose only the clean latents represented by the committed KV version."""
from lingbot_speculative_forcing_95 import SpeculativeForcing


class VersionBankForcing(SpeculativeForcing):
    def __init__(self, *args, controller, **kwargs):
        super().__init__(*args, **kwargs)
        self.controller = controller
        self.clean_by_index = {}

    def sample(self, initial_noise, predict_flow, rng=None):
        # The existing shared-prefix runtime exposes 17 history rows while its
        # once-rolled current tail is disposable. The base verifier excludes
        # that evicted row from an 18-row committed bank before searching it.
        positions = list(self.controller.positions)
        self.history = [self.clean_by_index[i] for i in positions]
        result = super().sample(initial_noise,predict_flow,rng)
        index = self.last_cache.autoregressive_index
        self.clean_by_index[index] = self.transformer.patchify_and_maybe_split_cp(result).detach()
        # A pending P4 maintenance parent is at most three generations old.
        keep = set(positions) | set(range(max(0,index-3),index+1))
        self.clean_by_index = {i:x for i,x in self.clean_by_index.items() if i in keep}
        self.rows[-1]['verifier_committed_history_indices'] = positions
        return result
