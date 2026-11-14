"""One fixed Euler subset; keep model weights and cached conditioning intact."""
import torch

ORIGINAL = (1.0, 0.9, 0.75, 0.3, 0.0)
INDICES = (0, 2, 3, 4)


class EulerSubset23:
    def __init__(self, engine):
        if tuple(engine.model_cfg.scheduler_sigmas) != ORIGINAL:
            raise RuntimeError('Unexpected model conditioning schedule')
        original = engine.scheduler_sigmas
        expected = torch.tensor(ORIGINAL, device=original.device, dtype=torch.bfloat16)
        if original.dtype != torch.bfloat16 or original.shape != (5,) or not torch.equal(original, expected):
            raise RuntimeError('Unexpected active Euler schedule')
        self.engine = engine
        self.original = original
        self.original_expected = expected
        indices = torch.tensor(INDICES, device=original.device, dtype=torch.long)
        self.three = original.index_select(0, indices)
        self.three_expected = expected.index_select(0, indices)

    def verify(self):
        if self.engine.scheduler_sigmas is not self.original and self.engine.scheduler_sigmas is not self.three:
            raise RuntimeError('Foreign schedule installed')
        if tuple(self.engine.model_cfg.scheduler_sigmas) != ORIGINAL:
            raise RuntimeError('Conditioning configuration changed')
        if not torch.equal(self.original, self.original_expected) or not torch.equal(self.three, self.three_expected):
            raise RuntimeError('Frozen schedule mutated')

    def select(self, mode):
        if mode not in ('four', 'three'):
            raise ValueError('Only the frozen four-step reference and three-step candidate exist')
        self.verify()
        self.engine.scheduler_sigmas = self.original if mode == 'four' else self.three
        return self.engine.scheduler_sigmas
