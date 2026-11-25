"""Frozen contract: docs/memory-interface-v3.md. Memory interface v2 (rule world, sense-encoder entity codes) with the
encoder's codes L2-normalized and scaled by one learned gain. In v2 the unnormalized codes grew to norms of 400-1,600
at n >= 256 and neither component fitted; a heads-only diagnostic on probe seed 520
(experiments/memory_interface_v2_fit_diagnostic.py) located the failure there. Everything else is v2.

Usage: NFI_DEVICE=cuda EV_WORKERS=4 /data/venvs/sri-cuda/bin/python -m experiments.memory_interface_v3
       (EV_SMOKE=1 for the smoke run)
"""
import torch
import torch.nn.functional as F

from experiments import memory_interface_v2 as V2

MI = V2.MI
MI.NAME = 'memory-interface-v3' + ('-smoke' if MI.SMOKE else '')
MI.CONTRACT = MI.ROOT / 'docs/memory-interface-v3.md'
MI.RUNS, MI.REPORT = MI.ROOT / 'runs' / MI.NAME, MI.ROOT / 'reports' / MI.NAME
MI.SEEDS = (528,) if MI.SMOKE else (533, 534, 535, 536)


class UnitSenseHeads(V2.SenseHeads):
    """v2's sense heads with unit-norm entity codes times a learned gain (init 1)."""

    def __init__(self, n, n_rel, seed):
        super().__init__(n, n_rel, seed)
        self.gain = torch.nn.Parameter(torch.ones(()))

    @property
    def E(self):
        return self.gain * F.normalize(super().E, dim=1)


MI.Heads = UnitSenseHeads

if __name__ == '__main__':
    MI.main()
