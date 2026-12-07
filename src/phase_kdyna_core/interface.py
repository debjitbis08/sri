"""Perimeter adapter: world observation object -> flat numeric arrays (the only host-object boundary).

Everything else in `src/phase_kdyna_core/` sees integer/float arrays only. The K.3 worlds emit the numeric
perimeter format (ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags, reward); this adapter only
copies fields into typed arrays of fixed column counts. `prompt` is an int64 token sequence (no string parsing).
"""

from __future__ import annotations

import numpy as np

from .state import CONT_COLS


def encode(obs) -> tuple[np.ndarray, ...]:
    """(ids, focal, disc, cont, dims, edges, acts, goals, prompt, flags, reward) as typed arrays."""
    return (np.asarray(obs.ids, dtype=np.int64), np.asarray(obs.focal, dtype=np.int64),
            np.asarray(obs.disc, dtype=np.int64).reshape(-1, 3),
            np.asarray(obs.cont, dtype=np.float64).reshape(-1, CONT_COLS),
            np.asarray(obs.dims, dtype=np.int64).reshape(-1), np.asarray(obs.edges, dtype=np.int64).reshape(-1, 3),
            np.asarray(obs.acts, dtype=np.int64).reshape(-1, 3), np.asarray(obs.goals, dtype=np.float64).reshape(-1, 8),
            np.asarray(obs.prompt, dtype=np.int64).reshape(-1), np.asarray(obs.flags, dtype=np.int64).reshape(-1),
            np.asarray(obs.reward, dtype=np.float64).reshape(-1))
