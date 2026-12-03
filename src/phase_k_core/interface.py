"""Perimeter adapter: world observation object -> flat numeric arrays (the only host-object boundary).

Everything else in `src/phase_k_core/` sees integer/float arrays only. The K.1 worlds already emit the
numeric perimeter format, so this adapter only copies fields into typed arrays and maps action rows.
"""

from __future__ import annotations

import numpy as np


def encode(obs) -> tuple[np.ndarray, ...]:
    """(ids, focal, disc, cont, acts, goals, flags) as typed arrays."""
    return (np.asarray(obs.ids, dtype=np.int64), np.asarray(obs.focal, dtype=np.int64),
            np.asarray(obs.disc, dtype=np.int64).reshape(-1, 3), np.asarray(obs.cont, dtype=np.float64).reshape(-1, 6),
            np.asarray(obs.acts, dtype=np.int64).reshape(-1, 3), np.asarray(obs.goals, dtype=np.float64).reshape(-1, 8),
            np.asarray(obs.flags, dtype=np.int64))


def raw_action(obs, row: int) -> int:
    return int(np.asarray(obs.acts)[int(row), 0])
