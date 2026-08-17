"""Small adapters that keep model interfaces consistent across the codebase."""
from __future__ import annotations

import numpy as np

from .viterbi import viterbi_decode


def viterbi_path_decoder(
    sequence: np.ndarray,
    initial_probabilities: np.ndarray,
    transition_matrix: np.ndarray,
    emission_means: np.ndarray,
    emission_variances: np.ndarray,
) -> np.ndarray:
    """Return the zero-based Viterbi path expected by ``SimplifiedHMAD``.

    The core decoder returns a ``ViterbiResult`` with the path, log score,
    and optional dynamic-programming tables. HMAD only needs the state path,
    so this adapter exposes that minimal interface.
    """
    result = viterbi_decode(
        sequence,
        initial_probabilities,
        transition_matrix,
        emission_means,
        emission_variances,
    )
    return result.path
