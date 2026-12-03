"""
Hierarchical domain gating — stratigraphic consistency enforcement.

Implements Rule 1: Cover rocks cannot leak into the Basement domain and
vice-versa.  After Stage 1 predicts P(cover) and P(basement), Stage 2
lithology probabilities are gated:

    P_gated(c | q) ∝ P_raw(c | q) · [ P(cover)·M_cover[c] + P(basement)·M_base[c] ]
"""

import numpy as np


def apply_hierarchical_gate(
    lith_probs: np.ndarray,
    strat_probs: np.ndarray,
    cover_mask: np.ndarray,
    basement_mask: np.ndarray,
) -> np.ndarray:
    """
    Gate raw lithology probabilities by Cover/Basement domain probability.

    Parameters
    ----------
    lith_probs : (N, C)
        Raw lithology softmax probabilities.
    strat_probs : (N, 2)
        Column 0 = P(cover), column 1 = P(basement).
    cover_mask, basement_mask : (C,)
        Binary masks indicating which classes are allowed in each domain.

    Returns
    -------
    gated : (N, C)
        Renormalised gated probabilities.
    """
    gate = (
        strat_probs[:, 0:1] * cover_mask[None, :]
        + strat_probs[:, 1:2] * basement_mask[None, :]
    )
    gated = lith_probs * np.maximum(gate, 1e-4)
    return gated / np.maximum(gated.sum(axis=1, keepdims=True), 1e-12)
