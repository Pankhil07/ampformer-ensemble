"""The 11 pathogen targets the ensemble predicts, and APEX's names for them."""

from __future__ import annotations

TARGETS: list[str] = [
    "A. baumannii ATCC 19606",
    "E. coli ATCC 11775",
    "E. coli AIC221",
    "E. coli AIC222 - CRE",
    "K. pneumoniae ATCC 13883",
    "P. aeruginosa PAO1",
    "P. aeruginosa PA14",
    "S. aureus ATCC 12600",
    "S. aureus ATCC BAA-1556 - MRSA",
    "E. faecalis ATCC 700802 - VRE",
    "E. faecium ATCC 700221 - VRE",
]

GRAM_NEGATIVE_TARGETS: list[str] = TARGETS[:7]
GRAM_POSITIVE_TARGETS: list[str] = TARGETS[7:]

# APEX spells several strains differently from the training matrix. Mapping the
# ensemble's names onto APEX's is what lets the two be stacked column-wise.
APEX_TARGET_ALIASES: dict[str, str] = {
    "A. baumannii ATCC 19606": "A. baumannii ATCC19606",
    "E. coli ATCC 11775": "E. coli ATCC11775",
    "E. coli AIC221": "E. coli AIG221",
    "E. coli AIC222 - CRE": "E. coli AIG222",
    "K. pneumoniae ATCC 13883": "K. pneumoniae ATCC13883",
    "S. aureus ATCC 12600": "S. aureus ATCC12600",
    "S. aureus ATCC BAA-1556 - MRSA": "S. aureus (ATCC BAA-1556) - MRSA",
    "E. faecalis ATCC 700802 - VRE": "vancomycin-resistant E. faecalis ATCC700802",
    "E. faecium ATCC 700221 - VRE": "vancomycin-resistant E. faecium ATCC700221",
}

#: A strain counts as covered when its predicted MIC is below this (uM).
ACTIVE_MIC_THRESHOLD_UM = 32.0

#: The 20 standard amino acids; anything else is rejected at predict time.
STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

#: modlamp's cross-correlation needs at least `window` (3) residues.
MIN_RESIDUES = 3

#: APEX encodes at most max_len - 2 residues, so longer peptides are truncated.
APEX_MAX_RESIDUES = 50


def canonical_target_name(name: str) -> str:
    """Return APEX's spelling of *name*, or *name* when the two agree."""
    return APEX_TARGET_ALIASES.get(str(name), str(name))
